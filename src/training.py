"""Training entry point (all models, all defenses).

Usage:
    python -m src.training --config configs/cnn.yaml
    python -m src.training --config configs/distilbert.yaml --seed 1 --set train.lr=3e-5

Defenses (``defense.type`` in the config):
- ``none``:        standard training.
- ``augment``:     train on train + randomly perturbed copies (no model in the loop).
- ``adversarial``: train once, attack a subset of the training set with the trained model,
                   then retrain from scratch on train + successful adversarial examples.

Output: ``models/checkpoints/<name>_seed<seed>/`` with the model, the resolved config,
``metrics.json`` (dev/test scores, timings) and ``test_predictions.csv``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from models.utils import TextClassifier, build_classifier, get_device, set_seed
from src.config import load_config
from src.defenses import adversarial_examples, augment_split
from src.evaluation import classification_metrics
from src.preprocessing import LABEL_NAMES, Split, load_dataset

ROOT = Path(__file__).resolve().parents[1]


def _lr_lambda(warmup: int, total: int) -> Callable[[int], float]:
    """Linear warm-up for ``warmup`` steps, then linear decay to 0 at ``total`` steps."""

    def f(step: int) -> float:
        """Learning-rate multiplier at optimisation step ``step``."""
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup))
    return f


def fit(clf: TextClassifier, train: Split, dev: Split, cfg: dict, seed: int) -> list[dict]:
    """Train ``clf`` in place; keep the weights with the best dev accuracy (early stopping)."""
    tc = cfg["train"]
    bs, epochs = tc.get("batch_size", 32), tc.get("epochs", 3)
    opt = torch.optim.AdamW(clf.net.parameters(), lr=float(tc.get("lr", 1e-3)),
                            weight_decay=float(tc.get("weight_decay", 0.0)))
    steps_per_epoch = math.ceil(len(train) / bs)
    total = steps_per_epoch * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(int(tc.get("warmup_ratio", 0.0) * total), total))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=float(tc.get("label_smoothing", 0.0)))
    use_amp = bool(tc.get("fp16", False)) and clf.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(seed)
    labels = torch.tensor(train.labels)

    history, best_acc, best_state, bad_epochs = [], -1.0, None, 0
    for epoch in range(1, epochs + 1):
        clf.net.train()
        t0, running = time.time(), 0.0
        order = rng.permutation(len(train))
        for step in range(steps_per_epoch):
            idx = order[step * bs:(step + 1) * bs]
            batch = clf.encode([train.texts[i] for i in idx])
            y = labels[idx].to(clf.device)
            with torch.autocast(device_type=clf.device.type, enabled=use_amp):
                loss = loss_fn(clf.logits(batch), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(clf.net.parameters(), float(tc.get("max_grad_norm", 1.0)))
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        dev_acc = float((clf.predict(dev.texts) == np.array(dev.labels)).mean())
        history.append({"epoch": epoch, "train_loss": running / steps_per_epoch, "dev_acc": dev_acc,
                        "seconds": round(time.time() - t0, 1)})
        print(f"  epoch {epoch}/{epochs} loss={history[-1]['train_loss']:.4f} dev_acc={dev_acc:.4f} "
              f"({history[-1]['seconds']}s)")
        if dev_acc > best_acc:
            best_acc, bad_epochs = dev_acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in clf.net.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= tc.get("patience", 2):
                print("  early stopping")
                break
    clf.net.load_state_dict(best_state)
    return history


def run(cfg: dict, seed: int) -> Path:
    """Full pipeline for one config and one seed. Returns the run directory."""
    set_seed(seed)
    device = get_device(cfg.get("device", "auto"))
    dc = cfg["data"]
    splits = load_dataset(dc["dataset"])
    train = splits["train"].subset(dc.get("train_size"), seed=seed)
    dev, test = splits["dev"].subset(dc.get("dev_size")), splits["test"]
    labels = LABEL_NAMES.get(dc["dataset"])
    num_classes = len(set(train.labels))
    defense = cfg.get("defense", {"type": "none"})
    t_start = time.time()
    extra: dict = {}

    if defense["type"] == "augment":
        n0 = len(train)
        train = augment_split(train, method=defense.get("method", "char"), n_aug=defense.get("n_aug", 1),
                              p=defense.get("p", 0.15), max_examples=defense.get("max_examples"),
                              seed=seed, device=str(device))
        extra["augmented_examples"] = len(train) - n0
        print(f"augmentation ({defense.get('method')}): +{extra['augmented_examples']} examples")

    print(f"[{cfg['name']} | seed {seed}] train={len(train)} dev={len(dev)} test={len(test)} device={device}")
    clf = build_classifier(cfg["model"], train.texts, num_classes, device, label_names=labels)
    print(f"model: {cfg['model']['type']} | {clf.num_parameters / 1e6:.2f}M params | {clf.size_mb:.1f} MB")
    history = fit(clf, train, dev, cfg, seed)
    final_history = history

    if defense["type"] == "adversarial":
        t_adv = time.time()
        adv = adversarial_examples(clf, train, attack_name=defense.get("attack", "char"),
                                   n=defense.get("n_examples", 2000), seed=seed,
                                   max_perturb_ratio=defense.get("max_perturb_ratio", 0.2))
        extra.update(adversarial_examples=len(adv), adv_generation_seconds=round(time.time() - t_adv, 1))
        print(f"adversarial training: {len(adv)} successful adversarial examples, retraining from scratch")
        train = Split(train.texts + adv.texts, train.labels + adv.labels)
        set_seed(seed)
        clf = build_classifier(cfg["model"], train.texts, num_classes, device, label_names=labels)
        final_history = fit(clf, train, dev, cfg, seed)
        history = history + [{"phase": "adversarial_retrain"}] + final_history

    train_seconds = time.time() - t_start
    t0 = time.time()
    test_probs = clf.predict_proba(test.texts)
    infer_ms = (time.time() - t0) / max(len(test), 1) * 1000
    preds = test_probs.argmax(1)

    out = ROOT / cfg.get("output_dir", "models/checkpoints") / f"{cfg['name']}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if cfg.get("save_model", True):  # hyper-parameter sweeps keep only the metrics
        clf.save(out)
    saved_cfg = copy.deepcopy(cfg)
    saved_cfg["seed"] = seed
    (out / "config.yaml").write_text(yaml.safe_dump(saved_cfg, sort_keys=False))
    metrics = {
        "name": cfg["name"], "seed": seed, "model": cfg["model"]["type"], "defense": defense["type"],
        "dev_accuracy": max(h["dev_acc"] for h in final_history),
        "test": classification_metrics(test.labels, preds),
        "train_size": len(train), "num_parameters": clf.num_parameters, "size_mb": round(clf.size_mb, 2),
        "train_seconds": round(train_seconds, 1), "inference_ms_per_example": round(infer_ms, 3),
        "history": history, **extra,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame({"text": test.texts, "label": test.labels, "pred": preds,
                  "confidence": test_probs.max(1)}).to_csv(out / "test_predictions.csv", index=False)
    print(f"test accuracy={metrics['test']['accuracy']:.4f} macro-F1={metrics['test']['macro_f1']:.4f} -> {out}")
    return out


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Train a text classifier (optionally with a defense).")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, nargs="+", default=None, help="one or more seeds (default: config seeds)")
    parser.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.lr=3e-5 model.max_len=64")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    for seed in args.seed or cfg.get("seeds", [42]):
        run(cfg, seed)


if __name__ == "__main__":
    main()
