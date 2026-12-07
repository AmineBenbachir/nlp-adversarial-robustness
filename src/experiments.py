"""Run the whole experimental plan (tuning, training, attacks, transfer) and aggregate results.

Usage:
    python -m src.experiments --sweep                                   # 1. hyper-parameter search (dev set)
    python -m src.experiments --only cnn.yaml lstm.yaml                 # 2. train + attack some configs
    python -m src.experiments                                           #    ... or everything
    python -m src.experiments --transfer                                # 3. transfer matrix
    python -m src.experiments --aggregate-only                          # 4. rebuild the result tables

Everything is driven by ``configs/experiments.yaml``. Finished runs and evaluations are
detected and skipped, so the script can be interrupted and resumed (useful on Colab).
Tables are written to ``results/``.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import pandas as pd
import yaml

from src.config import deep_merge, load_config
from src.evaluation import evaluate_run, seed_summary, transfer_rate
from src.training import ROOT, run

CONFIG_DIR = ROOT / "configs"
CKPT_DIR = ROOT / "models" / "checkpoints"
RESULTS_DIR = ROOT / "results"


def run_dir_for(cfg: dict, seed: int) -> Path:
    """Directory where ``src.training.run`` saves this config/seed."""
    return ROOT / cfg.get("output_dir", "models/checkpoints") / f"{cfg['name']}_seed{seed}"


def done_evals(run_dir: Path) -> set[str]:
    """Keys (``attack@budget``) already present in a run's ``eval/summary.json``."""
    path = run_dir / "eval" / "summary.json"
    return set(json.loads(path.read_text())) if path.exists() else set()


def execute(plan: dict, only: list[str] | None = None) -> None:
    """Train every config of the plan for its seeds, then run the planned attacks."""
    ev = plan["eval"]
    for cfg_name in plan["runs"]:
        if only and cfg_name not in only:
            continue
        cfg = load_config(CONFIG_DIR / cfg_name)
        attacks = list(ev["attacks"])
        if cfg_name in ev.get("extra_attacks", {}).get("configs", []):
            attacks += ev["extra_attacks"]["attacks"]
        budgets = ev["budgets"] if cfg_name in ev.get("budget_configs", []) else [0.2]
        for seed in cfg.get("seeds", [42]):
            rd = run_dir_for(cfg, seed)
            if not (rd / "metrics.json").exists():
                run(cfg, seed)
            for budget in budgets:
                # expensive attacks only at the default budget
                todo = [a for a in (attacks if budget == 0.2 else ev["attacks"])
                        if f"{a}@{budget}" not in done_evals(rd)]
                if todo:
                    evaluate_run(rd, todo, n=ev["n"], seed=0, max_perturb_ratio=budget,
                                 with_similarity=ev.get("similarity", False))


def sweep(plan: dict) -> pd.DataFrame:
    """Grid search on the *dev* set (never the test set) for each entry of ``hparam_search``.

    Models are not saved (``save_model: false``): only ``metrics.json`` is kept.
    """
    rows = []
    for entry in plan.get("hparam_search", []):
        base = load_config(CONFIG_DIR / entry["config"])
        grid = entry["grid"]
        for values in itertools.product(*grid.values()):
            overrides: dict = {"save_model": False, "data": {"train_size": entry.get("train_size")},
                               "output_dir": "models/checkpoints/hparam_search"}
            tag = []
            for key, value in zip(grid, values, strict=True):
                node = overrides
                *parents, leaf = key.split(".")
                for p in parents:
                    node = node.setdefault(p, {})
                node[leaf] = value
                tag.append(f"{leaf}={value}")
            cfg = deep_merge(base, overrides)
            cfg["name"] = f"{base['name']}__{'_'.join(tag)}"
            seed = entry.get("seed", 42)
            metrics_path = run_dir_for(cfg, seed) / "metrics.json"
            if not metrics_path.exists():
                run(cfg, seed)
            m = json.loads(metrics_path.read_text())
            rows.append({"config": entry["config"], **dict(zip(grid, values, strict=True)),
                         "dev_accuracy": m["dev_accuracy"], "train_seconds": m["train_seconds"]})
    table = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "hparam_search.csv", index=False)
    print(table.to_string(index=False))
    return table


def transfer(plan: dict) -> pd.DataFrame:
    """Transfer matrix: adversarial examples found on a source model, evaluated on targets."""
    from models.utils import TextClassifier

    tcfg = plan.get("transfer", {})
    attack, budget, seed = tcfg.get("attack", "synonym"), tcfg.get("budget", 0.2), tcfg.get("seed", 42)
    names = [load_config(CONFIG_DIR / c)["name"] for c in tcfg.get("configs", [])]
    dirs = {n: CKPT_DIR / f"{n}_seed{seed}" for n in names if (CKPT_DIR / f"{n}_seed{seed}" / "meta.json").exists()}
    models = {n: TextClassifier.load(d) for n, d in dirs.items()}
    rows = []
    for src_name, src_dir in dirs.items():
        csv = src_dir / "eval" / f"{attack}_r{budget}.csv"
        if not csv.exists():
            continue
        for tgt_name, tgt in models.items():
            rows.append({"source": src_name, "target": tgt_name, **transfer_rate(csv, tgt)})
    table = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / f"transfer_{attack}.csv", index=False)
    if not table.empty:
        print(table.pivot(index="source", columns="target", values="transfer_rate").round(3).to_string())
    return table


def aggregate() -> pd.DataFrame:
    """One row per (config, attack, budget) with mean/std over seeds; writes ``results/``."""
    rows = []
    for metrics_path in sorted(CKPT_DIR.glob("*/metrics.json")):
        m = json.loads(metrics_path.read_text())
        summary = metrics_path.parent / "eval" / "summary.json"
        base = {"name": m["name"], "seed": m["seed"], "model": m["model"], "defense": m["defense"],
                "test_accuracy": m["test"]["accuracy"], "test_macro_f1": m["test"]["macro_f1"],
                "params_M": m["num_parameters"] / 1e6, "train_seconds": m["train_seconds"]}
        evals = json.loads(summary.read_text()) if summary.exists() else {}
        if not evals:
            rows.append(base)
        for key, e in evals.items():
            attack, budget = key.split("@")
            rows.append({**base, "attack": attack, "budget": float(budget),
                         "adversarial_accuracy": e["adversarial_accuracy"],
                         "attack_success_rate": e["attack_success_rate"],
                         "avg_perturbation_rate": e["avg_perturbation_rate"],
                         "avg_queries": e["avg_queries"],
                         "semantic_similarity": e.get("semantic_similarity")})
    per_seed = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    per_seed.to_csv(RESULTS_DIR / "per_seed.csv", index=False)
    if per_seed.empty or "attack" not in per_seed:
        return per_seed

    out = []
    for (name, attack, budget), g in per_seed.dropna(subset=["attack"]).groupby(["name", "attack", "budget"]):
        row = {"name": name, "model": g["model"].iloc[0], "defense": g["defense"].iloc[0],
               "attack": attack, "budget": budget, "n_seeds": len(g)}
        for col in ("test_accuracy", "adversarial_accuracy", "attack_success_rate", "avg_perturbation_rate",
                    "avg_queries", "semantic_similarity"):
            vals = g[col].dropna()
            if len(vals):
                s = seed_summary(vals)
                row[f"{col}_mean"], row[f"{col}_std"] = round(s["mean"], 4), round(s["std"], 4)
        out.append(row)
    table = pd.DataFrame(out)
    table.to_csv(RESULTS_DIR / "summary.csv", index=False)
    print(table.to_string(index=False))
    return table


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", default=str(CONFIG_DIR / "experiments.yaml"))
    parser.add_argument("--only", nargs="*", help="restrict training/attacks to these config files")
    parser.add_argument("--sweep", action="store_true", help="run the hyper-parameter search only")
    parser.add_argument("--transfer", action="store_true", help="compute the transfer matrix only")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    plan = yaml.safe_load(Path(args.plan).read_text())
    if args.sweep:
        sweep(plan)
    elif args.transfer:
        transfer(plan)
    else:
        if not args.aggregate_only:
            execute(plan, args.only)
        aggregate()


if __name__ == "__main__":
    main()
