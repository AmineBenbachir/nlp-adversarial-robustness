"""Interactive demo (Gradio): predict, attack live, and test transfer to the other models.

Run:  python app.py   (then open http://localhost:7860)
Models are discovered in models/checkpoints/ (train them first, see README).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import gradio as gr
import pandas as pd

from models.utils import TextClassifier
from src.attacks import get_attack
from src.inference import load_model, predict, validate_text

ROOT = Path(__file__).resolve().parent
CKPT_DIR = ROOT / "models" / "checkpoints"
ATTACKS = {"Character typos (DeepWordBug-style)": "char", "WordNet synonyms (PWWS-style)": "synonym"}
EXAMPLES = [
    ["a gorgeous , witty , seductive movie ."],
    ["the acting is wonderful and the story is genuinely moving ."],
    ["it 's a cookie-cutter movie , a cut-and-paste job ."],
    ["the plot is a mess and the dialogue is painfully dull ."],
    ["an intelligent , moving and invigorating film ."],
]


def list_models() -> list[str]:
    """Names of the trained runs found in ``models/checkpoints/``."""
    return sorted(p.parent.name for p in CKPT_DIR.glob("*/meta.json"))


def model_info(name: str) -> str:
    """Markdown line with the model's type, size and device."""
    clf = load_model(str(CKPT_DIR / name))
    return (f"**{name}** · type `{clf.kind}` · {clf.num_parameters / 1e6:.2f} M parameters · "
            f"{clf.size_mb:.1f} MB · device `{clf.device}`")


def _label_choices(name: str | None) -> list[str]:
    """Options of the "true label" dropdown for a model."""
    return ["model prediction"] + (load_model(str(CKPT_DIR / name)).label_names if name else [])


def _require_model(name: str | None) -> TextClassifier:
    """Load the selected model or show a user-facing error if none is available."""
    if not name:
        raise gr.Error("No trained model found in models/checkpoints/. Train one first (see README).")
    return load_model(str(CKPT_DIR / name))


def on_predict(text: str, model_name: str) -> tuple[dict[str, float], str]:
    """Predict tab: class confidences + inference time and model size."""
    clf = _require_model(model_name)
    try:
        p = predict(clf, text)
    except ValueError as e:
        raise gr.Error(str(e)) from e
    return p.probabilities, f"⏱ inference: **{p.inference_ms:.1f} ms** · {model_info(model_name)}"


def _highlight(original: str, perturbed: str) -> list[tuple[str, str | None]]:
    """Word-level diff for ``gr.HighlightedText`` (changed words tagged ``changed``)."""
    o, p = original.split(), perturbed.split()
    if len(o) != len(p):  # sentence-level paraphrase: no word alignment
        return [(perturbed, "paraphrase")]
    out: list[tuple[str, str | None]] = []
    for a, b in zip(o, p, strict=True):
        out.append((f"{b} ", "changed") if a != b else (f"{a} ", None))
    return out


def on_attack(
    text: str, model_name: str, attack_label: str, budget: float, label_choice: str
) -> tuple[list[tuple[str, str | None]], dict[str, float], str, tuple[str, str]]:
    """Attack tab: run the chosen attack live and explain the outcome."""
    clf = _require_model(model_name)
    try:
        text = validate_text(text)
    except ValueError as e:
        raise gr.Error(str(e)) from e
    probs = clf.predict_proba([text])[0]
    if label_choice == "model prediction":
        label = int(probs.argmax())
    elif label_choice in clf.label_names:
        label = clf.label_names.index(label_choice)
    else:
        raise gr.Error(f"Label {label_choice!r} does not exist for this model.")
    t0 = time.perf_counter()
    res = get_attack(ATTACKS[attack_label], max_perturb_ratio=budget).attack(clf, text, label)
    secs = time.perf_counter() - t0
    after_probs = clf.predict_proba([res.perturbed_text])[0]
    after = {name: float(p) for name, p in zip(clf.label_names, after_probs, strict=True)}
    verdict = {"success": "✅ **Attack succeeded**: the prediction flipped.",
               "failed": "🛡️ **Attack failed**: the model resisted within the budget.",
               "skipped": "⚠️ **Skipped**: the model already misclassifies this text for the chosen label."}[res.status]
    details = (f"{verdict}\n\n{res.num_changed_words}/{res.num_words} words changed "
               f"({res.perturbation_rate:.0%}) · {res.num_queries} model queries · {secs:.2f} s\n\n"
               f"Changes: {', '.join(f'`{o}` → `{n}`' for _, o, n in res.changes) or 'none'}")
    return _highlight(res.original_text, res.perturbed_text), after, details, (res.original_text, res.perturbed_text)


def on_transfer(pair: tuple[str, str] | None) -> pd.DataFrame:
    """Transfer tab: predictions of every trained model on the original and adversarial texts."""
    if not pair:
        raise gr.Error("Run an attack first (tab 2).")
    original, adversarial = pair
    rows = []
    for name in list_models():
        clf = load_model(str(CKPT_DIR / name))
        po, pa = clf.predict_proba([original, adversarial])
        rows.append({"model": name, "original": f"{clf.label_names[po.argmax()]} ({po.max():.2f})",
                     "adversarial": f"{clf.label_names[pa.argmax()]} ({pa.max():.2f})",
                     "fooled": "yes" if po.argmax() != pa.argmax() else "no"})
    return pd.DataFrame(rows)


def build_demo() -> gr.Blocks:
    """Assemble the three-tab Gradio interface."""
    models = list_models()
    with gr.Blocks(title="Adversarial robustness of text classifiers") as demo:
        gr.Markdown("# 🛡️ How robust is your text classifier?\n"
                    "Type a review, see the prediction, then let an attack try to flip it with tiny "
                    "changes a human would barely notice.")
        with gr.Row():
            model_dd = gr.Dropdown(models, value=models[0] if models else None, label="Model")
            info = gr.Markdown(model_info(models[0]) if models else "⚠️ No trained model found.")
        text = gr.Textbox(label="Input text", lines=3, placeholder="Type a movie review...")
        gr.Examples(EXAMPLES, inputs=text)

        with gr.Tab("1 · Predict"):
            pred_btn = gr.Button("Predict", variant="primary")
            pred_label = gr.Label(label="Prediction (confidence)")
            pred_info = gr.Markdown()
        with gr.Tab("2 · Attack"):
            with gr.Row():
                attack_dd = gr.Dropdown(list(ATTACKS), value=list(ATTACKS)[0], label="Attack")
                budget = gr.Slider(0.05, 0.5, value=0.2, step=0.05, label="Max fraction of words changed")
                target = gr.Dropdown(_label_choices(models[0] if models else None), value="model prediction",
                                     label="True label")
            atk_btn = gr.Button("Attack!", variant="stop")
            adv_text = gr.HighlightedText(label="Adversarial text (changed words highlighted)",
                                          color_map={"changed": "red", "paraphrase": "orange"})
            adv_label = gr.Label(label="Prediction on adversarial text")
            atk_info = gr.Markdown()
            adv_raw = gr.State(None)
        with gr.Tab("3 · Transfer to other models"):
            gr.Markdown("Does the adversarial text found against one model also fool the others?")
            tr_btn = gr.Button("Test on all models")
            tr_table = gr.Dataframe(label="Original vs adversarial predictions")

        def on_model_change(m: str | None) -> tuple[str, dict]:
            """Refresh the model description and the label options."""
            return (model_info(m) if m else "", gr.update(choices=_label_choices(m), value="model prediction"))

        model_dd.change(on_model_change, model_dd, [info, target])
        pred_btn.click(on_predict, [text, model_dd], [pred_label, pred_info])
        text.submit(on_predict, [text, model_dd], [pred_label, pred_info])
        atk_btn.click(on_attack, [text, model_dd, attack_dd, budget, target],
                      [adv_text, adv_label, atk_info, adv_raw])
        tr_btn.click(on_transfer, adv_raw, tr_table)
    return demo


if __name__ == "__main__":
    build_demo().launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
                        server_port=int(os.environ.get("PORT", 7860)))
