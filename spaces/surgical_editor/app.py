"""Yoneda Surgical Weight Editor & Nullspace Monitor."""

from typing import Any
from pathlib import Path

if __package__:
    from .security import ADAPTIVE, ARMS, METRICS, MODELS, load_summary, validate_inputs
else:
    from security import ADAPTIVE, ARMS, METRICS, MODELS, load_summary, validate_inputs

TITLE = "Yoneda Surgical Weight Editor & Nullspace Monitor"
BANNER = "Illustrative sample only. No measured results loaded."
COLORS = ("#64748b", "#2563eb", "#a855f7", "#c2410c", "#0891b2", "#15803d")


def chart(title: str, x_label: str, y_label: str) -> Any:
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.update_layout(
        title=title, xaxis_title=x_label, yaxis_title=y_label,
        template="plotly_white", height=435, hovermode="closest",
        margin=dict(l=48, r=24, t=52, b=48),
        legend=dict(orientation="h", y=-0.23),
    )
    return fig


def curves(data: dict, metric: str) -> Any:
    label = METRICS[metric]
    fig = chart(label, "Cumulative edits", label)
    for name, color in zip(ARMS, COLORS, strict=True):
        if name in data["arms"]:
            points = data["arms"][name]["curve"]
            fig.add_scatter(
                x=[p["edits"] for p in points], y=[p[metric] for p in points],
                name=name, line_color=color, mode="lines+markers",
            )
    return fig


def feedback(data: dict) -> tuple[Any, Any, Any]:
    """Plot pre-batch drift and compare cost only for fully observed prefixes."""
    drift = chart("Frozen Yoneda encoder", "Batch", "Code distance")
    control = chart(
        "Raw 64-probe diagnostic",
        "Batch",
        "Normalized Gram distance + ½ RMS byte-NLL change",
    )
    cost = chart("Refresh cost vs retention", "Covariance + SVD (s)", "Retention")
    for name, color in zip(ARMS, COLORS, strict=True):
        if name not in data["arms"]:
            continue
        arm = data["arms"][name]
        trace = arm["trace"]
        if name == ADAPTIVE:
            control.add_scatter(
                x=[r["batch"] for r in trace],
                y=[r["raw_heuristic_drift"] for r in trace],
                name="Diagnostic only", mode="lines+markers",
            )
            fired = [r for r in trace if r["refresh_triggered"]]
            for label, events, key, mode in (
                ("Last build", trace, "yoneda_encoded_drift", "lines+markers"),
                ("Clean model", trace, "yoneda_clean_drift", "lines"),
                ("Refresh", fired, "yoneda_encoded_drift", "markers"),
            ):
                drift.add_scatter(
                    x=[r["batch"] for r in events],
                    y=[r[key] for r in events],
                    name=label, mode=mode, marker_size=11 if mode == "markers" else 5,
                )
            drift.add_hline(
                y=arm["drift_threshold"], line_dash="dash", annotation_text="τ drift"
            )
        times = {}
        total = 0.0
        for index, row in enumerate(trace, 1):
            if row["batch"] != index:
                break
            total += row["cov_refresh_sec"] + row["svd_sec"]
            times[index] = total
        points = [p for p in arm["curve"] if p["batch"] in times]
        if points:
            cost.add_scatter(
                x=[times[p["batch"]] for p in points],
                y=[p["early_retention"] for p in points],
                text=[f"{p['edits']} edits" for p in points],
                name=name, line_color=color, mode="lines+markers",
            )
    return drift, control, cost


def parity(data: dict) -> Any:
    fig = chart("Inverse parity · first 64 coordinates", "Batch", "Relative error")
    for name, arm in data["arms"].items():
        for key, label in (
            ("woodbury_max_rel_diff", "max"),
            ("woodbury_frobenius_rel_diff", "Frobenius"),
            ("woodbury_cache_rel_diff", "FP32 cache"),
        ):
            points = [p for p in arm["trace"] if key in p]
            if points:
                fig.add_scatter(
                    x=[p["batch"] for p in points], y=[p[key] for p in points],
                    name=f"{name} · {label}", mode="lines+markers",
                    visible="legendonly" if label != "max" else True,
                )
    return fig


def surgical_step(model_id: str, prompt: str, target: str) -> dict:
    """Apply a transient rank-one edit orthogonal to one fixed anchor key."""
    validate_inputs(model_id, prompt, target)
    import torch
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    tokenizer = GPT2TokenizerFast.from_pretrained(model_id, trust_remote_code=False)
    model = GPT2LMHeadModel.from_pretrained(
        model_id, trust_remote_code=False, use_safetensors=True,
    ).train(False).requires_grad_(False)
    projection = model.transformer.h[-1].mlp.c_proj
    anchor = "The sun rises in the"
    label = tokenizer.encode(target, add_special_tokens=False)[0]
    keys = []

    def observe(module: Any, args: tuple) -> None:
        keys.append(args[0][0, -1].clone())

    def probability(text: str) -> float:
        ids = tokenizer.encode(text, return_tensors="pt", add_special_tokens=False)
        logits = model(ids, use_cache=False).logits[0, -1]
        return logits.softmax(dim=-1)[label].item()

    with torch.inference_mode():
        hook = projection.register_forward_pre_hook(observe)
        try:
            before, control = probability(prompt), probability(anchor)
        finally:
            hook.remove()
        key, protected = keys
        unit = torch.nn.functional.normalize(protected, dim=0)
        free = key - unit * key.dot(unit)
        if free.norm() < 1e-4 * key.norm():
            raise ValueError("Prompt is too close to the protected anchor")
        direction = torch.nn.functional.normalize(model.lm_head.weight[label], dim=0)
        update = torch.outer(free / free.square().sum(), direction)
        projection.weight.add_(update)
        return {
            "first_target_token_id": label,
            "prompt_probability_before": before,
            "prompt_probability_after": probability(prompt),
            "protected_probability_before": control,
            "protected_probability_after": probability(anchor),
            "update_norm": update.norm().item(),
            "protected_response_norm": (protected @ update).norm().item(),
        }


def build() -> Any:
    import gradio as gr

    data = load_summary(Path(__file__).resolve().parent)
    with gr.Blocks(title=TITLE) as demo:
        gr.Markdown(f"# {TITLE}")
        if data["sample"]:
            gr.Markdown(f"## ⚠ {BANNER}")
        else:
            gr.Markdown("Measured checkpoints · missing observations are omitted.")
            with gr.Accordion("Provenance digests", open=False):
                gr.JSON(value=data["provenance"])
        with gr.Tab("3,000-Edit Sequential Cliff"):
            for metric in METRICS:
                gr.Plot(value=curves(data, metric))
        with gr.Tab("Closed-Loop Yoneda Drift & Refresh Cost vs Retention"):
            arm = data["arms"].get(ADAPTIVE)
            if arm:
                gr.Markdown(f"**{arm['refresh_count']} refreshes** since batch 1")
            else:
                gr.Markdown("No adaptive observations yet.")
            gr.Markdown(
                "Only encoded distance from the last projector build triggers a "
                "refresh. Clean distance and the raw heuristic are diagnostics."
            )
            for fig in feedback(data):
                gr.Plot(value=fig)
            gr.Markdown("Cost requires a complete timing history from batch 1.")
        with gr.Tab("Woodbury / Sherman-Morrison Solver Parity"):
            gr.Markdown(
                "KeySketch checks WoodburyGramAccumulator on the 64-coordinate "
                "block of the first edited layer (GPT-2 XL layer 13). "
                "Parity here does not verify the full projected solver."
            )
            gr.Plot(value=parity(data))
        with gr.Tab("Live Small-Model Surgical Step-Through"):
            gr.Markdown(
                "1. Choose a prompt and continuation. Include the leading space.\n"
                "2. A rank-one final MLP edit targets the first continuation token "
                "while protecting the key for **The sun rises in the**.\n"
                "3. Compare next-token probabilities. The model is discarded."
            )
            model = gr.Dropdown(list(MODELS), value=MODELS[0], label="Model")
            prompt = gr.Textbox(label="Prompt", value="The capital of France is")
            target = gr.Textbox(label="Continuation", value=" Lyon")
            output = gr.JSON(label="Local demonstration")
            gr.Button("Apply one edit", variant="primary").click(
                surgical_step, [model, prompt, target], output, concurrency_limit=1,
            )
    return demo


if __name__ == "__main__":
    build().launch(share=False)
