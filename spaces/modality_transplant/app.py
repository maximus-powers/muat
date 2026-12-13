"""Local, read-only study viewer with a bounded matrix calculator."""

import json
from pathlib import Path
from statistics import mean
from typing import Any

from security import inspect_pair

ROOT = Path(__file__).resolve().parent
TITLE = "Yoneda Modality Transplant & Graft Geometry Explorer"
BANNER = "Illustrative sample only. No measured results loaded."
Row = dict[str, Any]
LADDER_ARMS = ("Yoneda-SpectralGraft", "AnchorBridge-Ridge")


def load(root: Path = ROOT) -> Row:
    measured = root / "yoneda_graft_summary.json"
    if measured.is_file():
        data = json.loads(measured.read_text())
        if data.get("sample") is not False:
            raise ValueError("Missing measured-data flag")
        return data
    sample = json.loads((root / "sample_graft_data.json").read_text())
    if sample.get("sample") is not True:
        raise ValueError("Sample flag required")
    return sample


def comparisons(data: Row, task: str, metric: str) -> Any:
    import plotly.graph_objects as go

    fig = go.Figure()
    rows = [
        r for r in data["results"] if r["task"] == task and r[metric] is not None
    ]
    for source in sorted({r["source"] for r in rows}):
        scores = [r for r in rows if r["source"] == source]
        fig.add_bar(
            name=source.split("/")[-1], x=[r[metric] for r in scores],
            y=[r["arm"] for r in scores], orientation="h",
            hovertemplate="%{y} · %{x:.2%}<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(
        barmode="group", height=540, legend={"orientation": "h", "y": 1.15},
        yaxis={"autorange": "reversed", "automargin": True},
        xaxis={"range": [0, 1], "tickformat": ".0%"},
        title="Illustrative" if data["sample"] else task,
    )
    return fig


def pair(row: Row) -> str:
    a, b = (row[k].split("/")[-1] for k in ("source", "target"))
    return f"Tier {row['tier']} · {a} → {b}"


def geometry(
    data: Row, count: int, metric: str, arm: str = LADDER_ARMS[0],
) -> tuple[Any, Any, list[list[Any]]]:
    import plotly.graph_objects as go

    spectra, curve, table = go.Figure(), go.Figure(), []
    rows = [r for r in data["geometry"] if r["arm"] == arm]
    for name in sorted({pair(r) for r in rows}):
        group = [r for r in rows if pair(r) == name]
        selected = [r for r in group if r["k"] == int(count)]
        values = [r["spectrum"] for r in selected]
        decay = [mean(col) for col in zip(*values, strict=True)]
        spectra.add_scatter(x=list(range(1, len(decay) + 1)), y=decay, name=name)
        ks = [16, 32, 64, 96]
        rates = [mean(r[metric] for r in group if r["k"] == k) for k in ks]
        curve.add_scatter(x=ks, y=rates, name=name, mode="lines+markers")
        table.append([
            name, *[
                round(mean(r[key] for r in selected), 4)
                if selected[0][key] is not None else "—"
                for key in ("effective_rank", "relative_residual", "cosine", "r1",
                            "norm_ratio", "identity_departure_frob")
            ],
        ])
    for fig, x, y in (
        (spectra, "Singular value index", "σ / ‖σ‖₂"),
        (curve, "Anchors", metric),
    ):
        fig.update_layout(
            xaxis_title=x, yaxis_title=y, height=560, legend={"orientation": "h"},
            title=f"Illustrative · {arm}" if data["sample"] else f"Fold mean · {arm}",
        )
    curve.update_xaxes(tickvals=ks)
    return spectra, curve, table


def case(data: Row, index: int) -> str:
    row = data["qa"][int(index)]
    return "\n\n".join([
        row["source"], f"Reference • {row['input']}", f"Label • {row['label']}",
        row["prompt"], *[f"{key}\n{value}" for key, value in row["answers"].items()],
    ])


def build() -> Any:
    import gradio as gr

    data = load()
    tasks = list(dict.fromkeys(r["task"] for r in data["results"]))
    with gr.Blocks(title=TITLE, analytics_enabled=False) as demo:
        gr.Markdown("# " + TITLE)
        if data["sample"]:
            gr.Markdown("## ⚠ " + BANNER)
        with gr.Tab("Zero-Shot Modality Transplant"):
            gr.Markdown(
                "Fresh audio and images after 128 paired calibration anchors. "
                "The Whisper support activations are reused from the micro-gate. "
                "Accuracy uses frozen label likelihoods. Prompt-only decoding has "
                "no latent retrieval score."
            )
            with gr.Row():
                task = gr.Dropdown(tasks, value=tasks[0], label="Held-out set")
                metric = gr.Radio(["accuracy", "r1", "r5"], value="accuracy",
                                  label="Score")
            bars = gr.Plot(comparisons(data, tasks[0], "accuracy"))
            gr.on([task.change, metric.change],
                  lambda t, m: comparisons(data, t, m), [task, metric], bars)
            command_rows = [
                [r["source"], r["arm"], round(r["seen_commands_accuracy"], 4),
                 round(r["unseen_commands_accuracy"], 4)]
                for r in data["results"] if r["task"] == "speech_commands"
            ]
            with gr.Accordion("Command accuracy by calibration exposure", open=False):
                gr.Markdown(
                    "Seen words cover 160 recordings. The 40 recordings of **left** "
                    "and **off** use words absent from calibration."
                )
                gr.Dataframe(
                    value=command_rows, interactive=False,
                    headers=["Encoder", "Arm", "Seen words", "Unseen words"],
                )
        with gr.Tab("4-Tier Graft Geometry Ladder & Singular Spectra"):
            arm = gr.Radio(list(LADDER_ARMS), value=LADDER_ARMS[0], label="Mapping")
            with gr.Row():
                count = gr.Radio([16, 32, 64, 96], value=96, label="Support size")
                key = gr.Dropdown(
                    ["relative_residual", "effective_rank", "cosine", "r1",
                     "norm_ratio"],
                    value="relative_residual", label="Scaling curve",
                )
            spec, curve, table = geometry(data, 96, "relative_residual")
            with gr.Row():
                left, right = gr.Plot(spec), gr.Plot(curve)
            grid = gr.Dataframe(
                value=table, interactive=False,
                headers=["Pair", "Rank", "Residual", "Cosine", "R@1", "Norm ratio",
                         "‖W − I‖F / √d (Tier 1 only)"],
            )
            gr.on(
                [count.change, key.change, arm.change],
                lambda k, m, a: geometry(data, k, m, a),
                [count, key, arm], [left, right, grid],
            )
        with gr.Tab("Transplanted Prefix QA Inspector"):
            gr.Markdown("Greedy short answers from frozen Qwen2.5-3B-Instruct")
            choices = [
                (f"{i + 1} · {r['task']} · {r['source']} · {r['label']}", i)
                for i, r in enumerate(data["qa"])
            ]
            selector = gr.Dropdown(choices, value=0, label="Example")
            answer = gr.Textbox(case(data, 0), lines=14, interactive=False,
                                label="Prompt and answers")
            selector.change(lambda i: case(data, i), selector, answer)
        with gr.Tab("Zero-RCE Local / Live SVD Graft Explorer"):
            gr.Markdown(
                "Inspect a local ridge fit with a thin SVD. Paste numeric JSON "
                "or CSV with headers A0,A1,B0. Maximum 256 KiB, 2–256 rows, "
                "1–128 features per side and absolute values up to 1,000,000."
            )
            kind = gr.Radio(["JSON", "CSV"], value="JSON", label="Format")
            text = gr.Textbox(
                '{"A":[[1,0],[0,1],[1,1]],"B":[[2],[1],[3]]}', lines=5,
                label="Paired anchors",
            )
            gr.Button("Compute spectrum").click(inspect_pair, [text, kind], gr.JSON())
    return demo


if __name__ == "__main__":
    build().launch(share=False, show_error=False)
