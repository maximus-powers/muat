"""Yoneda Behavioral Atlas & Model X-Ray."""

from __future__ import annotations

import json
import math
import shlex
from functools import lru_cache
from pathlib import Path

from security import BANK, inspect_repo, run_live, validate_repo_id, validate_response

HERE = Path(__file__).resolve().parent
TITLE = "Yoneda Behavioral Atlas & Model X-Ray"
COLORS = {
    "vision": "#008577", "text": "#d26b26", "llm": "#4055b1", "audio": "#a83874"
}


@lru_cache(maxsize=1)
def load_atlas() -> dict:
    path = HERE / "yoneda_atlas_summary.json"
    if not path.exists():
        path = HERE / "sample_atlas_data.json"
    data = json.loads(path.read_text())
    if data["bank"] != BANK:
        raise ValueError("Unexpected bank revision")
    return data


def local_command(repo: str) -> str:
    return "python -m behavioral_fingerprinting.scoring " + shlex.quote(
        validate_repo_id(repo)
    )


def viewer_family_map(atlas: dict) -> dict[str, str]:
    folds = {
        row["slug"]: row["fold"]
        for row in atlas.get("metrics", {}).get("out_of_fold", [])
        if "slug" in row and "fold" in row
    }
    return {
        row["slug"]: folds.get(row["slug"], row["family"])
        for row in atlas["models"]
    }


def _near(vector, rows, key, families=None):
    def distance(row):
        pairs = zip(vector, row[key], strict=True)
        return math.sqrt(sum((x - y) ** 2 for x, y in pairs) / len(vector))

    return [
        [
            r["slug"],
            families[r["slug"]] if families else r["family"],
            r["specialist_tag"],
            r["quantization"],
            distance(r),
        ]
        for r in sorted(rows, key=distance)[:8]
    ]


def match(scores):
    atlas = load_atlas()
    families = viewer_family_map(atlas)
    candidates = []
    for row in atlas["models"]:
        if "byte_nll" in row:
            flat = [x for group in row["byte_nll"] for x in group]
            candidates.append({**row, "flat": flat})
    if not candidates:
        raise ValueError("Load a measured atlas to compare diagnostic losses.")
    return _near([x for group in scores for x in group], candidates, "flat", families)


def inspect_condition(atlas: dict, slug: str, cross: bool, subset: str):
    rows = atlas["models"]
    by_slug = {row["slug"]: row for row in rows}
    families = viewer_family_map(atlas)
    item = by_slug[slug]
    item_family = families[slug]
    others = [
        r for r in rows if r["slug"] != slug
        and (not cross or families[r["slug"]] != item_family)
        and subset in ("All", r["specialist_tag"], r["quantization"])
    ]
    metadata = {
        k: v for k, v in item.items()
        if k not in ("embedding", "byte_nll", "family")
    }
    metadata["family"] = item_family
    metadata["roster_group"] = item["family"]
    return metadata, _near(item["embedding"], others, "embedding", families)


def build():
    import gradio as gr
    import plotly.express as px
    import spaces

    atlas = load_atlas()
    rows = atlas["models"]
    by_slug = {row["slug"]: row for row in rows}
    columns = ["Condition", "Family", "Specialization", "Precision", "RMS distance"]

    @lru_cache(maxsize=5)
    def scatter(group):
        subset = [r for r in rows if group in ("All", r["modality"])]
        return px.scatter(
            subset, x="x", y="y", color="modality", hover_name="slug",
            color_discrete_map=COLORS, template="plotly_white",
            labels={"x": "Principal component 1", "y": "Principal component 2"},
        ).update_traces(marker_size=11)

    def inspector(slug, cross, subset):
        return inspect_condition(atlas, slug, cross, subset)

    def curve(tier, metric):
        selected = [
            {**r, "sd": r.get(metric + "_sd") or 0}
            for r in atlas["curves"] if r["tier"] == tier
        ]
        return px.line(
            selected, x="k", y=metric, color="strategy", line_dash="mode",
            error_y="sd", markers=True, log_x=True, template="plotly_white",
            labels={"k": "Active probes"},
        ).update_xaxes(tickvals=[8, 16, 32, 64, 128, 256])

    def inspect(repo):
        a = inspect_repo(repo)
        return {
            "revision": a.revision, "parameters": a.parameters,
            "architecture": a.config["model_type"],
        }

    @spaces.GPU(duration=120)
    def live(repo):
        if atlas["sample"]:
            raise ValueError("Live comparison requires a measured atlas")
        return match(run_live(repo))

    with gr.Blocks(title=TITLE) as demo:
        gr.Markdown(f"# {TITLE}")
        if atlas["sample"]:
            gr.Markdown("**Illustrative sample only. No measured results loaded.**")
        with gr.Tab("Behavioral atlas"):
            group = gr.Radio(["All", *COLORS], value="All", label="Modality")
            plot = gr.Plot(scatter("All"))
            group.change(scatter, group, plot, queue=False)
        with gr.Tab("Model X-Ray"):
            slug = gr.Dropdown(list(by_slug), value=rows[0]["slug"], label="Condition")
            cross = gr.Checkbox(label="Other architecture families only")
            subset = gr.Radio(
                ["All", "r1-distilled", "abliterated", "nf4"],
                value="All", label="Candidate filter",
            )
            gr.Markdown("Neighbors in the shared embedding. Similarity is descriptive.")
            details = gr.JSON()
            matches = gr.Dataframe(headers=columns, interactive=False)
            gr.on(
                [slug.change, cross.change, subset.change, demo.load],
                inspector, [slug, cross, subset], [details, matches],
            )
            gr.JSON(atlas["metrics"], label="Held-out family evaluations")
        with gr.Tab("Probe saturation and design"):
            tiers = sorted({r["tier"] for r in atlas["curves"]})
            size = gr.Radio(tiers, value="all", label="Size")
            measure = gr.Radio(
                [
                    "rho", "partial_r2", "effective_rank",
                    "max_concept_to_panel_distance",
                ], value="rho", label="Metric"
            )
            gr.Markdown(
                "Random designs show mean ± one standard deviation. Panel coverage "
                "uses the farthest omitted anchor’s distance to its nearest selected "
                "anchor, averaged over training folds. Smaller is better."
            )
            chart = gr.Plot(curve("all", "rho"))
            gr.on([size.change, measure.change], curve, [size, measure], chart)
        with gr.Tab("Live or local X-Ray"):
            repo = gr.Textbox(label="Public repository", placeholder="owner/model")
            gr.Button("Inspect metadata").click(inspect, repo, gr.JSON())
            gr.Markdown(
                "Live probes accept native models up to 4B parameters. For larger "
                "models, run the command locally and upload response.json."
            )
            gr.Button("Local command").click(local_command, repo, gr.Code())
            upload = gr.File(type="binary", file_types=[".json"])
            results = gr.Dataframe(headers=columns, interactive=False)
            gr.Button("Compare JSON", interactive=not atlas["sample"]).click(
                lambda raw: match(validate_response(raw)), upload, results
            )
            gr.Button("Probe live", interactive=not atlas["sample"]).click(
                live, repo, results, concurrency_limit=1
            )
    return demo


if __name__ == "__main__":
    build().queue(max_size=8).launch(max_file_size="64kb", show_error=False)
