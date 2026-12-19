"""Read-only Gradio workbench for a pinned release."""

import csv
import hashlib
import html
import json
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import plotly.graph_objects as go
import requests
from safetensors.numpy import load_file, save_file

OUT = Path("/pilot/release")


def read(name):
    return json.loads((OUT / name).read_text())


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clean(value):
    return str(value).replace(chr(8212), "-").replace(chr(8211), "-")


def table(items):
    if not items:
        return []
    return [
        [
            clean(x)
            if isinstance(x, str)
            else round(x, 6)
            if isinstance(x, float)
            else x
            for x in r.values()
        ]
        for r in items
    ]


def scale(n):
    if not n:
        return "Unknown"
    return next(
        (
            label
            for limit, label in [
                (5e8, "<0.5B"),
                (1.5e9, "0.5-1.5B"),
                (4e9, "1.5-4B"),
                (14e9, "4-14B"),
                (34e9, "14-34B"),
                (72e9, "34-72B"),
                (2e11, "72-200B"),
            ]
            if n < limit
        ),
        "200B+",
    )


def size(n):
    return f"{n / 1e9:.3f}B" if n and n >= 1e9 else f"{n / 1e6:.1f}M" if n else "?"


def subset(items, modality, arch, bracket):
    return [
        r
        for r in items
        if modality in ("All", r["modality"])
        and arch in ("All", r["architecture"])
        and bracket in ("All", scale(r["parameters"]))
    ]


def new_figure(rows):
    fig = go.Figure()
    colors = ["#135f69", "#ce5121", "#8767bb", "#3471c3", "#a97d08", "#444c56"]
    for kind, color in zip(sorted({r["modality"] for r in rows}), colors):
        part = [r for r in rows if r["modality"] == kind]
        fig.add_scatter(
            x=[r["x"] for r in part],
            y=[r["y"] for r in part],
            mode="markers",
            name=kind,
            text=[r["name"] for r in part],
            hovertemplate="%{text}<extra></extra>",
            marker={
                "size": [13 if r["origin"] == "Gate 1" else 9 for r in part],
                "color": color,
                "line": {"color": "white", "width": 1},
                "opacity": 0.87,
            },
        )
    fig.update_layout(
        height=355,
        margin={"l": 20, "r": 18, "t": 15, "b": 22},
        legend={"orientation": "h", "y": -0.1},
        plot_bgcolor="#f3f7f6",
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#478180"},
    )
    fig.update_xaxes(showticklabels=False, gridcolor="white", zeroline=False)
    fig.update_yaxes(showticklabels=False, gridcolor="white", zeroline=False)
    return fig


def fingerprint(r, rows):
    v = np.array(r["code"])
    cousins = sorted(
        [
            (
                float(
                    np.dot(v, q["code"]) / np.linalg.norm(v) / np.linalg.norm(q["code"])
                ),
                q["name"],
            )
            for q in rows
            if q["family"] != r["family"]
        ],
        reverse=True,
    )
    bars = "".join(
        f'<i style="display:block;background:{"#ca6236" if x < 0 else "#087b76"};height:{min(100, abs(x) * 35):.1f}%;flex:1"></i>'
        for x in v
    )
    return f"""<div class="record"><strong>{html.escape(r["name"])}</strong><p>{r["architecture"]} / {r["family"]} / {size(r["parameters"])} total / {size(r.get("active", r["parameters"]))} active</p>
 <div style="height:80px;display:flex;gap:1px;align-items:center">{bars}</div>
 <p>128 coordinates / teal positive, rust negative</p><b>Closest other families by cosine</b>
 {"".join(f"<p>{html.escape(n)} <b>{score:.4f}</b></p>" for score, n in cousins[:3])}</div>"""


def xray(repo, metrics):
    import modal

    allow = {
        r["name"]: r
        for key, r in metrics.items()
        if key in ("tiny", "text", "vision", "audio")
    }
    if repo not in allow:
        raise gr.Error("Choose a registered compact model.")
    quota = modal.Dict.from_name("yoneda-pilot-xray-v1", create_if_missing=True)
    slot = next(
        (i for i in range(12) if quota.put(str(i), repo, skip_if_exists=True)), None
    )
    if slot is None:
        return {"status": "Pilot quota used. Cached fingerprints remain available."}
    m = allow[repo]
    resp = requests.get(
        f"https://huggingface.co/api/models/{repo}/revision/{m['revision']}", timeout=10
    )
    resp.raise_for_status()
    meta = resp.json()
    from replay import replay

    key = next(k for k, r in metrics.items() if r["name"] == repo)
    tokens = load_file(OUT / "probe-tokens.safetensors")[key]
    rebuilt = replay(OUT / "trunk.safetensors", tokens)
    reference = np.asarray(m["code"])
    cosine = float(
        rebuilt @ reference / (np.linalg.norm(rebuilt) * np.linalg.norm(reference))
    )
    return {
        "model": repo,
        "revision_confirmed": meta["sha"] == m["revision"],
        "live_safe_files": sum(
            x["rfilename"].endswith(".safetensors") for x in meta["siblings"]
        ),
        "remaining_checks": 11 - slot,
        "recorded_L40S_seconds": m["warm128_s"],
        "live_cpu_fingerprint": rebuilt.tolist(),
        "cosine_to_record": min(1.0, cosine),
    }


def operations():
    modes = {}
    for key in ["vision", "audio"]:
        if (OUT / f"{key}-bridge.json").exists():
            data = read(f"{key}-bridge.json")
            modes["Spectral bridge / " + key] = (
                data.pop("queries"),
                data,
                key + ".safetensors",
            )
    for key in ["olmoe", "qwen"]:
        if (OUT / f"{key}-routes.json").exists():
            d = read(f"{key}-routes.json")
            m = d["merge"]
            modes["Expert alignment / " + key] = (
                m.pop("rows"),
                dict(**m, pass_gate=d["merge_pass"]),
                None,
            )
    if (OUT / "lora.json").exists():
        for task, r in read("lora.json")["tasks"].items():
            modes["Protected LoRA merge / " + task] = (
                r.pop("examples"),
                r,
                "merge/protected/adapter_model.safetensors",
            )
    if (OUT / "transfer.json").exists():
        for task, r in read("transfer.json").items():
            modes["Label transfer / " + task] = (
                r.pop("examples"),
                r,
                "transfer.safetensors",
            )
    return modes


def estimate(count, adapter_share, metrics, swap):
    n = int(count)
    ratio = float(adapter_share) / 100
    if not 1 <= n <= 50000 or not 0 <= ratio <= 1:
        raise gr.Error("Use 1 to 50,000 models and a percentage from 0 to 100.")

    def load_and_run(k):
        return metrics[k]["warm128_s"] + metrics[k]["cold_s"]

    small = np.mean([load_and_run(k) for k in ("vision", "audio", "tiny", "text")])
    backbone = np.mean([load_and_run(k) for k in ("base", "olmoe", "qwen")])
    adapter = np.mean([load_and_run(k) for k in ("lol_379", "lol_400")]) + np.mean(swap)
    total = round(n * ratio)
    warm = (n - total) * (6 * small + backbone) / 7 + total * adapter
    return [
        [name, round(seconds / 3600, 3), round(seconds * 2.4352 / 3600, 2)]
        for name, seconds in [
            (
                "Cache the Mistral base",
                warm + min(1, total) * metrics["base"]["cold_s"],
            ),
            ("Reload each time", warm + total * metrics["base"]["cold_s"]),
        ]
    ]


def build():
    manifest = read("manifest.json")
    metrics = read("metrics.json")
    rows = list(metrics.values()) + read("atlas.json")
    readiness = list(csv.DictReader((OUT / "readiness.csv").open()))
    modes = operations()
    edit_keys = [
        k for k in ("olmoe", "qwen", "tiny") if (OUT / f"{k}-edit.json").exists()
    ]
    data = np.array([r["code"] for r in rows])
    u, s, _ = np.linalg.svd(data - data.mean(0), full_matrices=False)
    for r, (x, y) in zip(rows, u[:, :2] * s[:2]):
        r.update(x=x, y=y)
    by_name = {r["name"]: r for r in rows}

    def inspect(name):
        if name not in by_name:
            return "", {}, []
        r = by_name[name]
        key = next((k for k, v in metrics.items() if v["name"] == name), "")
        route = (
            read(key + "-routes.json")
            if key in ("qwen", "olmoe") and (OUT / (key + "-routes.json")).exists()
            else {}
        )
        return (
            fingerprint(r, rows),
            {k: v for k, v in (r | route).items() if k not in ("merge", "x", "y")},
            [[name]],
        )

    def filter_atlas(m, a, b):
        part = subset(rows, m, a, b)
        names = [r["name"] for r in part]
        return (
            new_figure(part),
            [
                [
                    r["name"],
                    r["family"],
                    r["modality"],
                    size(r["parameters"]),
                    size(r.get("active", r["parameters"])),
                    r["origin"],
                ]
                for r in part
            ],
            gr.update(choices=names, value=names[0] if names else None),
        )

    def compare(name, index):
        examples, values, path = modes[name]
        i = min(max(0, int(index) - 1), len(examples) - 1)
        return (
            values,
            examples[i],
            str(OUT / path) if path else None,
            gr.update(maximum=len(examples), value=i + 1),
        )

    def reset(key):
        if key not in edit_keys:
            raise gr.Error("Unknown target")
        r = read(key + "-edit.json")
        verified = (
            checksum(OUT / (key + "-overlay.safetensors")) == r["overlay_sha256"]
            and r["base_sha256"] == r["rollback_sha256"]
        )
        if not verified:
            raise gr.Error("Receipt mismatch")
        return (
            [],
            "Base selected. GPU rollback verified against SHA-256 " + r["base_sha256"],
            [],
            None,
            "",
        )

    cache = Path(tempfile.mkdtemp())

    def replay(key, selected, protection):
        if key not in edit_keys:
            raise gr.Error("Unknown target")
        r = read(key + "-edit.json")
        ids = sorted({int(i) - 1 for i in selected})
        if not ids or not all(0 <= i < 8 for i in ids):
            raise gr.Error("Select one or more of the eight requests.")
        mask = str(sum(1 << i for i in ids))
        v = r["variants"][mask]
        kl = np.array(v["kl"])
        window = {
            "All 32": slice(None),
            "First 16": slice(0, 16),
            "Last 16": slice(16, None),
        }[protection]
        base = load_file(OUT / (key + "-overlay.safetensors"))
        coeff = load_file(OUT / (key + "-coefficients.safetensors"))[mask]
        dest = cache / f"{key}-{mask}.safetensors"
        if not dest.exists():
            save_file(
                {"projected_keys": base["projected_keys"][ids], "values": coeff},
                dest,
                metadata={
                    "base_sha256": r["base_sha256"],
                    "target": "last_block_output",
                },
            )
        touched = set(v["touched"])
        routed = {e for i in ids for e in r["rows"][i]["routed"]}
        cells = "".join(
            f'<span style="background:{"#09685f" if e in touched else "#966413" if e in routed else "#566370"}">{e}</span>'
            for e in range(r["experts"])
        )
        table_rows = [
            [
                r["rows"][i]["direct"],
                r["rows"][i]["target"],
                r["rows"][i]["before"],
                v["outputs"][i],
                r["rows"][i]["paraphrase"],
                r["rows"][i]["paraphrase_before"],
                v["outputs"][i + 8],
            ]
            for i in ids
        ]
        value = max(0.0, float(kl[window].mean()))
        change = ""
        if key in ("olmoe", "qwen"):
            drift = read("routed-drift.json")[key][mask]
            change = f" / Yoneda block code cosine distance {drift['code_cosine_distance']:.5g} / relative block change {drift['relative_change']:.5g}"
        message = f"**{len(ids)} rules** / mean protected KL {value:.6g} nat {change} / {len(touched)} of {r['experts']} paths updated. All 32 prompts constrained."

        return (
            message,
            table_rows,
            str(dest),
            f'<div class="touch">{cells}</div><p>Green updated / amber routed only / slate frozen. Router and shared path stay frozen where present.</p>',
        )

    css = """.gradio-container{max-width:1240px!important;margin:auto} .mast{background:#0c3538;color:white;padding:25px 28px;border-radius:12px;margin:10px 0}.mast h1{font-size:30px;line-height:1.4;color:white!important;letter-spacing:-1px}.mast p{color:#cbe7dc!important;overflow-wrap:anywhere}.record{padding:16px;border:1px solid #779e9c;border-radius:10px}.record p{margin:8px 0!important;overflow-wrap:anywhere}.touch{display:grid;grid-template-columns:repeat(8,minmax(20px,1fr));gap:4px}.touch span{color:white;text-align:center;padding:6px;border-radius:4px}"""
    with gr.Blocks(
        title="Yoneda-v1 Pilot Prototype",
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
        css=css,
        analytics_enabled=False,
    ) as demo:
        passed = sum(manifest["gates"].values())
        gr.HTML(
            f"""<header class="mast"><h1>Yoneda-v1 Pilot Prototype</h1><p>{len(rows)} model records / {len(metrics)} L40S measurements / {passed} of {len(manifest["gates"])} component checks passed</p><p>Review the two missed checks: Qwen routing agreement and the tiny dense edit.</p><p>Shared trunk SHA-256 <code>{manifest["trunk"]}</code></p></header>"""
        )
        with gr.Tabs(selected="atlas") as tabs:
            with gr.Tab("1. Explore & X-Ray Atlas", id="atlas"):
                gr.Markdown(
                    "MUAT asks what observations determine. Yoneda maps responses on a fixed panel S_P(f) to a 128-number fingerprint. The map shows its first two principal components. Similarity depends on that panel."
                )
                with gr.Row():
                    filters = [
                        gr.Dropdown(
                            ["All"] + sorted({f(r) for r in rows}),
                            value="All",
                            label=label,
                        )
                        for label, f in [
                            ("Modality", lambda r: r["modality"]),
                            ("Architecture", lambda r: r["architecture"]),
                            ("Scale", lambda r: scale(r["parameters"])),
                        ]
                    ]
                initial = filter_atlas("All", "All", "All")
                with gr.Row():
                    with gr.Column(scale=6):
                        plot = gr.Plot(value=initial[0], show_label=False)
                    with gr.Column(scale=5):
                        model = gr.Dropdown(
                            list(by_name),
                            value=rows[0]["name"],
                            label="Inspect a model",
                        )
                        panel = gr.HTML(fingerprint(rows[0], rows))
                with gr.Row():
                    send = gr.Button("Send to Merge & Transfer", variant="primary")
                    edit = gr.Button("Open in Surgical Editor")
                with gr.Accordion("Fingerprint, routing and timing", open=False):
                    details = gr.JSON(value=inspect(rows[0]["name"])[1])
                atlas = gr.Dataframe(
                    value=initial[1],
                    headers=[
                        "Model",
                        "Family",
                        "Modality",
                        "Total",
                        "Active",
                        "Source",
                    ],
                    interactive=False,
                    max_height=280,
                )
                gr.Markdown(
                    "Atlas rows use reported parameter totals. LoRA counts refer to the adapter. Routed counts include shared paths and the selected experts per token."
                )
                for ctl in filters:
                    ctl.change(
                        filter_atlas, filters, [plot, atlas, model], api_name=False
                    )
                model.change(
                    lambda name: inspect(name)[:2],
                    model,
                    [panel, details],
                    api_name="inspect_model",
                )

                def pick(evt: gr.SelectData):
                    return evt.row_value[0]

                atlas.select(pick, None, model, api_name=False)
                with gr.Accordion("Screen 500 Hub repositories", open=False):
                    gr.Markdown(
                        "Metadata screening only. Eligibility still requires a real load and forward pass."
                    )
                    status = gr.Dropdown(
                        ["All"] + sorted({x["status"] for x in readiness}),
                        value="All",
                        label="Readiness",
                    )
                    screen = gr.Dataframe(
                        value=table(readiness),
                        headers=list(readiness[0]),
                        interactive=False,
                    )
                    status.change(
                        lambda value: table(
                            [r for r in readiness if value in ("All", r["status"])]
                        ),
                        status,
                        screen,
                        api_name="screen",
                    )
                    gr.File(
                        value=str(OUT / "readiness.csv"),
                        label="Pinned screening results",
                    )
                if (OUT / "scaling.json").exists():
                    with gr.Accordion("Scaling costs and throughput", open=False):
                        gr.Markdown(
                            "Scenario based on the measured 128-probe passes. Mix of 60% small models, 30% adapters, 10% 7B-class or routed backbones. Volume loads only. Frontier giants still need separate measurements."
                        )
                        runtime = read("lora.json")["swap"]["swap_seconds"]
                        with gr.Row():
                            count = gr.Slider(
                                minimum=1,
                                maximum=50000,
                                step=1,
                                value=10000,
                                label="Models",
                            )
                            share = gr.Slider(
                                minimum=0,
                                maximum=100,
                                step=1,
                                value=30,
                                label="Adapters (%)",
                            )
                        preview = gr.Dataframe(
                            headers=["Base policy", "Hours on one L40S", "USD"],
                            value=estimate(10000, 30, metrics, runtime),
                            interactive=False,
                        )
                        for slider in (count, share):
                            slider.release(
                                lambda n, a: estimate(n, a, metrics, runtime),
                                [count, share],
                                preview,
                                api_name=False,
                            )
                        gr.Markdown(
                            "The remaining models use six small checkpoints per larger backbone. Reference scenarios below fix the adapter share at 30%."
                        )
                        costs = read("scaling.json")
                        gr.Dataframe(
                            value=table(costs),
                            headers=list(costs[0]),
                            interactive=False,
                        )
                with gr.Accordion("X-Ray Public SafeTensors Repo", open=False):
                    gr.Markdown(
                        "Live metadata check against the pinned Hub revision. Run the shared encoder on cached L40S probe tokens and compare the result with the original fingerprint. The pilot allows 12 checks across all visitors."
                    )
                    allow = [
                        r["name"]
                        for k, r in metrics.items()
                        if k in ("tiny", "vision", "text", "audio")
                    ]
                    public = gr.Dropdown(
                        allow, value=allow[0], label="Verified compact checkpoint"
                    )
                    gr.Button("X-Ray Public SafeTensors Repo").click(
                        lambda name: xray(name, metrics),
                        public,
                        gr.JSON(),
                        api_name="xray_public",
                    )
            with gr.Tab("2. Merge & Transfer", id="transfer"):
                gr.Markdown(
                    "Two models can assign different weights to the same behavior. Compare mappings fitted from paired observations with their controls. Each example is a recorded query."
                )
                if modes:
                    first = next(iter(modes))
                    a, b, c, _ = compare(first, 1)
                    mode = gr.Dropdown(
                        list(modes), value=first, label="Operation and source"
                    )
                    index = gr.Slider(
                        1,
                        len(modes[first][0]),
                        value=1,
                        step=1,
                        label="Held-out example",
                    )
                    with gr.Row():
                        summary = gr.JSON(value=a, label="Gate and controls")
                        example = gr.JSON(value=b, label="Query and comparison")
                    artifact = gr.File(
                        value=c, label="Recorded artifact, where applicable"
                    )
                    mode.change(
                        lambda name: compare(name, 1),
                        mode,
                        [summary, example, artifact, index],
                        api_name="compare_operation",
                    )
                    index.release(
                        lambda name, i: compare(name, i)[1],
                        [mode, index],
                        example,
                        api_name="query",
                    )
                    gr.Markdown(
                        "The LoRA file requires its matching PEFT config. Transfer applies to the named candidate labels. Expert alignment compares a hidden permutation of the same model."
                    )
                    if (OUT / "merge/protected/adapter_config.json").exists():
                        gr.File(
                            value=str(OUT / "merge/protected/adapter_config.json"),
                            label="PEFT config",
                        )
                else:
                    gr.Markdown("No completed transfer receipt.")
            with gr.Tab("3. Edit & Steer", id="edit"):
                gr.Markdown(
                    "A protected edit changes the response at selected prompts while constraining other readings of S_P(f). Replay a measured subset of the counterfactual color rules. Custom live edits are queued for a later run."
                )
                if edit_keys:
                    target = gr.Dropdown(
                        edit_keys, value=edit_keys[0], label="Final block"
                    )
                    rules = read(edit_keys[0] + "-edit.json")["rows"]
                    choices = gr.CheckboxGroup(
                        [
                            (r["direct"] + " " + r["target"].strip(), str(i + 1))
                            for i, r in enumerate(rules)
                        ],
                        value=["1"],
                        label="Select one or more requests",
                    )
                    protection = gr.Radio(
                        ["All 32", "First 16", "Last 16"],
                        value="All 32",
                        label="Protected caption panel to inspect",
                    )
                    with gr.Row():
                        apply = gr.Button("Replay surgical overlay", variant="primary")
                        undo = gr.Button("Rollback and verify SHA-256")
                    result = gr.Markdown()
                    output = gr.Dataframe(
                        headers=[
                            "Request",
                            "Target",
                            "Before",
                            "After",
                            "Paraphrase",
                            "Before",
                            "After",
                        ],
                        interactive=False,
                    )
                    gr.Markdown("### Routed Expert Touch Map")
                    heat = gr.HTML()
                    overlay = gr.File(label="Low-rank overlay for this selection")
                    apply.click(
                        replay,
                        [target, choices, protection],
                        [result, output, overlay, heat],
                        api_name="replay_edit",
                    )
                    undo.click(
                        reset,
                        target,
                        [choices, result, output, overlay, heat],
                        api_name="rollback",
                    )
                    target.change(
                        reset,
                        target,
                        [choices, result, output, overlay, heat],
                        api_name=False,
                    )
                else:
                    gr.Markdown("No completed edit receipt.")
        hint = gr.Markdown()

        def navigate(name, dest):
            k = next((k for k, r in metrics.items() if r["name"] == name), "")
            if dest == "edit" and k in edit_keys:
                return gr.update(selected=dest), gr.update(value=k), ""
            linked = {
                "vision": "vision",
                "audio": "audio",
                "lol_379": "lol_379",
                "lol_400": "lol_400",
                "olmoe": "olmoe",
                "qwen": "qwen",
                "base": "lol_379",
                "text": "vision",
            }
            op = next((op for op in modes if op.endswith(linked.get(k, "?"))), None)
            if dest == "transfer" and op:
                return gr.update(selected=dest), gr.update(value=op), ""
            return (
                gr.update(),
                gr.update(),
                "This model has no receipt for that operation. Select a measured source in the destination tab.",
            )

        if modes:
            send.click(
                lambda name: navigate(name, "transfer"),
                model,
                [tabs, mode, hint],
                api_name=False,
            )
        if edit_keys:
            edit.click(
                lambda name: navigate(name, "edit"),
                model,
                [tabs, target, hint],
                api_name=False,
            )
        with gr.Accordion("Verification ledger", open=False):
            gr.JSON(value=manifest["gates"])
            gr.File(value=str(OUT / "manifest.json"), label="Release hashes")
    return demo


def serve():
    from fastapi import FastAPI

    return gr.mount_gradio_app(
        FastAPI(),
        build(),
        path="/",
        allowed_paths=[str(OUT)],
        blocked_paths=["/pilot/input", "/pilot/src"],
        show_error=False,
    )
