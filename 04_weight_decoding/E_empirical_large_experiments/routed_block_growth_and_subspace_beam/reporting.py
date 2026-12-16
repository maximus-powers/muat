"""Recompute every validation row from local factors and produce compact tables."""

from __future__ import annotations

import math

import torch
from safetensors.torch import load_file

from circuits import BASE, ISO, MERGED, PLAIN, RANK, Router, float_count, gates, replay
from collect import RECEIVERS
from develop import RESULTS
from evaluate import load, metrics, target
from panel import STATE, keys, oracle
from seal import report


def table(name: str, y: torch.Tensor) -> list[str]:
    data = report(name)
    d = load(name)
    h = d["task"][:, 704:]
    a = d["anchor"]
    labels = torch.tensor([oracle(key) for key in keys("val")])
    title = "SmolLM2-360M" if name == "smol" else "Qwen2.5-0.5B"
    lines = [
        f"## {title}",
        "",
        f"Anchor tokens {data['anchor_tokens']}. Base perplexity {math.exp(data['base_nll']):.4f}. Tap layers {data['layers']}.",
        "",
        "|Arm|K|B|Keep|Rank|Floats|Correct / 192|Python|SQL|Math|Logic|Forward KL|Anchor ratio|Mean active|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in data["rows"]:
        key = row["id"]
        k = row["k"]
        active = float(k)
        edited = h[-1]
        if key != BASE:
            f = load_file(str(STATE / name / (key + ".safetensors")))
            if (
                row["floats"] != float_count(f)
                or (row["method"] != ISO and f["reads"].shape != (k, h.shape[-1], RANK))
                or (f["alpha"] < 0).any()
            ):
                raise ValueError(key)
            edited = replay(h, f)
            if row["method"] == ISO:
                active = float(len(f["alpha"]))
            if row["method"] not in (PLAIN, MERGED, ISO):
                if (
                    not torch.equal(replay(a, f), a[-1].double())
                    or row["anchor_ppl_ratio"] != 1
                ):
                    raise ValueError("anchor change")
                r = Router(*(f[key_] for key_ in Router._fields))
                counts = (gates(h[-1].double(), r) > 0).sum(1)
                if counts.max() > 2:
                    raise ValueError("routing cap")
                active = float(counts.double().mean())
        kl, acc = metrics(edited, d["head"], y, labels)
        if (
            abs(float(kl.mean()) - row["kl"]) > 1e-10
            or float(acc.mean()) != row["accuracy"]
            or acc.reshape(4, -1).mean(1).tolist() != row["by_domain"]
        ):
            raise ValueError(key)
        arm = row["method"]
        if key in data["selected"]:
            arm = f"**{arm}**"
        domain = "|".join(str(int(v)) for v in acc.view(4, -1).sum(1))
        lines.append(
            f"|{arm}|{k}|{row.get('width', '')}|{row.get('keep', '')}|{row.get('rank', 0)}|{row.get('floats', 0)}|{int(acc.sum())}|{domain}|{row['kl']:.6f}|{row['anchor_ppl_ratio']:.6f}|{active:.3f}|"
        )
    lines += [
        "",
        "### Selected router on prose",
        "",
        f"Router {data['selected'][0]}. A passage fires if any scored token has a positive gate before step scaling.",
        "",
        "|Panel|Firing tokens|Token rate|Firing passages|Passage rate|Edited / base PPL|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for panel, stats in data["prose"].items():
        lines.append(
            f"|{panel}|{stats['firing_tokens']}/{stats['tokens']}|{stats['token_rate']:.5%}|"
            f"{stats['firing_passages']}/{stats['passages']}|{stats['passage_rate']:.5%}|{stats['ppl_ratio']:.10f}|"
        )
    lines += [
        "",
        "### Router boundary",
        "",
        "|K|Threshold offset|Anchor false positives (%)|Probe active (%)|Validation active (%)|",
        "|---:|---:|---:|---:|---:|",
    ]
    for r_ in data["boundary"]:
        lines.append(
            f"|{r_['k']}|{r_['offset']:+.2f}|{100 * r_['anchor_fpr']:.3f}|{100 * r_['probe_tpr']:.3f}|{100 * r_['val_tpr']:.3f}|"
        )
    return [*lines, ""]


def render() -> str:
    y = target(
        [load(n)["task"] for n in ("coder", "math", "instruct")], [512, 64, 128, 192]
    )[704:]
    lines = [
        "# Development validation",
        "",
        "Bold rows are frozen for later comparison. Domain counts are out of 48. Lower forward KL (nats) is better. Rank counts allocated directions. Floats include router statistics. Mean active counts nonzero router assignments before step scaling or all groups for ungated edits. The baseline has no edits. Width and keep are inert for the growth controls.",
        "",
    ]
    for name in RECEIVERS:
        lines += table(name, y)
    return "\n".join(lines)


if __name__ == "__main__":
    (RESULTS / "validation.md").write_text(render())
