"""Render the development tables from validated measurements."""

from __future__ import annotations
from grid import PRICE, PARTITIONS
from metrics import PARAMS, Row
from score_frozen import ROOT, verify_development


def render(board: Row) -> str:
    lines = [
        "# Development measurements",
        "",
        "All comparisons use paired hardware. Each stack holds the full set of",
        "weights. Prefill processes 128 tokens and decode advances one token.",
        "Costs use seconds of GPU time per million tokens at the listed rate.",
        "The p95 is the largest of eleven warm samples. GB read is the modeled",
        "weight traffic per token. GiB is the sum of allocator peaks.",
        "",
    ]
    for chip in PRICE:
        data = board[chip]
        lines.extend(
            [
                f"## {PARTITIONS[chip]} x {chip}",
                "",
                "| Model | Phase | Tokens/s | p50 ms | p95 ms | Peak GiB | GB read | USD/1M |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name in PARAMS:
            for phase in ("prefill", "decode"):
                s = data["layout"][name][phase]
                lines.append(
                    f"| {name} | {phase} | {s['tokens_s']:.2f} | {s['p50_ms']:.2f} | {s['p95_ms']:.2f} | {s['peak_gib']:.2f} | {s['weight_bytes_per_token'] / 1e9:.3f} | {s['gpu_usd_per_million']:.2f} |"
                )
        d = data["layout"]["ultra"]["decode"]
        lines.extend(
            [
                "",
                f"Ultra-Circuit used {d['active_experts']:.0f} real slots across the stack on the decode step",
                f"({d['active_parameters'] / 1e9:.3f}B active parameters). Its decode cost was {data['ultra_over_14']:.2f} times",
                f"dense 14B cost. Dense 70B cost was {data['dense70_over_ultra']:.2f} times Ultra-Circuit cost.",
                "",
            ]
        )
    lines.extend(
        [
            "## Single layer",
            "",
            "Median latency ratios across all nonzero-k cells. A ratio above one",
            "favors the denominator. PEER runs eagerly, so its graph comparison",
            "also includes the effect of eliminating host launches.",
            "",
            "| GPU | PEER / eager | PEER / compiled | PEER / graph | Linear / product at 4096 | At 16384 | At 65536 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for chip in PRICE:
        ratios = board[chip]["grid"]["ratios"]
        values = [
            ratios["peer_over_" + mode] for mode in ("eager", "compile", "graph")
        ] + [ratios[f"linear_over_product_E{e}"] for e in (4096, 16384, 65536)]
        lines.append(f"| {chip} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
    lines.extend(
        [
            "",
            "## Live vLLM generation",
            "",
            "One GPU and an eight-token completion. Costs include prompt processing.",
            "",
            "| GPU | Mode | Tokens/s | p50 ms | p95 ms | Peak GiB | USD/1M | Graphs | Reference match |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for chip in PRICE:
        for key, label in (("serving", "graph"), ("eager_serving", "eager")):
            s = board[chip][key]
            lines.append(
                f"| {chip} | {label} | {s['tokens_s']:.2f} | {s['p50_ms']:.2f} | {s['p95_ms']:.2f} | {s['peak_gib']:.2f} | {s['gpu_usd_per_million']:.2f} | {s['graphs']} | {'yes' if s['parity'] else 'no'} |"
            )
    lines.extend(
        [
            "",
            "On L4, BF16 greedy generation first differed at token 4. The reference",
            "emitted 158 and vLLM emitted 70 in both eager and graph execution.",
            "",
            "## Full-stack numerical controls",
            "",
            "Maximum absolute BF16 logit difference against Ultra-Circuit and the",
            "greedy output indices at the end of prefill and decode. The largest",
            "difference was 0.05078125 for PEER prefill on L40S.",
            "",
            "| GPU | Method | Prefill error | Decode error | First ID | Next ID |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for chip in PRICE:
        for name in ("ultra", "peer", "unfolded"):
            x = board[chip]["layout"][name]
            a, b = x["prefill"], x["decode"]
            lines.append(
                f"| {chip} | {name} | {a['max_abs_logit_error']:.7f} | {b['max_abs_logit_error']:.7f} | {a['token']} | {b['token']} |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(verify_development(ROOT)[1]), end="")
