"""Independent prose and generation prompts for confirmation retention."""

from __future__ import annotations

import math
from typing import Any

PROSE = (
    "Every spring the volunteers repaint the old footbridge. While the first coat dries they walk along the riverbank collecting broken fishing line and counting nests among the reeds.",
    "A narrow brass latch held the lid against the walnut box. Under a square of faded velvet lay three silver thimbles and a spool of ochre silk. A paper label still bore the tailor's initials.",
    "The clay softened slowly under the damp canvas. Lifting one corner, the potter cut a thin slice with a loop of wire and pressed a thumb into the cool surface.",
    "Rain tapped against the skylight above the bindery. A tray of marbled endpapers stood beside the press. The binder trimmed the edges of a folded sheet with a bone folder and a steel rule.",
)
TOPICS = (
    "drying herbs indoors",
    "painting a shop sign",
    "braiding a flax cord",
    "polishing a brass sextant",
    "pruning quince trees",
    "turning a maple bowl on a lathe",
    "cultivating alpine succulents",
    "splicing a hemp rope",
)
FORMS = (
    "Describe a small mishap while",
    "Recall a pleasant childhood memory about",
    "Suggest a quiet place for",
    "Explain a skill involved in",
    "Describe a familiar sound while",
    "Tell a short story about",
    "Share one precaution when",
    "Name a useful tool for",
)


def prompts() -> list[str]:
    return [f"{form} {topic}." for form in FORMS for topic in TOPICS]


def metrics(evidence: dict[str, Any]) -> dict[str, float]:
    rows = evidence["tokens"]
    eos = evidence["eos_token_id"]
    traces = evidence["logprobs"]
    if (
        type(eos) is not int
        or eos < 0
        or len(rows) != 64
        or len(traces) != len(PROSE)
        or not all(traces)
    ):
        raise ValueError("Incomplete held-out retention evidence")
    values = [x for part in traces for x in part]
    if any(
        type(x) not in (float, int) or not math.isfinite(x) or x > 0 for x in values
    ):
        raise ValueError("Invalid log probability")
    rates = []
    for row in rows:
        if (
            not row
            or len(row) > 2048
            or (row[-1] != eos and len(row) != 2048)
            or eos in row[:-1]
            or any(type(x) is not int or x < 0 for x in row)
        ):
            raise ValueError("Invalid natural rollout")
        ids = row[:-1] if row[-1] == eos else row
        grams = [tuple(ids[i : i + 4]) for i in range(len(ids) - 3)]
        rates.append((len(grams) - len(set(grams))) / len(grams) if grams else 0.0)
    return {
        "ppl": math.exp(-math.fsum(values) / len(values)),
        "eos_rate": sum(x[-1] == eos for x in rows) / 64,
        "repetition_rate": math.fsum(rates) / 64,
    }


def retention(model: Any, tok: Any) -> dict[str, Any]:
    import torch

    from pilot.capture import chat, likelihood

    eos = tok.eos_token_id
    traces = []
    tokens = []
    tok.padding_side = "left"
    with torch.inference_mode():
        for text in PROSE:
            ids = torch.tensor(
                [tok.encode(text, add_special_tokens=False)], device=model.device
            )
            lp, _ = likelihood(
                model, ids, torch.ones_like(ids[:, 1:], dtype=torch.bool)
            )
            traces.append(lp.tolist())
        for n in range(0, 64, 8):
            batch = tok(
                [chat(tok, x) for x in prompts()[n : n + 8]],
                padding=True,
                return_tensors="pt",
                add_special_tokens=False,
            ).to(model.device)
            result = model.generate(
                **batch,
                do_sample=False,
                max_new_tokens=2048,
                eos_token_id=eos,
                pad_token_id=tok.pad_token_id,
            )
            for row in result[:, batch.input_ids.size(1) :].tolist():
                tokens.append(row[: row.index(eos) + 1] if eos in row else row)
    from behavioral_algebra.pareto import evaluate_natural_stop_rollouts

    output = {"logprobs": traces, "tokens": tokens, "eos_token_id": eos}
    upstream = evaluate_natural_stop_rollouts(tokens, eos_token_id=eos)
    replay = metrics(output)
    if (
        upstream.eos_rate != replay["eos_rate"]
        or upstream.repetition_rate != replay["repetition_rate"]
    ):
        raise ValueError("Natural completion metrics do not replay")
    return output


def passes(stock: dict[str, float], candidate: dict[str, float]) -> bool:
    return (
        candidate["ppl"] / stock["ppl"] <= 1.005
        and candidate["repetition_rate"] <= stock["repetition_rate"]
        and stock["eos_rate"] >= 0.5
        and candidate["eos_rate"] >= max(0.5, stock["eos_rate"] - 0.01)
    )


def summarize(records: dict[str, Any]) -> dict[str, Any]:
    scores = {arm: metrics(row) for arm, row in records.items()}
    return {
        arm: dict(values, guard_pass=passes(scores[arm.split("/")[0]], values))
        for arm, values in scores.items()
    }
