"""Frozen label likelihoods, label retrieval and matched qualitative examples."""

from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from .anchors import MINDS, SETS, Row
from .extractors import text_vectors
from .geometry_ladder import AUDIO, DINO, SPEECH_TARGET, TARGET, Bank
from .grafter import (
    ARMS,
    SEED,
    CoordinateAblation,
    SpectralAnchorGrafter,
    comparisons,
)
from .inverter import TextOnlySelfPrefixInverter, classify, generate

QUESTIONS = {
    MINDS: "What banking service is requested?",
    SETS[1]: "What command was spoken?",
    SETS[2]: "What broad category describes the image?",
}


def score(scores: Tensor, truth: Tensor, k: int) -> float:
    if not scores.isfinite().all():
        raise ValueError("Nonfinite candidate scores")
    hits = (scores.topk(k, dim=1).indices == truth[:, None]).any(1)
    return float(hits.float().mean())


@torch.no_grad()
def evaluate(
    bank: Bank, sensory: Bank, tables: dict[str, list[Row]],
    grafter: SpectralAnchorGrafter, ablation: CoordinateAblation,
    model: Any, proc: Any, inverter: TextOnlySelfPrefixInverter,
) -> tuple[list[Row], list[Row], list[Row]]:
    results, examples, predictions = [], [], []
    for source in (*AUDIO, DINO):
        target = bank[SPEECH_TARGET if source in AUDIO else TARGET]
        arms = comparisons(grafter, ablation, bank[source], target)
        offset = 0
        for task in (SETS[:2] if source in AUDIO else SETS[2:]):
            rows = tables[task]
            x = sensory[source][offset:offset + len(rows)]
            offset += len(rows)
            labels = sorted({row["label"] for row in rows})
            truth = torch.tensor(
                [labels.index(row["label"]) for row in rows], device=model.device
            )
            prototypes = text_vectors(model, proc, labels, True)
            prompt = QUESTIONS[task] + " Answer:"
            rng = torch.Generator().manual_seed(SEED)
            chosen = torch.randperm(len(rows), generator=rng)[:4].tolist()
            # Partition the four examples per speech task across encoders.
            selected = (
                chosen[AUDIO.index(source)::len(AUDIO)] if source in AUDIO else chosen
            )
            cases = [{
                "source": source, "task": task, "prompt": prompt,
                "input": rows[j]["description"], "label": rows[j]["label"],
                "index": rows[j]["index"], "answers": {},
            } for j in selected]
            for name, mapping in arms.items():
                h = mapping(x).float().to(model.device)
                prefix = inverter(h)
                scores = classify(model, proc, prefix, labels, prompt)
                sim = F.normalize(h) @ F.normalize(prototypes).T
                results.append({
                    "source": source, "task": task, "arm": name, "n": len(rows),
                    "accuracy": score(scores, truth, 1),
                    "r1": score(sim, truth, 1), "r5": score(sim, truth, 5),
                })
                predictions.append({
                    "source": source, "task": task, "arm": name, "labels": labels,
                    "log_likelihood": scores.tolist(), "cosine": sim.tolist(),
                    "truth": truth.tolist(), "indices": [row["index"] for row in rows],
                })
                if name in (ARMS[0], ARMS[4], ARMS[6]):
                    answers = generate(model, proc, prefix[selected], prompt)
                    for case, answer in zip(cases, answers, strict=True):
                        case["answers"][name] = answer
            examples.extend(cases)
    return results, examples, predictions
