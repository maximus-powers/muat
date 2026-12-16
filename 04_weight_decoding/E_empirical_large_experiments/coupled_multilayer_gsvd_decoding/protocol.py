"""Reuse the upstream executable graders, byte scores and cyclic decoder."""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parent
PRIOR = (
    ROOT.parents[2]
    / "03_behavioral_algebra/E_empirical_large_experiments/cross_family_llm_synthesis"
)
sys.path.insert(0, str(PRIOR))
bench = import_module("benchmark")
models: Any = import_module("models")
sensitivity = import_module("sensitivity")
prior = import_module("subspace_decoder")
sys.path.remove(str(PRIOR))
STATE = Path("/vol/refinement_state/coupled_multilayer_gsvd_decoding")
CLAIM = STATE / "unseal.lock"
COUNTS = {"screen": 16, "probe": 32, "val": 48, "heldout": 64}
DOMAINS = tuple(bench.DOMAINS)
DONORS = ("coder", "coder", "math", "instruct")
RECEIVERS = ("small", "compact")
models.PINS["instruct"] = [
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "31b70e2e869a7173562077fd711b654946d38674",
]
PINS = {name: models.PINS[name] for name in dict.fromkeys((*RECEIVERS, *DONORS))}
ANCHORS = bench.ANCHORS[:32] + [
    f"# Archive batch {i}\ndef record_{i}(rows):\n    return [row['{field}'] for row in rows if row]"
    for i, field in enumerate(["date", "value", "source", "name"] * 8)
]
models.ANCHORS = ANCHORS
BUDGETS = (256, 1024, 4096, 16384, 65536)
RANKS = (4, 16, 64, 256)
ARMS = (
    "prior_single_slot_cyclic_choice_last2mlp",
    "dense_utf8_clr_unpooled_last2mlp",
    "fisher_anchor_gsvd_multilayer_one_shot",
    "coupled_multilayer_gsvd_varpro_backfitting",
    "anchor_keyed_gated_gsvd_varpro",
    "unmodified_base_receiver",
    "shuffled_stream_targets",
    "random_orthogonal_subspaces",
    "static_domain_sum",
)


def partition() -> dict[str, list[tuple[str, int]]]:
    result: dict[str, list[tuple[str, int]]] = {s: [] for s in COUNTS}
    old = bench.partition()
    for domain in DOMAINS:
        ids = [key for split in old for key in old[split] if key[0] == domain]
        offset = 0
        for s, size in COUNTS.items():
            result[s].extend(ids[offset : offset + size])
            offset += size
    return result


def commitments() -> dict[str, list[str]]:
    return {
        s: [bench.digest(f"synthesis/{d}/{i}") for d, i in ids]
        for s, ids in partition().items()
    }


def development(split: str) -> list[Any]:
    if split not in ("screen", "probe", "val") or CLAIM.exists():
        raise PermissionError("Development only")
    return [bench.build(d, i) for d, i in partition()[split]]


def prefixes() -> list[str]:
    templates = (
        "Python list comprehension for batch {}. Next statement: result =",
        "SQL report for table sales_{}. Complete the query: SELECT",
        "For integer n = {}, simplify the following expression:",
        "Record {} is sorted before the next record. Infer the relation:",
    )
    return [templates[j % 4].format(j // 4 + 200) for j in range(256)]


def queries(split: str) -> list[Any]:
    if split == "fit":
        return [
            bench.Query(DOMAINS[j % 4], p, (" a", " b", " c", " d"))
            for j, p in enumerate(prefixes())
        ]
    return list(bench.strip(development(split)))


def score(net: Any, tok: Any, items: list[Any]) -> Tensor:
    scores: Tensor = models.emit(net, models.batches(tok, items))[1]
    return scores.softmax(-1)


def goal(scores: dict[str, Tensor], items: list[Any]) -> Tensor:
    return torch.stack(
        [scores[DONORS[DOMAINS.index(q.domain)]][j] for j, q in enumerate(items)]
    )


def metrics(q: Tensor, t: Tensor, items: list[Any]) -> dict[str, float]:
    ok = [
        item.verify(item.query.choices[int(idx)])
        for item, idx in zip(items, q.argmax(1), strict=True)
    ]
    return {
        "kl": float((t * (t.log() - q.log())).sum(1).mean()),
        "accuracy": sum(ok) / len(ok),
    }
