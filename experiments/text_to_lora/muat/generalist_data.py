"""Data assembly for the multi-domain generalist.

- Assigns the 32 verified families to 8 packs (one family per pillar each).
- Streams rows at each source's pinned `revision`, groups them by distinct
  normalized input, and cuts disjoint `fit` / `dev` / `test` pools.
- Defines the per-pack adapter bank (four single-pillar, two pairs, one
  skewed four-pillar mixture; the blind balanced reference is calibration
  only and not part of the decoder roster) and draws
  pillar-stratified training mixtures for each member.
- Loads probe prompts, LiveCodeBench items for both grading interfaces, and
  the digest buckets used to quarantine the confirmatory panel.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .data import (
    PILLARS,
    assert_normalized_prompt_disjointness,
    build_one_way_text_digests,
    normalize_text,
    sha256_text,
)
from .generalist import sample_stratified_calibration_prompts

BANK_SPECS: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
    ("single_coding", (1.0, 0.0, 0.0, 0.0)),
    ("single_science_math", (0.0, 1.0, 0.0, 0.0)),
    ("single_general_knowledge", (0.0, 0.0, 1.0, 0.0)),
    ("single_knowledge_work_if", (0.0, 0.0, 0.0, 1.0)),
    ("pair_coding_science_math", (0.5, 0.5, 0.0, 0.0)),
    ("pair_general_knowledge_knowledge_work_if", (0.0, 0.0, 0.5, 0.5)),
    ("skewed_four_pillar", (0.4, 0.3, 0.2, 0.1)),
    ("blind_balanced", (0.25, 0.25, 0.25, 0.25)),
)
SINGLE_NAMES: tuple[str, ...] = tuple(f"single_{p}" for p in PILLARS)
BLIND_NAME = "blind_balanced"


@dataclass
class FamilyPools:
    """Disjoint prompt/response pools for one source family."""

    family_id: str
    pillar: str
    fit: list[dict[str, str]] = field(default_factory=list)
    dev: list[dict[str, str]] = field(default_factory=list)
    test: list[dict[str, str]] = field(default_factory=list)


def assign_packs(
    families: Sequence[Mapping[str, Any]], n_packs: int = 8
) -> list[dict[str, Mapping[str, Any]]]:
    """Pack `k` takes the `k`-th family (sorted by id) of every pillar."""
    by_pillar: dict[str, list[Mapping[str, Any]]] = {p: [] for p in PILLARS}
    for fam in families:
        by_pillar[str(fam["pillar"])].append(fam)
    for pillar, fams in by_pillar.items():
        fams.sort(key=lambda f: str(f["family_id"]))
        if len(fams) < n_packs:
            raise ValueError(f"Pillar {pillar!r} has {len(fams)} < {n_packs} families.")
    return [{p: by_pillar[p][k] for p in PILLARS} for k in range(n_packs)]


def row_to_pair(row: Mapping[str, Any], source: Mapping[str, Any]) -> dict[str, str]:
    """Map a raw row to `{prompt, response}` using the registry's field names."""
    prompt = str(row.get(source["prompt_field"]) or "").strip()
    extra = row.get("input")
    if (
        source["prompt_field"] != "input"
        and "input" in (source.get("verified_columns") or ())
        and isinstance(extra, str)
        and extra.strip()
    ):
        prompt = f"{prompt}\n\n{extra.strip()}"
    resp = row.get(source["response_field"])
    if isinstance(resp, list):
        resp = resp[0] if resp else ""
    return {"prompt": prompt, "response": str(resp or "").strip()}


def stream_source_rows(
    source: Mapping[str, Any], max_rows: int
) -> list[dict[str, str]]:
    """Stream up to `max_rows` usable pairs at the source's pinned revision."""
    import datasets

    config = source.get("config")
    rows = datasets.load_dataset(
        str(source["dataset_id"]),
        None if config in (None, "", "default") else str(config),
        split=str(source["split"]),
        revision=str(source["revision"]),
        streaming=True,
    )
    out: list[dict[str, str]] = []
    for row in rows:
        pair = row_to_pair(row, source)
        if pair["prompt"] and pair["response"]:
            out.append(pair)
        if len(out) >= max_rows:
            break
    return out


def split_distinct_pools(
    family_id: str,
    pillar: str,
    pairs: Iterable[Mapping[str, str]],
    *,
    n_fit: int,
    n_dev: int,
    n_test: int,
) -> FamilyPools:
    """Keep one pair per distinct normalized prompt, then cut fit/dev/test."""
    seen: set[str] = set()
    distinct: list[dict[str, str]] = []
    for pair in pairs:
        key = sha256_text(normalize_text(pair["prompt"]))
        if key in seen:
            continue
        seen.add(key)
        distinct.append(dict(pair))
    need = n_fit + n_dev + n_test
    if len(distinct) < need:
        raise ValueError(f"{family_id}: {len(distinct)} distinct prompts < {need}.")
    pools = FamilyPools(
        family_id,
        pillar,
        fit=distinct[:n_fit],
        dev=distinct[n_fit : n_fit + n_dev],
        test=distinct[n_fit + n_dev : need],
    )
    assert_normalized_prompt_disjointness(
        {
            "fit": [x["prompt"] for x in pools.fit],
            "dev": [x["prompt"] for x in pools.dev],
            "test": [x["prompt"] for x in pools.test],
        }
    )
    return pools


def bank_training_mixture(
    pack: Mapping[str, FamilyPools],
    weights: Sequence[float],
    *,
    n_examples: int,
    seed: int,
) -> list[dict[str, str]]:
    """Pillar-stratified fit examples for one bank member (largest remainder)."""
    keyed = {
        p: [f"{p}\x1f{i}" for i in range(len(pack[p].fit))] for p in PILLARS
    }
    picked = sample_stratified_calibration_prompts(
        keyed, weights, total_prompts=n_examples, seed=seed
    )
    out = []
    for key in picked["prompts"]:
        pillar, idx = key.split("\x1f")
        out.append({**pack[pillar].fit[int(idx)], "pillar": pillar})
    random.Random(seed).shuffle(out)
    return out


def load_probe_prompts(
    probe_sources: Mapping[str, Mapping[str, Any]], n_per_pillar: int
) -> dict[str, list[str]]:
    """Prompts from the four disjoint probe sources (calibration only)."""
    return {
        pillar: [p["prompt"] for p in stream_source_rows(src, n_per_pillar)]
        for pillar, src in probe_sources.items()
    }


def livecodebench_prompt(item: Mapping[str, Any]) -> str:
    """One prompt per interface; both ask for a single fenced Python block."""
    question = str(item["question"]).strip()
    if item["interface"] == "functional":
        return (
            f"{question}\n\nComplete the following starter code and return the "
            f"full solution in one ```python block.\n```python\n"
            f"{str(item.get('starter_code') or '').strip()}\n```"
        )
    return (
        f"{question}\n\nWrite a Python program that reads standard input and "
        "prints the answer to standard output. Return it in one ```python block."
    )


def parse_livecodebench_row(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Normalize a `code_generation_lite` row to the sandbox item schema."""
    tests = row.get("public_test_cases")
    tests = json.loads(tests) if isinstance(tests, str) else list(tests or [])
    if not tests:
        return None
    meta = row.get("metadata")
    meta = json.loads(meta) if isinstance(meta, str) and meta else dict(meta or {})
    kinds = {str(t.get("testtype", "stdin")) for t in tests}
    interface = "functional" if kinds == {"functional"} else "stdin"
    if interface == "functional" and not meta.get("func_name"):
        return None
    return {
        "item_id": f"lcb:{row.get('question_id')}",
        "question": str(row.get("question_content") or ""),
        "starter_code": str(row.get("starter_code") or ""),
        "interface": interface,
        "func_name": meta.get("func_name"),
        "tests": [{"input": t["input"], "output": t["output"]} for t in tests],
    }


def load_livecodebench_items(
    n_items: int,
    *,
    version_tag: str = "release_v1",
    revision: str | None = None,
    exclude_question_ids: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Stream LiveCodeBench items, alternating interfaces when both exist.

    Items whose question id is in `exclude_question_ids` (already scored in an
    earlier evaluation) are skipped before sampling.
    """
    excluded = {str(q) for q in exclude_question_ids}
    import datasets

    rows = datasets.load_dataset(
        "livecodebench/code_generation_lite",
        version_tag=version_tag,
        split="test",
        revision=revision,
        streaming=True,
        trust_remote_code=True,
    )
    buckets: dict[str, list[dict[str, Any]]] = {"stdin": [], "functional": []}
    for row in rows:
        if str(row.get("question_id")) in excluded:
            continue
        item = parse_livecodebench_row(row)
        if item is not None and len(buckets[item["interface"]]) < n_items:
            buckets[item["interface"]].append(item)
        if all(len(v) >= n_items for v in buckets.values()):
            break
    merged: list[dict[str, Any]] = []
    for pair in zip(buckets["stdin"], buckets["functional"], strict=False):
        merged.extend(pair)
    longer = max(buckets.values(), key=len)
    merged.extend(longer[len(merged) // 2 :])
    return merged[:n_items]


def _collect_problems(node: Any, out: list[str]) -> None:
    if isinstance(node, Mapping):
        text = node.get("problem")
        if isinstance(text, str) and text.strip():
            out.append(text)
        for value in node.values():
            _collect_problems(value, out)
    elif isinstance(node, list):
        for value in node:
            _collect_problems(value, out)


def benchmark_item_texts(vllm_eval: Any) -> list[str]:
    """Every item text of the ten replication benchmarks (Sakana's splits)."""
    import datasets
    from fishfarm.tasks.evalplus.data import (
        get_humaneval_raw_problems,
        get_mbpp_raw_problems,
    )

    texts: list[str] = []
    for task, path in vllm_eval.DS_PATHS.items():
        if task not in vllm_eval.DS_KWARGS:
            continue
        kwargs = dict(vllm_eval.DS_KWARGS[task])
        if task in ("winogrande", "piqa"):
            kwargs["trust_remote_code"] = True
        for row in datasets.load_dataset(path, **kwargs):
            parts = [v for v in row.values() if isinstance(v, str)]
            texts.append(" ".join(parts))
    for problem in [*get_humaneval_raw_problems(), *get_mbpp_raw_problems()]:
        texts.append(str(problem["prompt"]))
    return texts


def upstream_exposed_texts(
    runs_root: Path | None, benchmark_texts: Sequence[str] = ()
) -> list[str]:
    """Replication-exposed texts: few-shot blocks, benchmark items, saved samples."""
    from hyper_llm_modulator.utils.eval_prompts import IN_CONTEXT_EXAMPLES

    texts = [t for t in IN_CONTEXT_EXAMPLES.values() if t]
    texts.extend(benchmark_texts)
    if runs_root is not None and runs_root.is_dir():
        for pattern in ("**/*_scores.json", "**/benchmarks/*.json"):
            for path in sorted(runs_root.glob(pattern)):
                _collect_problems(json.loads(path.read_text(encoding="utf-8")), texts)
    return texts


def build_quarantine_buckets(
    *,
    fit_texts: Sequence[str],
    dev_texts: Sequence[str],
    probe_texts: Sequence[str],
    upstream_texts: Sequence[str],
    prior_texts: Sequence[str],
) -> dict[str, dict[str, list[str]]]:
    """One-way digest buckets for `deduplicate_confirmatory_panel`."""
    return {
        "upstream_replication_exposed": build_one_way_text_digests(upstream_texts),
        "prior_exposed": build_one_way_text_digests(prior_texts),
        "probe": build_one_way_text_digests(probe_texts),
        "fit": build_one_way_text_digests(fit_texts),
        "dev": build_one_way_text_digests(dev_texts),
    }
