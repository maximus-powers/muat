"""Data assembly for the multi-domain generalist.

- Assigns the 32 verified families to 8 packs (one family per pillar each).
- Streams rows at each source's pinned `revision` (preserving explicit
  `'default'` BuilderConfig names), extracts clean instance problem stems for
  SNI tasks (`task_def` fixed from `Definition` without output-dependent rules,
  demonstrations stripped and their input stems quarantined), groups by
  distinct normalized stem, and cuts disjoint `fit` / `dev` / `test` pools.
- Loads probe prompts/stems, LiveCodeBench items with hidden
  `private_test_cases` decoded in-memory, and stem-level quarantine buckets.
"""

from __future__ import annotations

import base64
import io
import json
import pickle
import random
import re
import zlib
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
SNI_DELIMITER = "Now complete the following example"
SNI_INSTRUCTION_SUFFIX = " Please complete the task without any explanation."
LCB_VERSION_FILES: dict[str, tuple[str, ...]] = {
    "release_v1": ("test.jsonl",),
    "release_v2": ("test.jsonl", "test2.jsonl"),
    "release_v3": ("test.jsonl", "test2.jsonl", "test3.jsonl"),
    "release_v4": ("test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl"),
    "release_v5": (
        "test.jsonl",
        "test2.jsonl",
        "test3.jsonl",
        "test4.jsonl",
        "test5.jsonl",
    ),
    "release_v6": (
        "test.jsonl",
        "test2.jsonl",
        "test3.jsonl",
        "test4.jsonl",
        "test5.jsonl",
        "test6.jsonl",
    ),
}
_DEMO_SPLIT_RE = re.compile(
    r"\n\s*(?:Positive|Negative)\s+Example\s+\d+\b", re.IGNORECASE
)
_DEMO_INPUT_RE = re.compile(
    r"Input\s*:\s*(.*?)(?=\n\s*(?:Output|Explanation|"
    r"(?:Positive|Negative)\s+Example)\b|\Z)",
    re.IGNORECASE | re.DOTALL,
)


class _PrimitiveOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:  # pragma: no cover
        raise pickle.UnpicklingError(f"Refusing pickle global {module}.{name}")


def decode_lcb_private(raw: Any) -> list[dict[str, Any]]:
    """Decode LiveCodeBench `private_test_cases` (JSON or base64+zlib+pickle)."""
    if not raw:
        return []
    if isinstance(raw, list):
        return list(raw)
    text = str(raw).strip()
    if not text:
        return []
    if text.startswith("["):
        return list(json.loads(text))
    blob = zlib.decompress(base64.b64decode(text))
    try:
        payload = _PrimitiveOnlyUnpickler(io.BytesIO(blob)).load()
    except pickle.UnpicklingError:
        payload = blob.decode("utf-8")
    return list(json.loads(payload)) if isinstance(payload, str) else list(payload)


def parse_sni_raw_input(raw_input: str) -> dict[str, Any]:
    """Extract Sakana's SNI `problem` stem, gold-free `task_def`, and demo stems."""
    if SNI_DELIMITER not in raw_input:
        raise ValueError("SNI row missing 'Now complete the following example'.")
    header, tail = raw_input.rsplit(SNI_DELIMITER, 1)
    problem = ""
    if "Now complete the following example -" in raw_input:
        try:
            from hyper_llm_modulator.utils.preprocessing import get_preprocessing_fn

            parsed = get_preprocessing_fn("lol_000")(
                {"input": raw_input, "output": [""]}
            )
            problem = str(parsed["problem"]).strip()
        except Exception:
            problem = ""
    if not problem:
        body = re.sub(r"^\s*[-:]?\s*", "", tail)
        body = re.sub(r"^Input\s*:\s*", "", body, flags=re.IGNORECASE)
        body = re.sub(r"\n?\s*Output\s*:\s*$", "", body, flags=re.IGNORECASE)
        problem = body.strip()
    if not problem:
        raise ValueError("SNI row produced an empty instance problem stem.")

    after_def = (
        header.split("Definition: ", 1)[1] if "Definition: " in header else header
    )
    demo_match = _DEMO_SPLIT_RE.search(after_def)
    if demo_match is not None:
        raw_def = after_def[: demo_match.start()].strip()
        demos_block = after_def[demo_match.start() :]
    else:
        raw_def = after_def.strip()
        demos_block = ""
    demo_stems = [
        m.group(1).strip()
        for m in _DEMO_INPUT_RE.finditer(demos_block)
        if m.group(1).strip()
    ]
    task_def = f"{raw_def}{SNI_INSTRUCTION_SUFFIX}" if raw_def else ""
    prompt = f"{task_def}\n\n{problem}" if task_def else problem
    return {
        "prompt": prompt,
        "stem": problem,
        "task_definition": task_def,
        "demo_stems": demo_stems,
    }


def extract_instance_stem(text: str) -> str:
    """Recover the instance stem from either raw SNI, formatted SNI, or plain text."""
    if SNI_DELIMITER in text:
        return str(parse_sni_raw_input(text)["stem"])
    marker = f"{SNI_INSTRUCTION_SUFFIX}\n\n"
    if marker in text:
        return text.split(marker, 1)[1].strip()
    return text.strip()


@dataclass
class FamilyPools:
    """Disjoint prompt/response pools for one source family."""

    family_id: str
    pillar: str
    fit: list[dict[str, Any]] = field(default_factory=list)
    dev: list[dict[str, Any]] = field(default_factory=list)
    test: list[dict[str, Any]] = field(default_factory=list)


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


def row_to_pair(row: Mapping[str, Any], source: Mapping[str, Any]) -> dict[str, Any]:
    """Map a raw row to `{prompt, stem, response, demo_stems}`."""
    raw_prompt = str(row.get(source["prompt_field"]) or "").strip()
    extra = row.get("input")
    if (
        source["prompt_field"] != "input"
        and "input" in (source.get("verified_columns") or ())
        and isinstance(extra, str)
        and extra.strip()
    ):
        raw_prompt = f"{raw_prompt}\n\n{extra.strip()}"
    resp = row.get(source["response_field"])
    if isinstance(resp, list):
        resp = resp[0] if resp else ""
    response = str(resp or "").strip()
    if not raw_prompt:
        return {"prompt": "", "stem": "", "response": response, "demo_stems": []}
    is_sni = (
        str(source.get("source_origin") or "") == "sni_lots_of_loras"
        or SNI_DELIMITER in raw_prompt
    )
    if is_sni:
        sni = parse_sni_raw_input(raw_prompt)
        return {
            "prompt": sni["prompt"],
            "stem": sni["stem"],
            "response": response,
            "demo_stems": sni["demo_stems"],
        }
    return {
        "prompt": raw_prompt,
        "stem": raw_prompt,
        "response": response,
        "demo_stems": [],
    }


def stream_source_rows(
    source: Mapping[str, Any], max_rows: int
) -> list[dict[str, Any]]:
    """Stream up to `max_rows` usable pairs at the source's pinned revision."""
    import datasets

    config = source.get("config")
    cfg_name = None if config in (None, "") else str(config)
    rows = datasets.load_dataset(
        str(source["dataset_id"]),
        cfg_name,
        split=str(source["split"]),
        revision=str(source["revision"]),
        streaming=True,
    )
    out: list[dict[str, Any]] = []
    for row in rows:
        pair = row_to_pair(row, source)
        if pair["prompt"] and pair["stem"] and pair["response"]:
            out.append(pair)
        if len(out) >= max_rows:
            break
    return out


def split_distinct_pools(
    family_id: str,
    pillar: str,
    pairs: Iterable[Mapping[str, Any]],
    *,
    n_fit: int,
    n_dev: int,
    n_test: int,
) -> FamilyPools:
    """Keep one pair per distinct normalized instance stem, then cut fit/dev/test."""
    seen: set[str] = set()
    distinct: list[dict[str, Any]] = []
    for pair in pairs:
        stem = str(pair.get("stem") or extract_instance_stem(str(pair["prompt"])))
        key = sha256_text(normalize_text(stem))
        if key in seen:
            continue
        seen.add(key)
        item = dict(pair)
        item["stem"] = stem
        distinct.append(item)
    need = n_fit + n_dev + n_test
    if len(distinct) < need:
        raise ValueError(f"{family_id}: {len(distinct)} distinct stems < {need}.")
    pools = FamilyPools(
        family_id,
        pillar,
        fit=distinct[:n_fit],
        dev=distinct[n_fit : n_fit + n_dev],
        test=distinct[n_fit + n_dev : need],
    )
    assert_normalized_prompt_disjointness(
        {
            "fit": [str(x["stem"]) for x in pools.fit],
            "dev": [str(x["stem"]) for x in pools.dev],
            "test": [str(x["stem"]) for x in pools.test],
        }
    )
    return pools


def bank_training_mixture(
    pack: Mapping[str, FamilyPools],
    weights: Sequence[float],
    *,
    n_examples: int,
    seed: int,
) -> list[dict[str, Any]]:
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


def load_probe_records(
    probe_sources: Mapping[str, Mapping[str, Any]], n_per_pillar: int
) -> dict[str, list[dict[str, Any]]]:
    """Full `{prompt, stem, demo_stems}` probe records per pillar."""
    return {
        pillar: stream_source_rows(src, n_per_pillar)
        for pillar, src in probe_sources.items()
    }


def load_probe_prompts(
    probe_sources: Mapping[str, Mapping[str, Any]], n_per_pillar: int
) -> dict[str, list[str]]:
    """Prompts from the four disjoint probe sources (calibration only)."""
    records = load_probe_records(probe_sources, n_per_pillar)
    return {p: [str(r["prompt"]) for r in rows] for p, rows in records.items()}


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
    """Normalize a `code_generation_lite` row, decoding hidden private tests."""
    pub_raw = row.get("public_test_cases")
    pub_tests = json.loads(pub_raw) if isinstance(pub_raw, str) else list(pub_raw or [])
    priv_tests = decode_lcb_private(row.get("private_test_cases"))
    tests = [*pub_tests, *priv_tests]
    if not tests:
        return None
    meta = row.get("metadata")
    meta = json.loads(meta) if isinstance(meta, str) and meta else dict(meta or {})
    kinds = {str(t.get("testtype", "stdin")) for t in tests}
    interface = "functional" if kinds == {"functional"} else "stdin"
    if interface == "functional" and not meta.get("func_name"):
        return None
    question = str(row.get("question_content") or "")
    return {
        "item_id": f"lcb:{row.get('question_id')}",
        "question": question,
        "stem": question,
        "starter_code": str(row.get("starter_code") or ""),
        "interface": interface,
        "func_name": meta.get("func_name"),
        "tests": [{"input": t["input"], "output": t["output"]} for t in tests],
        "n_public_tests": len(pub_tests),
        "n_private_tests": len(priv_tests),
        "has_private_tests": bool(priv_tests),
    }


def _iter_lcb_jsonl_rows(
    version_tag: str, revision: str | None
) -> Iterable[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    shards = LCB_VERSION_FILES.get(version_tag, ("test.jsonl",))
    for shard in shards:
        local = hf_hub_download(
            "livecodebench/code_generation_lite",
            shard,
            revision=revision,
            repo_type="dataset",
        )
        with Path(local).open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def load_livecodebench_items(
    n_items: int,
    *,
    version_tag: str = "release_v1",
    revision: str | None = None,
    exclude_question_ids: Iterable[str] = (),
    require_private_tests: bool = True,
) -> list[dict[str, Any]]:
    """Stream LiveCodeBench items with hidden `private_test_cases` execution."""
    excluded = {str(q) for q in exclude_question_ids}
    buckets: dict[str, list[dict[str, Any]]] = {"stdin": [], "functional": []}
    for row in _iter_lcb_jsonl_rows(version_tag, revision):
        if str(row.get("question_id")) in excluded:
            continue
        item = parse_livecodebench_row(row)
        if item is None:
            continue
        if require_private_tests and not item["has_private_tests"]:
            continue
        if len(buckets[item["interface"]]) < n_items:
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
    demo_stems: Sequence[str] = (),
) -> dict[str, dict[str, list[str]]]:
    """One-way stem digest buckets for `deduplicate_confirmatory_panel`."""
    buckets = {
        "upstream_replication_exposed": build_one_way_text_digests(upstream_texts),
        "prior_exposed": build_one_way_text_digests(
            [extract_instance_stem(t) for t in prior_texts]
        ),
        "probe": build_one_way_text_digests(
            [extract_instance_stem(t) for t in probe_texts]
        ),
        "fit": build_one_way_text_digests(
            [extract_instance_stem(t) for t in fit_texts]
        ),
        "dev": build_one_way_text_digests(
            [extract_instance_stem(t) for t in dev_texts]
        ),
    }
    if demo_stems:
        buckets["sni_demonstration_stems"] = build_one_way_text_digests(demo_stems)
    return buckets
