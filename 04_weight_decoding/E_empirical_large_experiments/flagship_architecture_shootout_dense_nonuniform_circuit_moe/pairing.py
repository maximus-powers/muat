"""Recover public row order from native sample logs before paired comparisons."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from banks import read
from language import METRIC
from score_frozen import require, sha
from weights import ROOT, digest


def math_questions(task: str) -> dict[int, str]:
    split = read("split.json")
    corpus = json.loads((ROOT / "texts.json").read_bytes())["benchmark"]
    offset = 0
    for key in read("sources.json"):
        if task == key:
            break
        offset += split["audit"][key]["total"]
    questions = {i: corpus[i + offset] for i in split["panels"][task]["open"]}
    require(
        {sha(q.encode()): i for i, q in questions.items()}
        == read("open_ids.json")["lighteval"][task],
        "LightEval question drift",
    )
    return questions


def pair(receipt: Path, record: dict[str, Any]) -> dict[str, list[int]]:
    import pyarrow.parquet as pq

    work = receipt.parent
    require(digest(work / "upstream.log") == record["log"], "Native log changed")
    results = {}
    hashes = {}
    for task, raw in record["scores"].items():
        pairs: list[tuple[int, float]] = []
        if record["group"] == "math":
            questions = math_questions(task)
            (path,) = (work / "output").rglob(f"details_*{task}_open*.parquet")
            hashes[path.name] = digest(path)
            for row in pq.read_table(path).to_pylist():
                (i,) = [i for i, q in questions.items() if q in row["doc"]["query"]]
                metric = row.get("metric", row.get("metrics"))
                (value,) = [v for k, v in metric.items() if k.startswith("pass@k:k=1")]
                pairs.append((i, float(value)))
        else:
            for name, targets in read("open_ids.json")["lm_eval"][task].items():
                (path,) = (work / "output").rglob(f"samples_{name}_*.jsonl")
                hashes[path.name] = digest(path)
                rows = sorted(
                    (json.loads(s) for s in path.read_bytes().splitlines()),
                    key=lambda r: r["doc_id"],
                )
                require(
                    [r["doc_id"] for r in rows] == targets, "Invalid native sample IDs"
                )
                order = read("row_map.json")[task][name]
                pairs.extend(
                    (i, float(r[METRIC[task]]))
                    for i, r in zip(order, rows, strict=True)
                )
        require(
            [v for _, v in pairs] == raw and all(v in (0, 1) for v in raw),
            "Metric disagrees with upstream",
        )
        require(
            sorted(i for i, _ in pairs) == read("split.json")["panels"][task]["open"],
            "Missing or repeated public row",
        )
        results[task] = [int(value) for i, value in sorted(pairs)]
    require(hashes == record["artifacts"], "Changed artifacts")
    return results
