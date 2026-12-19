"""Re-read scored upstream items independently of the worker receipts."""

from __future__ import annotations

import json
from pathlib import Path

from collect import read
from confirmation import judge
from metrics import Row, check, sha

MATH_TEMPLATE = "4fa6450a120a830f30d3556828745c3f282015f5b169c564877e668bf3d03b63"
FIELDS = {
    "leaderboard_bbh": "acc_norm",
    "minerva_math": "math_verify",
    "mmlu_pro": "exact_match",
    "gsm8k": "exact_match",
    "ifeval": "prompt_level_strict_acc",
}


def upstream(root: Path, folder: Path, task: str, receipt: Row) -> Row:
    ids = read(root / "selection/open_ids.json")
    scores: Row = {}
    items: Row = {}
    if task in FIELDS:
        groups = {"gsm8k": list(range(12))} if task == "gsm8k" else ids["lm_eval"][task]
        mapping = (
            groups if task == "gsm8k" else read(root / "selection/row_map.json")[task]
        )
        args = receipt["command"]
        check(
            json.loads(args[args.index("--samples") + 1]) == groups, "Changed samples"
        )
        for name, expected in groups.items():
            (source,) = folder.rglob("samples_" + name + "_*.jsonl")
            ordered = dict(zip(expected, mapping[name], strict=True))
            for line in source.read_bytes().splitlines():
                r = json.loads(line)
                if task == "gsm8k" and r["filter"] != "strict-match":
                    continue
                item = str(ordered.pop(r["doc_id"]))
                check(item not in items, "Duplicate upstream row")
                items[item] = [r["doc_hash"], r["prompt_hash"], r["target_hash"]]
                scores[item] = r[FIELDS[task]]
            check(not ordered, "Missing samples")
    elif task == "math_500":
        import pyarrow.parquet as pq

        (file,) = folder.rglob("details_*math_500_open*.parquet")
        lookup = ids["lighteval"][task]
        for r in pq.read_table(file, columns=["doc", "metric"]).to_pylist():
            query = r["doc"]["query"]
            check(sha(query[:202].encode()) == MATH_TEMPLATE, "Question template")
            h = sha(query[202:].encode())
            item = str(lookup[h])
            check(item not in items, "Repeated problem")
            items[item] = h
            scores[item] = r["metric"]["pass@k:k=1&n=1"]
    else:
        check(task in ("mbpp", "humaneval"), "Unknown native task")
        spec = read(root / "selection/code_ids.json")[task]
        (file,) = folder.rglob("*eval_results.json")
        outputs = read(file)["eval"]
        check(set(outputs) == set(spec["ids"]), "Code item coverage")
        for item, rows in outputs.items():
            (r,) = rows
            pair = [r[k + "_status"] for k in ("base", "plus")]
            check(receipt["outcomes"][item] == pair, "Code outcome drift")
            scores[item] = judge(pair)
            items[item] = spec["sha256"]
    check(scores == receipt["scores"], "Native scores differ from receipt")
    return items
