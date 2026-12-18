"""Resolve flat item indices to the upstream task filters without labels."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from banks import pools, read, sha


def generate(target: Path = Path("."), *, part: str = "open") -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    spec = read("sources.json")["mmlu_pro"]
    path = hf_hub_download(
        spec["dataset"],
        spec["files"][0],
        revision=spec["revision"],
        repo_type="dataset",
    )
    categories = pq.read_table(path, columns=["category"])["category"].to_pylist()
    split = read("split.json")["panels"]
    order: dict[str, dict[str, list[int]]] = {}
    filters: dict[str, dict[str, list[int]]] = {}
    light: dict[str, dict[str, int]] = {}
    for task, rows in pools().items():
        ids = split[task][part]
        if task in ("math_500", "aime24", "aime25"):
            light[task] = {sha(rows[i][1]): i for i in ids}
        if task not in (
            "mmlu_pro",
            "minerva_math",
            "leaderboard_musr",
            "leaderboard_bbh",
            "ifeval",
        ):
            continue
        counts: Counter[str] = Counter()
        order[task] = defaultdict(list)
        sub: dict[str, list[int]] = defaultdict(list)
        for i, (g, _) in enumerate(rows):
            if task == "mmlu_pro":
                g = categories[i].replace(" ", "_")
            key = (
                g.replace("counting_and_probability", "counting_and_prob")
                .replace("number_theory", "num_theory")
                .replace("precalculus", "precalc")
                .replace("murder_mystery", "murder_mysteries")
            )
            name = task if key == task else task + "_" + key
            if i in ids:
                sub[name].append(counts[name])
                order[task][name].append(i)
            counts[name] += 1
        filters[task] = sub
    (target / "row_map.json").write_text(
        json.dumps(order, indent=2, sort_keys=True) + "\n"
    )
    (target / "open_ids.json").write_text(
        json.dumps({"lm_eval": filters, "lighteval": light}, indent=2, sort_keys=True)
        + "\n"
    )


if __name__ == "__main__":
    generate()
