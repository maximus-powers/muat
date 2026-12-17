"""Independent standard-library checks on exported paired measurements."""

import math
import random
from functools import lru_cache
from typing import Any

Record = dict[str, Any]
CONTROLS = ("matched_flop_multi_sweep_s1", "matched_flop_best_of_b_s1")
PAIRS = {"S0": "S0 closed", "S1": "S1 closed", "S2": "tree"}
COMMON = {
    "S0 open",
    "S0 closed",
    "S1 open",
    "S1 closed",
    "S1 teacher forcing",
    "S1 hidden only",
    "S2 open",
    "tree",
    *CONTROLS,
}
EDIT = {"Unedited Base", "Shared-Prior + Polish", "Shuffled-Delta + Polish"}
COMPILE = {"P-Diff + recurrent conditioning", "1-Step Direct Jump"}


def require(ok: bool) -> None:
    if not ok:
        raise ValueError("Invalid paired evidence")


@lru_cache(maxsize=256)
def lower_bound(delta: tuple[int, ...]) -> int:
    rng = random.Random(34881)
    return sorted(sum(rng.choices(delta, k=len(delta))) for _ in range(10000))[99]


def assignment(row: Record) -> None:
    """Independent subset DP for the first and second assignment costs."""
    c = [[round(x * 10**9) for x in line] for line in row["kl"]]
    require(len(c) == 8 and all(len(line) == 8 and min(line) >= 0 for line in c))

    @lru_cache(None)
    def best(mask: int) -> list[int]:
        if not mask:
            return [0]
        i = 8 - mask.bit_count()
        return sorted(
            c[i][j] + tail
            for j in range(8)
            if mask & (1 << j)
            for tail in best(mask ^ (1 << j))
        )[:2]

    first, second = best(255)
    a = row["assignment"]
    permutation = a["assignment"]
    require(sorted(permutation) == list(range(8)))
    require(sum(c[i][j] for i, j in enumerate(permutation)) == first == a["cost"])
    require(second - first == a["min_global_gap"])
    require(
        a["block_gaps"]
        == [
            abs(c[i][i] + c[i + 1][i + 1] - c[i][i + 1] - c[i + 1][i])
            for i in range(0, 8, 2)
        ]
    )
    require(
        a["strict_row_preferences"]
        == sum(
            all(r[i] < v for j, v in enumerate(r) if i != j) for i, r in enumerate(c)
        )
    )


def summarize(data: Record, held: bool) -> Record:
    seen = ("Attention+SwiGLU", "SSM")
    novel = "G_heldout_unseen" if held else "G_val_unseen"
    require(
        set(data)
        == {f"{mode}/{g}" for mode in ("edit", "compile") for g in seen}
        | {"compile/" + novel}
    )
    results: Record = {}
    for key, item in data.items():
        rows = item["arms"]
        edit = key.startswith("edit/")
        require(set(rows) == COMMON | (EDIT if edit else COMPILE))
        scores: Record = {}
        for arm, row in rows.items():
            assignment(row)
            for label in ("counts", "next_byte_correct"):
                require(
                    len(row[label]) == 8
                    and all(type(n) is int and 0 <= n <= 32 for n in row[label])
                )
            eligible = True
            for ratios, cap in [(row["cal_ratio"], 1.007), (row["retention"], 1.010)]:
                if cap == 1.010 and not held:
                    require(ratios is None)
                    continue
                require(
                    len(ratios) == 8 and all(math.isfinite(r) and r > 0 for r in ratios)
                )
                eligible = eligible and max(ratios) <= cap
            require(eligible is row["eligible"])
            a = row["assignment"]
            scores[arm] = {
                "agreement": sum(row["counts"]),
                "correct": sum(row["next_byte_correct"]),
                "mean_kl": sum(row["kl"][i][i] for i in range(8)) / 8,
                "eligible": eligible,
                "strict_identity": a["min_global_gap"] > 0
                and min(a["block_gaps"]) > 0
                and a["assignment"] == list(range(8)),
            }
        trace = item["trace"]
        for arm in COMMON:
            t = trace[arm]
            require(0 < t["peak_bytes"] < 2_000_000_000)
            live = not (arm.endswith("open") or arm == "S1 teacher forcing")
            require(t["probe_calls"] == (t["field_calls"] if live else 0))
            if arm in (*CONTROLS, "tree", "S2 open"):
                require(t["field_calls"] == (24 if edit else 96) and t["scored"] == 24)
                require(max(rows[arm]["cal_ratio"]) <= 1.007)
        require(all(trace[k]["flops"] == trace["tree"]["flops"] > 0 for k in CONTROLS))
        wins = all(
            scores["tree"]["agreement"] > scores[k]["agreement"] for k in CONTROLS
        )
        require(wins is item["tree_wins_counts"])
        passed = []
        for schedule, closed in PAIRS.items():
            right = rows[schedule + " open"]["counts"]
            bound = lower_bound(
                tuple(a - b for a, b in zip(rows[closed]["counts"], right, strict=True))
            )
            require(bound == item["bounds"][schedule])
            if (
                bound > 0
                and scores[closed]["eligible"]
                and scores[closed]["strict_identity"]
                and (schedule != "S2" or wins)
            ):
                passed.append(schedule)
        results[key] = {
            "arms": scores,
            "bounds": item["bounds"],
            "tree_wins_counts": wins,
            "passed": passed,
        }
    return results
