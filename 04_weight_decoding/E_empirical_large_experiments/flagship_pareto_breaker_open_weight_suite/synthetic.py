"""Deterministic, visibly simulated post-export fixture for disconnected CI."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from metrics import Row, PRIOR, ROSTER, load, sha
from panels import PANELS, CODE
from score_frozen import RUNNER


def fixture(root: Path, dev: Row, pin: Row) -> Row:
    prior = load(root / "prior_ids.json")
    counts = load(root / "splits_manifest.json")["draw"]["counts"]

    def entry(i: int) -> Row:
        return {"index": i, "question_sha256": sha(str(i).encode())}

    index = {}
    for t, v in counts.items():
        count = v["counts"]["heldout"]
        used = set().union(*(bank[t] for bank in dev["ids"].values()))
        old = [i for i in prior.get(t, []) if i not in used][: PRIOR.get(t, 0)]
        index[t] = [
            entry(i)
            for i in sorted(old + list(range(100000, 100000 + count - len(old))))
        ]
    extra = [entry(i) for i in range(200000, 200064)]
    ids = {t: [v["index"] for v in seq] for t, seq in index.items()}
    code = {
        t: dict(ids=[f"{t}/{i}" for i in ids[t]], sha256=sha(t.encode())) for t in CODE
    }
    panels = {g: sha(g.encode()) for g in PANELS}
    arms: Row = {}
    for arm in ROSTER:
        arms[arm] = {}
        for g, tasks in PANELS.items():
            r = copy.deepcopy(dev["baselines"][g])
            r.update(arm=arm, split="heldout", tp=2 if arm.startswith("32B") else 1)
            r["execution"].update(
                call=f"simulated/{arm}/{g}",
                runner_sha256=RUNNER,
                panel_sha256=panels[g],
                inventory_sha256=dev["inventory"][arm]["inventory_sha256"],
            )
            panel = {"panels": {t: {"open": ids[t]} for t in tasks}}
            r["inputs_sha256"] = sha(
                (json.dumps(panel, sort_keys=True) + "\n").encode()
            )
            r["scores"] = {
                t: {str(i): int(j % 5 != 0) for j, i in enumerate(ids[t])}
                for t in tasks
            }
            r["execution"].update(dev["topology"][arm])
            for t in tasks:
                if t in code:
                    r["native_ids"] = code[t]
            if "statuses" in r:
                r["statuses"] = {
                    n: ["pass" if j % 5 else "fail"] * (1 if g == "bigcodebench" else 2)
                    for j, n in enumerate(code[g]["ids"])
                }
            if g == "retention":
                witnesses = [
                    dict(
                        id=x["index"],
                        token_ids=[4, 4, 4, 4, 151645],
                        finish_reason="stop",
                        stopped_on_eos=True,
                        total_4grams=1,
                        unique_4grams=1,
                        prose_logprobs=[0.0],
                        prose_token_count=1,
                        completion_sha256=sha(b"synthetic"),
                    )
                    for x in index["retention"] + extra
                ]
                r["retention"] = dict(
                    witnesses=witnesses,
                    eos=1.0,
                    repetition=0.0,
                    perplexity=1.0,
                    prose_token_count=128,
                )
            arms[arm][g] = r
    return dict(
        kind="synthetic",
        binding=pin,
        index=index,
        supplement=extra,
        code=code,
        panels=panels,
        arms=arms,
    )
