"""Post-claim only. Resolve the sealed question commitments on trusted CPU."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from metrics import Row, TASKS, load, sha, need
from panels import CODE, PANELS, pack, read, write
from score_frozen import partition


def projection(pre: Path, base: Path) -> Path:
    """Apply the exact development Arrow projection to the new committed input."""
    script = (pre / "tools/project.py").read_text()
    body = script[
        script.index("sources=read(root/") : script.index(
            "save(root/'offline/sha256.json'"
        )
    ]
    # The new cache is checked against every source file and question projection.
    body = body.replace(
        "for part in ('smoke','selection','calibration'):", "for part in ('heldout',):"
    )
    body = re.sub(
        r"^assert digest\(raw\)=='.*'$",
        "assert digest(raw)==cache_hash",
        body,
        flags=re.M,
    )
    need("('heldout',)" in body and "==cache_hash" in body, "cache adapter")
    header = script[: script.index("root=Path(os.environ")]
    context: Row = dict(
        root=base,
        read=read,
        save=write,
        sha=sha,
        cache_hash=sha((base / "staging/language.zip").read_bytes()),
    )
    exec(compile(header + body, "pinned_projection", "exec"), context)
    return base / "offline/heldout"


def windows(text: str) -> set[str]:
    words = re.findall("[a-z0-9_]+", text.lower())
    return {" ".join(words[i : i + 8]) for i in range(len(words) - 7)}


def extend(
    rows: list[list[Any]], bank: list[str], source: Path, blocked: set[int]
) -> tuple[list[list[Any]], list[Row]]:
    """Draw once without replacement. Only the additional passages use this rule."""
    import pyarrow.parquet as pq

    seen: set[str] = set()
    for s in bank:
        seen.update(windows(s))
    text = pq.read_table(source, columns=["text"])["text"].to_pylist()
    ordered = sorted(
        range(len(text)), key=lambda i: sha(f"47-retention-v1/{i}".encode())
    )
    extra = []
    result = rows.copy()
    for i in ordered:
        s = text[i]
        parts = s.strip().split()
        if (
            i in blocked
            or not 85 <= len(parts) <= 160
            or "=" in s
            or "<unk>" in s
            or s.count("@") > 2
        ):
            continue
        grams = windows(s)
        if not grams or not seen.isdisjoint(grams):
            continue
        seen.update(grams)
        query = "Continue this passage in the same style.\n\n" + " ".join(parts[:30])
        result.append(["prose", i, query, " ".join(parts[30:])])
        extra.append(dict(index=i, question_sha256=sha(" ".join(parts).encode())))
        if len(extra) == 64:
            break
    need(len(result) == 128 and len(extra) == 64, "prose shortfall")
    return result, extra


def inputs(study: Path, pre: Path, base: Path, dev: Row) -> Row:
    from huggingface_hub import hf_hub_download

    need(__debug__, "optimized worker")
    bank = pre / "banks"
    spec = load(study / "splits_manifest.json")
    for f in (
        "heldout/index.json",
        "heldout/prose.json",
        "fit/prose.json",
        "selection/prose.json",
        "calibration/prose.json",
    ):
        need(sha((bank / f).read_bytes()) == spec["sha256"][f], "split digest")
    index = load(bank / "heldout/index.json")
    ids, _ = partition(study, dev, index, False)
    ref = pre / "reference"
    # Use the pinned read-only adapters. Isolate the historical module names.
    sys.path.insert(0, str(ref))
    banks = importlib.import_module("banks")
    code_inputs = importlib.import_module("code_inputs")
    upstream: Any = importlib.import_module("upstream_ids")
    native = importlib.import_module("native_data")
    src = base / "banks/heldout"
    src.mkdir(parents=True)
    (base / "staging").mkdir()
    files = load(study / "source_sha256.json")
    sources = load(study / "sources.json")
    write(base / "sources.json", sources)
    prose_path = None
    for t, r in sources.items():
        for name in r["files"]:
            path = Path(
                hf_hub_download(
                    r["dataset"], name, revision=r["revision"], repo_type="dataset"
                )
            )
            expected = r["sha256"] if t == "retention" else files[t][name]
            with path.open("rb") as stream:
                need(
                    hashlib.file_digest(stream, "sha256").hexdigest() == expected,
                    "source drift",
                )
            if t == "retention":
                prose_path = path
    if prose_path is None:
        raise ValueError("prose source")
    pools = banks.pools()
    audit = load(ref / "split.json")
    need(
        load(study / "prior_ids.json")
        == {t: sorted(v["heldout"]) for t, v in audit["panels"].items()},
        "prior confirmation",
    )
    for t, items in pools.items():
        need(
            sha(json.dumps(items).encode()) == audit["audit"][t]["prompt_sha256"],
            "source order",
        )
        for e in index[t]:
            need(
                sha(items[e["index"]][1].encode()) == e["question_sha256"],
                "question identity",
            )
    rows = read(bank / "heldout/prose.json")
    need([v[1] for v in rows] == ids["retention"], "prose order")
    forbidden = [q for items in pools.values() for _, q in items]
    blocked = set()
    for part in ("fit", "selection", "calibration", "heldout"):
        for _, i, prompt, continuation in read(bank / part / "prose.json"):
            forbidden.append(prompt + " " + continuation)
            blocked.add(i)
    full, extra = extend(rows, forbidden, prose_path, blocked)
    write(src / "prose.json", full)
    panel = {"panels": {t: {"open": ids[t]} for t in TASKS}}
    write(src / "split.json", panel)
    upstream.read = lambda n: panel if n == "split.json" else banks.read(n)
    upstream.pools = lambda: pools
    upstream.generate(src)
    code = {}
    for t in CODE:
        values = code_inputs.extract(t, selection=ids[t])
        data = "".join(json.dumps(v, sort_keys=True) + "\n" for v in values).encode()
        (src / (t + "-open.jsonl")).write_bytes(data)
        code[t] = dict(
            ids=[v.get("task_id", v.get("question_id")) for v in values],
            sha256=sha(data),
        )
    write(src / "code_ids.json", code)
    for f in ("sources.json", "light_filter.py"):
        shutil.copyfile(ref / f, src / f)
    native.build(base / "staging/language.zip")
    projected = projection(pre, base)
    sys.path.pop(0)
    for g in PANELS:
        pack(projected, base, g)
    return dict(
        index=index,
        code=code,
        supplement=extra,
        panels={g: sha((base / (g + ".zip")).read_bytes()) for g in PANELS},
    )
