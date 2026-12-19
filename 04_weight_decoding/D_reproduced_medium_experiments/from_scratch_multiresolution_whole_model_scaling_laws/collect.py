"""Summarize native records on the development volume, without moving weights."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from typing import Any

from confirmation import custody
from layout import inspect
from metrics import ARMS, PINS, SUITES, canonical, check, replay_controls

ROOT = Path("/out")


def read(p: Path) -> Any:
    return json.loads(p.read_bytes())


@cache
def digest(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    check(
        not (ROOT / "evidence").exists() and not (ROOT / "SHA256SUMS").exists(),
        "Existing calibration evidence",
    )
    panel = ROOT / "selection"
    ids = read(panel / "split.json")["panels"]
    code = read(panel / "code_ids.json")
    opened = {
        k: ids[k]["open"] for k in SUITES if k not in ("gsm8k", "humaneval", "mbpp")
    }
    opened.update({k: code[k]["ids"] for k in ("humaneval", "mbpp")})
    opened["gsm8k"] = list(range(12))
    split = dict(
        open=opened,
        passages=[x[0] for x in read(ROOT / "prose.json")],
        stage2=custody(),
        production_items=[],
        selection_files={
            p.name: digest(p) for p in sorted(panel.iterdir()) if p.is_file()
        },
        prose_sha256=digest(ROOT / "prose.json"),
        wiki_sha256=digest(ROOT / "wiki.parquet"),
    )
    files = [
        f
        for f in ROOT.rglob("*")
        if f.is_file()
        and f.name != "SHA256SUMS"
        and not f.name.endswith(".lock")
        and "evidence" not in f.relative_to(ROOT).parts
    ]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(digest, sorted(files)))
    prints = {}
    measurements: dict[str, dict[str, Any]] = {}
    logs = {}
    for name in ARMS:
        model = ROOT / "models" / name
        path = model / "print.json"
        if not path.is_file():
            continue
        receipt = read(path)
        for file, h in receipt["sha256"].items():
            check(digest(model / file) == h, "Unpaired file")
        prints[name] = dict(receipt, stored=inspect(model))
        for key in ("print", "retention", "induction", *SUITES):
            folder = ROOT / "logs" / name / key
            result = folder / "receipt.json"
            if key != "print" and not result.is_file():
                continue
            valid = []
            for log in folder.glob("*.log"):
                text = log.read_text(errors="replace")
                if re.search(r"^exit=0 finish=", text, re.M):
                    valid.append((log, text))
            check(len(valid) == 1, f"Expected one successful log {name}/{key}")
            log, text = valid[0]
            logs[str(log.relative_to(ROOT))] = dict(
                sha256=digest(log),
                start=float(text.splitlines()[0].split()[-1]),
                finish=float(text.strip().split("finish=")[-1]),
                device=text.splitlines()[2],
            )
            if key == "print":
                check(
                    receipt["sha256"]["model.safetensors"] in text,
                    "Export log mismatch",
                )
                continue
            measured = read(result)
            for artifact, expected in measured.get("artifacts", {}).items():
                check(
                    digest(folder / "native" / artifact) == expected,
                    "Native artifact drift",
                )
            measurements.setdefault(name, {})[key] = measured
    dev = dict(
        status="incomplete",
        certificates=[],
        atlas=read(ROOT / "atlas.json"),
        lexical=read(ROOT / "lexical.json"),
        installations={p: read(ROOT / (p + ".installation.json")) for p in PINS},
        prints=prints,
        measurements=measurements,
        logs=logs,
    )
    summary = replay_controls(dev, split)
    for name, record in summary["models"].items():
        print(name, {k: v for k, v in record.items() if k != "checkpoint"})
    freeze = ROOT / "evidence"
    freeze.mkdir(exist_ok=True)
    (freeze / "development.json.gz").write_bytes(gzip.compress(canonical(dev), mtime=0))
    for name, data in [("splits_manifest", split), ("scoreboard", summary)]:
        (freeze / (name + ".json")).write_text(
            json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    files.extend(f for f in freeze.iterdir() if f.is_file())
    with (ROOT / "SHA256SUMS").open("w") as sink:
        for f in sorted(files):
            sink.write(f"{digest(f)}  {f.relative_to(ROOT)}\n")
    print("Volume manifest", digest(ROOT / "SHA256SUMS"))


if __name__ == "__main__":
    main()
