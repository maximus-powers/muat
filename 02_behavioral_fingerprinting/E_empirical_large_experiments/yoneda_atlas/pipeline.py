"""Sequential shards with model-level commits and revision-bound gate receipts."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from reporting import write_json
from roster import roster, verify

ROOT = Path("/vol_yoneda/atlas_v1")
SHARDS = ("vision_embed_audio", "llm_a", "llm_b")


def _preflight():
    roots = ["/study", "/package/src", "/package/tests", "/space"]
    subprocess.run([
        "ruff", "check", "--target-version", "py310",
        "--select", "E9,F,I,B,UP,SIM,E501",
        "--config", 'lint.isort.known-first-party = ["behavioral_fingerprinting", '
        '"app", "security", "roster", "analysis", "reporting", "modal_app", '
        '"extractors", "pipeline", "media"]', *roots,
    ], check=True)
    files = [str(p) for root in roots for p in Path(root).rglob("*.py")]
    subprocess.run([sys.executable, "-m", "py_compile", *files], check=True)
    subprocess.run([
        sys.executable, "-m", "pytest", "-q", "-W", "error::RuntimeWarning",
        "/package/tests", "/study/tests", "/space/tests",
    ], check=True)


def _verify(commit):
    from media import prepare

    manifest = {}
    errors = {}
    for c in roster():
        if c.repo not in manifest and c.repo not in errors:
            try:
                manifest[c.repo] = verify(c)
            except Exception as exc:
                errors[c.repo] = type(exc).__name__
    write_json(ROOT / "roster.json", manifest)
    write_json(ROOT / "unavailable.json", errors)
    commit()
    if any(c.micro and c.repo not in manifest for c in roster()):
        raise ValueError("Unavailable micro sample. Inspect unavailable.json")
    if sum(c.repo in manifest for c in roster()) < 120:
        raise ValueError("Fewer than 120 eligible conditions")
    if not (ROOT / "rosetta_meta.json").exists():
        prepare(ROOT)
    commit()


def _stamp() -> str:
    digest = hashlib.sha256()
    for name in ("roster.json", "rosetta_meta.json"):
        digest.update((ROOT / name).read_bytes())
    for folder in ("/package/src", "/study"):
        for path in sorted(Path(folder).rglob("*.py")):
            digest.update(path.read_bytes())
    return digest.hexdigest()


def execute(mode: str, shard: str, commit, deadline: float):
    from analysis import analyze, micro_gate, read_checkpoints
    from extractors import extract, ready

    ROOT.mkdir(exist_ok=True)
    if mode == "preflight":
        return _preflight()
    if mode == "verify-roster":
        return _verify(commit)
    manifest = json.loads((ROOT / "roster.json").read_text())
    stamp = _stamp()
    receipt = ROOT / "micro_gate.json"
    if mode != "micro-gate" and (
        not receipt.exists() or json.loads(receipt.read_text())["stamp"] != stamp
    ):
        raise PermissionError("A matching successful micro gate is required")

    def complete(c):
        return c.repo in manifest and ready(
            ROOT, c, manifest[c.repo]["revision_sha"], stamp
        )

    if mode == "analyze-atlas":
        done = [c for c in roster() if complete(c)]
        analyze(ROOT, done)
        commit()
        return len(done)
    micro = mode == "micro-gate"
    if micro:
        receipt.unlink(missing_ok=True)
        commit()
    selected = [c for c in roster() if (c.micro if micro else c.shard == shard)]
    log = ROOT / "skipped_models.json"
    failures = json.loads(log.read_text()) if log.exists() else {}
    for c in selected:
        if complete(c):
            failures.pop(c.slug, None)
            continue
        if time.monotonic() > deadline - 45:
            raise TimeoutError("Resume with the same mode and shard")
        try:
            if c.repo not in manifest:
                raise ValueError("Unavailable revision")
            extract(ROOT, c, manifest[c.repo]["revision_sha"], stamp)
            failures.pop(c.slug, None)
        except Exception as exc:
            failures[c.slug] = type(exc).__name__
        write_json(log, failures)
        commit()
    done = [c for c in roster() if complete(c)]
    if micro:
        if not all(complete(c) for c in selected):
            raise ValueError("Incomplete micro sample. Inspect skipped_models.json")
        metrics = micro_gate(*read_checkpoints(ROOT, selected))
        write_json(receipt, {"stamp": stamp, "metrics": metrics})
    else:
        write_json(ROOT / f"{shard}.json", {"stamp": stamp})
        if all(
            (ROOT / f"{name}.json").exists()
            and json.loads((ROOT / f"{name}.json").read_text())["stamp"] == stamp
            for name in SHARDS
        ) and len(done) < 120:
            commit()
            raise ValueError("Fewer than 120 completed conditions")
    commit()
    return {"completed": len(done), "skipped": len(failures)}
