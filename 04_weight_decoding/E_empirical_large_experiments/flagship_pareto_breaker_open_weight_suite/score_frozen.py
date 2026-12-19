"""Offline standard-library replay of both states. No production dependencies."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import development
from metrics import (
    Row,
    Scores,
    S_CLEAN,
    PRIMARY,
    ABLATIONS,
    ROSTER,
    PRIOR,
    DEV,
    canonical,
    check_metrics,
    compare,
    load,
    need,
    parse,
    retention,
    sha,
    validate_panel,
)
from panels import CODE, PANELS
from stage2_recovery import records

require = need  # Historical native_data imports this validation function.
ROOT = Path(__file__).resolve().parent
SCOPE = records.ORIGINAL
MANIFEST = "dev_freeze_manifest.json"
BINDING = "scorer_binding.json"
EXPORT = "heldout.json.gz"
SUM = "heldout.sha256"
LIMIT = 95_000_000
CACHES = {".pytest_cache", ".ruff_cache", ".mypy_cache", "__pycache__"}
EXTRA = {EXPORT, SUM}
RUNNER = "014e2a6ca74557c8b956cb2b49390c4ffd12a9b32283701c3a8560ccb6748090"


def hashes(root: Path) -> dict[str, str]:
    result = {}
    for p in sorted(root.rglob("*")):
        path = p.relative_to(root)
        if CACHES.intersection(path.parts):
            continue
        need(not p.is_symlink(), "linked file")
        if p.is_file() and str(path) not in EXTRA | {"SHA256SUMS"}:
            need(p.stat().st_size < LIMIT, "oversize")
            result[str(path)] = sha(p.read_bytes())
    return result


def lines(items: dict[str, str]) -> bytes:
    return "".join(f"{h}  {name}\n" for name, h in sorted(items.items())).encode()


def freeze(files: dict[str, str], dev: Row) -> Row:
    return dict(
        study=47,
        scope=SCOPE,
        source=development.PIN,
        packages=development.LOCKED,
        files=files,
        development=list(DEV),
        confirmation=list(ROSTER),
        primary=list(PRIMARY),
        ablations=list(ABLATIONS),
        clean=list(S_CLEAN),
        stock_floors=dev["floors"],
        prior=PRIOR,
        questions=[575, 439],
        retention=[64, 64],
        runner=RUNNER,
        heldout_scores=0,
        production="muat-study47-stage2-prod-vol",
        audit="muat-study47-independent-audit",
    )


def binding(files: dict[str, str]) -> Row:
    return dict(
        scope=SCOPE,
        freeze=files[MANIFEST],
        scorer={k: v for k, v in files.items() if k.endswith(".py")},
        packages=files["packages.json"],
        scoreboard=files["scoreboard.json"],
    )


def inspect(root: Path) -> tuple[Row, Row]:
    files = hashes(root)
    need((root / "SHA256SUMS").read_bytes() == lines(files), "SHA256SUMS")
    dev = development.verify(root)
    # Replay the historical manifests against the original file list. Only
    # the documented amendment and the separate recovery package may differ.
    body = load(root / MANIFEST)["files"]
    legacy = {**body, MANIFEST: files[MANIFEST], BINDING: files[BINDING]}
    need(sha(lines(legacy)) == records.OLD_CHECKSUMS, "original checksums")
    amended = {
        "metrics.py",
        "score_frozen.py",
        "PROTOCOL.md",
        "README.md",
        "tests/test_replay.py",
    }
    need(
        {k for k in files if not k.startswith("stage2_recovery/")} == set(legacy)
        and all(files[k] == v for k, v in legacy.items() if k not in amended)
        and (root / MANIFEST).read_bytes() == canonical(freeze(body, dev)),
        "development freeze",
    )
    need((root / BINDING).read_bytes() == canonical(binding(legacy)), "scorer binding")
    original = dict(
        scope=SCOPE,
        manifest=files[MANIFEST],
        scorer_binding=files[BINDING],
        checksums=records.OLD_CHECKSUMS,
    )
    return dev, records.identity(root, files, original)


def partition(
    root: Path, dev: Row, index: Row, synthetic: bool
) -> tuple[dict[str, list[int]], dict[str, set[str]]]:
    original = (json.dumps(index, sort_keys=True, indent=2) + "\n").encode()
    spec = load(root / "splits_manifest.json")
    if not synthetic:
        need(
            sha(original) == spec["sha256"]["heldout/index.json"],
            "sealed question commitment",
        )
    ids = development.ids_for(index)
    prior = load(root / "prior_ids.json")
    fresh = {}
    for t, v in ids.items():
        counts = spec["draw"]["counts"][t]
        need(len(v) == counts["counts"]["heldout"], "reserved count")
        need(
            all(set(v).isdisjoint(bank[t]) for bank in dev["ids"].values()),
            "development leak",
        )
        left = set(v) - set(prior.get(t, []))
        need(
            len(v) - len(left)
            == counts["previous_confirmation_in_heldout"]
            == PRIOR.get(t, 0),
            "Study 45 overlap",
        )
        if t != "retention":
            fresh[t] = set(map(str, left))
    need(sum(map(len, fresh.values())) == 439, "fresh count")
    return ids, fresh


def heldout(root: Path, receipt: Row, dev: Row, pin: Row) -> Row:
    need(receipt["kind"] in ("synthetic", "production"), "export kind")
    synthetic = receipt["kind"] == "synthetic"
    evidence: Row = {}
    if synthetic:
        from synthetic import fixture

        need(
            canonical(receipt) == canonical(fixture(root, dev, pin)), "fixture mismatch"
        )
    else:
        evidence["provenance"] = records.provenance(receipt, pin)
    ids, fresh = partition(root, dev, receipt["index"], synthetic)
    extra = receipt["supplement"]
    need(
        len(extra) == 64
        and all(
            type(x["index"]) is int
            and x["index"] >= 0
            and len(x["question_sha256"]) == 64
            for x in extra
        ),
        "supplement",
    )
    passages = ids["retention"] + [v["index"] for v in extra]
    need(
        len(set(passages)) == 128
        and all(
            set(passages).isdisjoint(bank["retention"]) for bank in dev["ids"].values()
        ),
        "passage reuse",
    )
    code = receipt["code"]
    need(
        set(code) == set(CODE)
        and set(receipt["arms"]) == set(ROSTER)
        and set(receipt["panels"]) == set(PANELS),
        "incomplete confirmation",
    )
    images = load(root / "images.json")
    scores: dict[str, Scores] = {}
    guards: dict[str, Row] = {}
    lengths: list[int] | None = None
    calls: set[str] = set()
    for arm in ROSTER:
        rows = receipt["arms"][arm]
        need(set(rows) == set(PANELS), "worker coverage")
        scores[arm] = {}
        for g, r in rows.items():
            development.identity(r, arm, "heldout", g, images, dev["baselines"][g])
            x = r["execution"]
            need(
                x["runner_sha256"] == RUNNER
                and x["panel_sha256"] == receipt["panels"][g]
                and len(x["panel_sha256"]) == 64
                and x["call"] not in calls,
                "panel binding",
            )
            need(
                x["inventory_sha256"] == dev["inventory"][arm]["inventory_sha256"],
                "checkpoint",
            )
            need(
                all(x[k] == v for k, v in dev["topology"][arm].items()),
                "checkpoint path or GPU",
            )
            if not synthetic:
                need(
                    x["call"].startswith("fc-") and x["task"].startswith("in-"),
                    "worker execution",
                )
            for t in PANELS[g]:
                if t in code:
                    need(
                        r["native_ids"] == code[t]
                        and len(bytes.fromhex(code[t]["sha256"])) == 32,
                        "native ID assignment",
                    )
            calls.add(x["call"])
            local = {"panels": {t: {"open": ids[t]} for t in PANELS[g]}}
            need(
                r["inputs_sha256"]
                == sha((json.dumps(local, sort_keys=True) + "\n").encode()),
                "worker split",
            )
            scores[arm].update(validate_panel(g, r, ids, code))
        record = rows["retention"]["retention"]
        w = record["witnesses"]
        pooled = retention(w, passages)
        check_metrics(pooled, dict(record, n=128))
        current = [v["prose_token_count"] for v in w]
        need(lengths is None or lengths == current, "unpaired prose")
        lengths = current
        guards[arm] = dict(
            pooled=pooled,
            original=retention(w[:64], passages[:64]),
            supplement=retention(w[64:], passages[64:]),
        )
    return dict(
        kind=receipt["kind"],
        binding=pin,
        **evidence,
        **compare(scores, guards, dev["floors"], fresh),
    )


def verify(root: Path = ROOT) -> Row:
    dev, pin = inspect(root)
    present = {n for n in EXTRA if (root / n).exists()}
    if not present:
        return dict(
            kind="sealed", binding=pin, witnesses=2432, max_error=dev["max_error"]
        )
    need(
        present == EXTRA and (root / EXPORT).stat().st_size < LIMIT, "incomplete export"
    )
    blob = (root / EXPORT).read_bytes()
    need((root / SUM).read_bytes() == lines({EXPORT: sha(blob)}), "heldout checksum")
    raw = gzip.decompress(blob)
    receipt = parse(raw)
    need(canonical(receipt) == raw, "noncanonical receipt")
    return heldout(root, receipt, dev, pin)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", required=True)
    parser.parse_args()
    result = verify()
    if result["kind"] == "sealed":
        print(
            f"Study 47 sealed. 19 development arms, {result['witnesses']} witnesses, max error {result['max_error']:.17g}. No held-out scores."
        )
    else:
        sys.stdout.buffer.write(canonical(result))


if __name__ == "__main__":
    main()
