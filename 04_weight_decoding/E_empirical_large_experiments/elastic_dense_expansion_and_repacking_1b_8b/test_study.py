"""Open examples and fabricated bits only. No scoring calls or remote claims."""

from __future__ import annotations

import hashlib
import inspect
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import modal
import pytest

from analysis_plan import ARMS, METHODS, summarize
from panel import OPEN, generate, prose
from score_frozen import (
    BINDING,
    HERE,
    MANIFEST,
    SCORER,
    canonical,
    digest,
    exported,
    require_authorization,
    scorer_files,
    sources,
    verify,
)
from stage2_scorer.persistence import fresh_reader, scratch_path


def test_launcher() -> None:
    from stage2_scorer import evaluate_heldout as launcher

    assert modal.is_local()
    source = inspect.getsource(launcher)
    assert source.index("IMAGE.env(") < source.index("IMAGE.add_local_dir(")
    assert launcher.export_reader.name == "export_reader"
    assert fresh_reader.name == "fresh_reader"
    assert "export_reader.remote(" in inspect.getsource(launcher.run)


def test_separation() -> None:
    seen: set[str] = set()
    for split, n in OPEN.items():
        rows = generate(split)
        assert len(rows) == 240 * n
        assert {q.family for q in rows} == set(range(80))
        for q in rows:
            assert q.prompt not in seen and 0 <= q.gold < 4
            seen.add(q.prompt)
            assert (
                len(set(q.options)) == 4
                and len({len(a.encode()) for a in q.options}) == 1
            )
        for tech in (False, True):
            texts = prose(split, tech)
            assert len(set(texts)) == 128 and seen.isdisjoint(texts)
            seen.update(texts)
    with pytest.raises(PermissionError):
        generate("closed")
    with pytest.raises(PermissionError):
        prose("closed", False)


def test_paths() -> None:
    with pytest.raises(ValueError):
        scratch_path("../escape")
    rows = generate("fit")
    for i, q in enumerate(rows):
        if q.family >= 40 and q.branch < 0:
            following = rows[i + 1 : i + 5]
            assert [r.branch for r in following] == list(range(4))
            assert sorted(r.gold for r in following) == list(range(4))
            assert all(
                q.options[j].split()[0] in r.prompt for j, r in enumerate(following)
            )


@pytest.mark.parametrize(
    "value",
    ["", "human:a", "human:-ab", "human:xyz\n", "human:" + "a" * 129, "operator:xyz"],
)
def test_bad_authorization(value: str) -> None:
    with pytest.raises(ValueError):
        require_authorization(value)


def synthetic() -> dict[str, Any]:
    rng = random.Random(960)
    return {
        "correct": {
            k: [
                rng.randrange(2)
                for _ in range(600 if k in ("handoff", "shuffled") else 1200)
            ]
            for k in METHODS
        },
        "mid": {k: [rng.randrange(2) for _ in range(600)] for k in METHODS},
        "prose": {
            k: {
                "general": 20,
                "technical": 30,
                "general_fires": 0,
                "technical_fires": 0,
                "task_total": 3600,
                "task_fires": 1,
                "expert_counts": [1, 0, 0, 0, 0, 0],
            }
            for k in ARMS
        },
        "changed_donors": 1,
        "domain": {},
    }


def test_contrasts() -> None:
    data = synthetic()
    data["correct"]["donor8"] = [1] * 1200
    data["correct"]["shuffled"] = [1] * 600
    data["prose"]["contrastive"]["technical_fires"] = 7
    data["prose"]["wide"]["general"] = 21
    summary = summarize(data, 15)
    assert summary["selected"] == "deep"
    contrasts = summary["contrasts"]
    assert not contrasts["B_route"]["gate"]
    assert contrasts["D"]["delta"] == pytest.approx(
        summary["accuracy"]["handoff"]["composite"] - 1
    )
    assert contrasts["C"]["delta"] == pytest.approx(
        summary["accuracy"]["lcb"]["all"] - 1
    )
    data["mid"]["base"].pop()
    with pytest.raises(ValueError):
        summarize(data, 15)


def test_robust_gates() -> None:
    data = synthetic()
    for name in ("wide", "lcb"):
        data["correct"][name] = [1] * 1200
    data["prose"]["repack"]["technical"] = 31
    rows = summarize(data, 15, "wide", bootstrap=True)["contrasts"]
    assert rows["C"]["robust_pass"]
    assert rows["A"]["lower"] > 0 and rows["A"]["paired_supplement"]["lower"] > 0
    assert not rows["A"]["paired_supplement"]["passes"]
    assert not rows["A"]["robust_pass"]


def test_portable(tmp_path: Path) -> None:
    manifest = verify()
    assert manifest["selected"] == "wide"
    validation = json.loads((HERE / "results/validation_summary.json").read_bytes())
    contrasts = validation["contrasts"]
    for key, delta, original, paired in (
        ("A", -0.039583333333, -0.0875, -0.091666666667),
        ("C", 0.05625, 0.00625, 0.0),
    ):
        row = contrasts[key]
        assert row["delta"] == delta and row["lower"] == original
        assert row["passes"] is (original > 0)
        assert row["paired_supplement"] == {
            "units": 40,
            "seed": 329501,
            "draws": 10000,
            "lower": paired,
            "passes": False,
        }
        assert not row["robust_pass"]
    for key in ("B_width", "B_route", "D"):
        assert "paired_supplement" not in contrasts[key]
    # Copy only immutable text. No runtime state or Git checkout is needed.
    for p in [
        *sources(),
        *scorer_files(),
        MANIFEST,
        HERE / "SHA256SUMS",
        SCORER / "SHA256SUMS_STAGE2",
    ]:
        destination = tmp_path / p.relative_to(HERE)
        destination.parent.mkdir(exist_ok=True, parents=True)
        destination.write_bytes(p.read_bytes())

    def invoke(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-S", "score_frozen.py", *args],
            check=False,
            cwd=tmp_path,
            text=True,
            capture_output=True,
        )

    assert invoke().stdout == "Development freeze verified. Stage 2 remains sealed.\n"
    files = exported(
        synthetic(),
        manifest["selected"],
        digest(MANIFEST),
        digest(BINDING),
        "human:synthetic.test",
    )
    for name, content in files.items():
        (tmp_path / "results" / name).write_text(content)
    assert invoke("replay", "--verify").stdout == "Held-out replay verified.\n"
    receipt = tmp_path / "results" / "heldout_receipt.json"
    summary = tmp_path / "results" / "heldout_summary.json"
    for field in ("lower", "paired_supplement"):
        modified = json.loads(files[summary.name])
        del modified["contrasts"]["C"][field]
        summary.write_text(canonical(modified))
        # Even an updated receipt must not bypass recomputation from vectors.
        parsed = json.loads(files[receipt.name])
        parsed["sha256"][summary.name] = hashlib.sha256(
            summary.read_bytes()
        ).hexdigest()
        receipt.write_text(canonical(parsed))
        mismatch = invoke("replay", "--verify")
        assert (
            mismatch.returncode != 0 and "Held-out replay mismatch" in mismatch.stderr
        )
    summary.write_text(files[summary.name])
    parsed = json.loads(files[receipt.name])
    parsed["human_authorization"] = "human:other"
    receipt.write_text(canonical(parsed))
    assert invoke("replay", "--verify").returncode != 0
    (tmp_path / "analysis_plan.py").write_text("# changed")
    assert invoke().returncode != 0
