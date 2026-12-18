from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch

from banks import TARGETS, read
from code_tasks import outcomes
from config_check import INFERENCE, verify_config
from custody import authorize, exercise, fixture, synthetic_result
from donors import admitted
from headroom import projected
from score_frozen import DIRECTIVE, SCOPE, inspect, replay


class Volume:
    def reload(self) -> None:
        pass

    def commit(self) -> None:
        pass


@dataclass
class Handle:
    object_id: str
    output: dict[str, Any]

    def get(self) -> dict[str, Any]:
        return self.output


class Workers:
    def __init__(self) -> None:
        self.calls: dict[str, Handle] = {}

    def spawn(self, key: str, identity: str) -> Handle:
        ident = "fc-" + str(len(self.calls))
        self.calls[ident] = Handle(ident, synthetic_result(key, identity))
        return self.calls[ident]


def test_resume_and_tamper(tmp_path: Path) -> None:
    workers = Workers()
    mount = tmp_path / "spool"
    mount.symlink_to(tmp_path, target_is_directory=True)
    result = exercise(mount, Volume(), workers, workers.calls.__getitem__)
    assert len(workers.calls) == 7 and result[1] == "Held-out replay verified."
    with pytest.raises(ValueError):
        replay(mount / "export", synthetic=False)
    (mount / "export" / "heldout" / "claim.json").unlink()
    with pytest.raises(ValueError, match="Partial export"):
        replay(mount / "export", synthetic=True)


def test_approval_scope(tmp_path: Path) -> None:
    study = tmp_path / "study"
    audit = tmp_path / "audit"
    study.mkdir()
    audit.mkdir()
    fixture(study, audit, Volume())
    with pytest.raises(ValueError):
        authorize(study, "human:" + DIRECTIVE + ":other", audit, synthetic=True)
    proof = json.loads((audit / "audit.json").read_text())
    proof["binding"]["scorer_binding_sha256"] = "0" * 64
    (audit / "audit.json").write_text(json.dumps(proof))
    with pytest.raises(PermissionError):
        authorize(study, f"human:{DIRECTIVE}:{SCOPE}", audit, synthetic=True)
    (study / "score_frozen.py").write_text("pass")
    with pytest.raises(ValueError):
        inspect(study, synthetic=True)


def test_screen_and_draw() -> None:
    data = read("split.json")
    assert set(data["panels"]) == set(TARGETS)
    for key, number in TARGETS.items():
        opened, held = [data["panels"][key][part] for part in ("open", "heldout")]
        audit = data["audit"][key]
        assert len(held) == min(number, sum(audit["survivors"].values()))
        assert len(set(opened + held)) == len(opened) + len(held)
        assert audit["max_tfidf"] < 0.5 and audit["max_bank_cosine"] < 0.5
        if key.startswith("aime"):
            assert set(opened + held) == set(range(30)) and len(opened) == 10
        else:
            assert len(opened) >= 16
        assert read("renames.json")[key][0] not in held
        assert data["audit"][key]["max_cosine"] < 0.85
    screen = read("screen.json")
    assert screen["counts"] == {
        "X_fit": 256,
        "P_select": 64,
        "P_guard": 64,
        "P_cal": 64,
        "G_cal": 128,
        "G_heldout": 64,
    }
    assert max(screen["max_tfidf"], screen["max_minilm"]) < 0.5
    assert screen["exact_or_span_or_syntax_hits"] == 0


def test_donors() -> None:
    table = read("eligibility.json")
    assert set(table["gaps"]) == set(read("models.json")) - {"3B", "7B"}
    assert (
        sorted(k for k, v in table["gaps"].items() if admitted(v)) == table["admitted"]
    )
    scores = dict.fromkeys(TARGETS, 0.0)
    scores["aime25"] = 2.0
    assert not admitted(scores)
    scores["aime25"] = float("nan")
    with pytest.raises(ValueError):
        admitted(scores)
    del scores["aime25"]
    with pytest.raises(ValueError):
        admitted(scores)


def test_split_gate() -> None:
    rows = {
        str(i): [
            {
                "task_id": str(i),
                "base_status": "pass",
                "plus_status": "pass" if i == 1 else "fail",
            }
        ]
        for i in range(3)
    }
    scores = outcomes(rows, list(rows))
    assert sum(scores.values()) / len(scores) == 1 / 3
    with pytest.raises(ValueError):
        outcomes(rows, ["1", "1", "2"])


@pytest.mark.parametrize("field", INFERENCE)
def test_config(tmp_path: Path, field: str) -> None:
    settings: dict[str, object] = dict.fromkeys(INFERENCE, 1)
    settings["rope_theta"] = 1000000.0
    base = tmp_path / "base"
    model = tmp_path / "model"
    for d in (base, model):
        d.mkdir()
        (d / "config.json").write_text(json.dumps(settings))
        (d / "generation_config.json").write_text('{"eos_token_id":[151645,151643]}')
    verify_config(base, model)
    del settings[field]
    settings["rope_parameters"] = {"rope_theta": 1000000.0}
    (model / "config.json").write_text(json.dumps(settings))
    with pytest.raises(ValueError):
        verify_config(base, model)


def test_protected_projection() -> None:
    torch.manual_seed(730)
    x = torch.randn(7, 23)
    p = torch.randn(5, 23)
    y = torch.randn(7, 6)
    delta = projected(x, p, y)
    assert (p @ delta.T).abs().max() < 1e-5
    assert (x @ delta.T - y).norm() < y.norm()


@pytest.mark.parametrize("field", ["base_status", "plus_status", "status"])
def test_native_vocabulary(field: str) -> None:
    row = {
        "task_id": "a",
        "base_status": "pass",
        "plus_status": "pass",
        "status": "pass",
    }
    for value in ("pass", "fail", "timeout"):
        row[field] = value
        assert outcomes({"a": [row]}, ["a"], hard=field == "status") == {
            "a": int(value == "pass")
        }
    row[field] = "crashed"
    with pytest.raises(ValueError, match="Unrecognized"):
        outcomes({"a": [row]}, ["a"], hard=field == "status")


def test_portable_tampering(tmp_path: Path) -> None:
    import subprocess
    import sys

    from score_frozen import canonical, sha

    workers = Workers()
    exercise(tmp_path, Volume(), workers, workers.calls.__getitem__)
    root = tmp_path / "export"
    script = [sys.executable, "-S", "score_frozen.py"]
    assert (
        subprocess.check_output(script, cwd=root, text=True).strip()
        == "Held-out replay verified."
    )
    for name in (
        "SYNTHETIC",
        "dev_freeze_manifest.json",
        "scorer_binding.json",
        "SHA256SUMS",
        "heldout/claim.json",
        "heldout/scores.json",
        "heldout/commitment.sha256",
    ):
        path = root / name
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        assert (
            subprocess.run(
                script, cwd=root, capture_output=True, check=False
            ).returncode
            == 1
        )
        path.write_bytes(original)
    scores = root / "heldout/scores.json"
    claim = (root / "heldout/claim.json").read_bytes()
    original = scores.read_bytes()
    for group, task, slot in (
        ("plus", "humaneval", 0),
        ("plus", "mbpp", 1),
        ("hard", "bigcodebench", 0),
    ):
        rows = json.loads(original)
        rows["fixture/" + group][task]["2"][slot] = "invalid"
        scores.write_bytes(canonical(rows))
        (root / "heldout/commitment.sha256").write_text(
            sha(claim + scores.read_bytes()) + "\n"
        )
        result = subprocess.run(script, cwd=root, capture_output=True, check=False)
        assert result.returncode == 1 and b"Unrecognized result" in result.stderr


def test_sealed_instances() -> None:
    from banks import pools
    from partition import candidates, exposure, lexical
    from weights import ROOT

    if not (ROOT / "weights").is_dir():
        pytest.skip(
            "Full comparison requires the three study tokenizers and six frozen banks"
        )
    data = pools()
    texts, excluded, public, banks = exposure(data)
    draw = read("split.json")
    selected = [(k, i) for k, p in draw["panels"].items() for i in p["heldout"]]
    assert len(public) == 257 + 2 * 12 and len(banks) == 3 * 640
    assert len(selected) == len(set(selected)) == 942
    assert set(selected).isdisjoint(excluded)
    assert set(selected) <= candidates(data, excluded).keys()
    hits, maxima = lexical(
        list(texts.values()), public + banks, [texts[key] for key in selected]
    )
    assert not any(hits)
    assert all(0 <= v < 0.5 for v in maxima)
    for task in draw["panels"]:
        maximum = max(
            v for (k, _), v in zip(selected, maxima, strict=True) if k == task
        )
        assert maximum == pytest.approx(draw["audit"][task]["max_tfidf"], abs=1e-10)
