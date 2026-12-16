"""Local tests require no credentials or held-out data."""

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from healing import Codec, pilot
from ladder import spectrum, teacher
from measure import NF4, quantize
from score_frozen import (
    BINDING,
    FILES,
    RESULTS,
    ROOT,
    artifacts,
    authorize,
    close,
    digest,
    load,
    verify,
)
from statistics_panel import predict


def test_pilot() -> None:
    r = pilot()
    assert r["canonical_error"] == r["marginal_error"] == 0
    assert r["naive_error"] > 0.69 and r["top_ids_differ"]
    assert r["rows"][0]["healed"] == r["rows"][-1]["healed"]


def test_prefix_utf8() -> None:
    codec = Codec(
        lambda s: tuple(s.encode()), lambda t: bytes(t).decode(errors="replace")
    )
    text = "school café" + "x" * 15
    a, b, i = codec.prefix(text, text + "s")
    assert i == len("school caf") and a[:i] == b[:i] and len(a) - i >= 16
    with pytest.raises(ValueError):
        Codec(lambda s: (1,), lambda t: "wrong").checked(text)


def test_spectrum_and_twins() -> None:
    x = np.eye(8)[None]
    assert spectrum(x) == pytest.approx([1, 1, 1])
    assert spectrum(3 * x) == pytest.approx(spectrum(x))
    with pytest.raises(ValueError):
        spectrum(x * 0)
    row = teacher(16, 2, 77)
    assert row["features"] == row["twin"] and row["max_delta"] == 0


def test_quantizers() -> None:
    values = torch.tensor(NF4 * 4).reshape(1, 64)
    x = torch.cat([values, values * 2, values * 0])
    assert torch.equal(quantize(x, "nf4"), x)
    y = quantize(x, "int8")
    assert torch.isfinite(y).all() and torch.equal(y[0] * 2, y[1])
    assert (y - x).abs().max() <= 1 / 127


def test_fit_replay() -> None:
    c = load(RESULTS / "calibration.json")
    assert {row["width"] for row in c["fit"]} == {16, 64}
    assert math.isfinite(predict(c["fit"][0]["features"], c["coefficients"]))
    assert close(1.0, 1.0 + 1e-15) and not close(1.0, 1.00001)
    verify()


def test_gate() -> None:
    with pytest.raises(ValueError):
        authorize(digest(BINDING), "")
    with pytest.raises(ValueError):
        authorize("", "human:test")


def synthetic_exports() -> dict[str, str]:
    # Exercise the sealed schema with recycled development observations only.
    data = load(RESULTS / "validation_paired_vectors.json")
    fake: list[dict[str, Any]] = data["models"][:4]
    for m, entry in zip(fake, load(ROOT / "checkpoints.json")["reserved"], strict=True):
        m["repo"], m["step"], m["revision"] = entry
        m["call"] = "synthetic"
    for row in data["teachers"]:
        row.update(width=256, seed=88000 + row["seed"] - 3300)
    return artifacts(
        {"models": fake, "teachers": data["teachers"], "synthetic": True},
        "human:synthetic-test",
    )


def test_portable_replay(tmp_path: Path) -> None:
    study = tmp_path / "study"
    shutil.copytree(
        ROOT, study, ignore=shutil.ignore_patterns(".*", "__pycache__", "heldout_*")
    )
    assert not (study / ".git").exists()
    for name, text in synthetic_exports().items():
        (study / "results" / name).write_text(text)
    cmd = [sys.executable, "-S", "score_frozen.py", "replay", "--verify"]
    result = subprocess.run(cmd, cwd=study, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "Held-out replay verified."
    print(result.stdout.strip())
    path = study / "results" / FILES[1]
    changed = json.loads(path.read_text())
    changed["r2_log2"] = 0
    path.write_text(json.dumps(changed))
    assert (
        subprocess.run(cmd, cwd=study, capture_output=True, check=False).returncode != 0
    )
