"""Require scored exports, independent pins and the shared source inventory."""

import shutil
from pathlib import Path

import pytest

from tooling.prescale_readiness._decoding_pins import (
    CIRCUIT_SYNTHESIS,
    DECODING_STUDIES,
    PRODUCT_KEYS,
    WHOLE_MODEL,
)
from tooling.prescale_readiness._omnimodal_pins import FLAGSHIP, HUB_ATLAS, OMNIMODAL
from tooling.prescale_readiness.circuits import stage_pinned
from tooling.prescale_readiness.confirmations import (
    flagship_summary,
    verify_package_sources,
)
from tooling.prescale_readiness.decoding_studies import (
    circuit_synthesis_summary,
    hypernetwork_summary,
    routing_summary,
)
from tooling.prescale_readiness.replay import read

ROOT = Path(__file__).resolve().parents[3]
PINS = OMNIMODAL | DECODING_STUDIES


@pytest.mark.parametrize(
    ("path", "name"),
    [(path, name) for path, pins in PINS.items() for name in pins]
    + [(path, "score_frozen.py") for path in PINS]
    + [(WHOLE_MODEL, "development.json.gz"), (WHOLE_MODEL, "scoreboard.json")]
    + [(FLAGSHIP, "stage2_recovery/recovery_binding.json")],
)
def test_missing_or_modified_evidence(tmp_path: Path, path: Path, name: str) -> None:
    source = tmp_path / "source"
    shutil.copytree(ROOT / path, source / path)
    file = source / path / name
    file.unlink()
    with pytest.raises(FileNotFoundError):
        stage_pinned(source, path, tmp_path / "missing", PINS[path])
    file.write_bytes(b"modified")
    with pytest.raises(ValueError, match=name):
        stage_pinned(source, path, tmp_path / "changed", PINS[path])


def test_workspace_drift(tmp_path: Path) -> None:
    spec = read(ROOT / HUB_ATLAS / "packages.json")
    assert spec == read(ROOT / FLAGSHIP / "packages.json")
    for name in spec["files"]:
        copy = tmp_path / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, copy)
    verify_package_sources(tmp_path, spec)
    copy.write_bytes(b"changed")
    with pytest.raises(ValueError, match="package sources"):
        verify_package_sources(tmp_path, spec)


@pytest.mark.parametrize("kind", ["sealed", "synthetic"])
def test_only_production_counts(kind: str) -> None:
    with pytest.raises(ValueError, match="confirmation evidence"):
        flagship_summary({"kind": kind})


def test_current_source_inventory(tmp_path: Path) -> None:
    import tomllib

    spec = read(ROOT / PRODUCT_KEYS / "packages.json")
    project = tomllib.loads(
        (ROOT / "04_weight_decoding/weight-decoding/pyproject.toml").read_text()
    )["project"]
    assert project["version"] == "1.2.0"
    assert spec["versions"]["weight-decoding"] == "1.1.0"
    assert {"cuda", "vllm"} <= project["optional-dependencies"].keys()
    for name in spec["files"]:
        copy = tmp_path / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, copy)
    verify_package_sources(tmp_path, spec, historical=False)
    kernel = next(tmp_path.rglob("ultra_circuit_kernels.py"))
    kernel.write_bytes(b"changed")
    with pytest.raises(ValueError, match="package sources"):
        verify_package_sources(tmp_path, spec, historical=False)

    synth_spec = read(ROOT / CIRCUIT_SYNTHESIS / "packages.json")
    assert synth_spec["versions"]["weight-decoding"] == "1.2.0"
    assert len(synth_spec["files"]) == 122
    verify_package_sources(ROOT, synth_spec, historical=False)


def test_development_cannot_substitute_for_held_out(tmp_path: Path) -> None:
    for record in ({"kind": "synthetic"}, {"status": "sealed"}):
        with pytest.raises(ValueError, match="routing evidence"):
            routing_summary(tmp_path, record)
        with pytest.raises(ValueError, match="circuit synthesis evidence"):
            circuit_synthesis_summary(record)
    with pytest.raises(ValueError, match="held-out"):
        hypernetwork_summary({})
