"""Resolve repository paths stored in immutable experiment receipts."""

from pathlib import Path

DECODING = Path("04_weight_decoding")
ALGEBRA = Path("03_behavioral_algebra")
PROBE_RELEASE = Path(
    "tooling/prescale_readiness/fixtures/behavioral-fingerprinting-0.4.0"
)


def study_path(name: str, expected: str | None = None) -> Path:
    """Keep original receipt keys while reading the relocated files."""
    path = Path(name)
    if (
        path == DECODING / "weight-decoding/pyproject.toml"
        and expected
        == "378fb05382e85a92770896bbeb46aa07e1e63ba82722e28e36007d8c033dd109"
    ):
        return Path(
            "tooling/prescale_readiness/fixtures/weight-decoding-0.7.0/pyproject.toml"
        )
    probes = Path("02_behavioral_fingerprinting/behavioral-fingerprinting")
    if path.is_relative_to(probes) and path.name in {
        "CHANGELOG.md",
        "pyproject.toml",
        "multichannel_probes.py",
        "readout_hillclimb.py",
        "test_multichannel_probes.py",
        "test_preflight.py",
    }:
        old = PROBE_RELEASE / path.relative_to(probes)
        return old.with_suffix(".py.in") if old.suffix == ".py" else old
    if path.parts[0] not in {"03_weight_decoding", "04_weight_editing"}:
        return path
    _, section, *rest = path.parts
    if section in {"weight-decoding", "weight-editing"}:
        if rest in (["CHANGELOG.md"], ["pyproject.toml"]):
            # Both package revisions predate the combined distribution.
            return Path("tooling/prescale_readiness/fixtures", section, *rest)
        section = "weight-decoding"
    return DECODING.joinpath(section, *rest)
