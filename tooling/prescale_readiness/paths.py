"""Resolve repository paths stored in immutable experiment receipts."""

from pathlib import Path

DECODING = Path("04_weight_decoding")
ALGEBRA = Path("03_behavioral_algebra")


def study_path(name: str) -> Path:
    """Keep original receipt keys while reading the relocated files."""
    path = Path(name)
    if path.parts[0] not in {"03_weight_decoding", "04_weight_editing"}:
        return path
    _, section, *rest = path.parts
    if section in {"weight-decoding", "weight-editing"}:
        if rest in (["CHANGELOG.md"], ["pyproject.toml"]):
            # Both package revisions predate the combined distribution.
            return Path("tooling/prescale_readiness/fixtures", section, *rest)
        section = "weight-decoding"
    return DECODING.joinpath(section, *rest)
