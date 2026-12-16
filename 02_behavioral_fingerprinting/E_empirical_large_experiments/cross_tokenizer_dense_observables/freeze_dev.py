"""Create one development manifest and a separately pinned scoring protocol."""

from runtime import ROOT, STATE
from seal import (
    BINDING,
    MANIFEST,
    SCORER,
    binding,
    check_unused,
    checks,
    manifest,
    write,
)

if __name__ == "__main__":
    check_unused(STATE)
    write(MANIFEST, manifest())
    write(BINDING, binding())
    first, second = checks()
    with (ROOT / "SHA256SUMS").open("x") as f:
        f.write(first)
    with (SCORER / "SHA256SUMS_STAGE2").open("x") as f:
        f.write(second)
