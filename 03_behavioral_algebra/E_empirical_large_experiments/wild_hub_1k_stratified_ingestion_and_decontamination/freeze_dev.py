"""Seal the open artifacts once the mounted preflight is clean."""

import json

from score_frozen import (
    BINDING,
    MANIFEST,
    ROOT,
    SCORER,
    SECOND,
    SUMS,
    binding,
    files,
    hashes,
    sums,
    verify,
)

if __name__ == "__main__":
    manifest = {
        "base": "17a6179465d3b91e15715950adb2d8c3308815c8",
        "stage": 1,
        "open_seed": 771341,
        "reserved_seed": 928741,
        "reserved": "sealed",
        "files": hashes(files(), ROOT),
    }
    MANIFEST.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    SUMS.write_text(sums(files() + [MANIFEST], ROOT))
    BINDING.write_text(json.dumps(binding(), sort_keys=True, indent=2) + "\n")
    SECOND.write_text(sums([*SCORER.glob("*.py"), BINDING], SCORER))
    verify()
