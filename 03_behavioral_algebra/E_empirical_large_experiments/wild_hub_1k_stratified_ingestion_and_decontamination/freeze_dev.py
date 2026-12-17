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
        "base": "ff57dcdf55948403dae197aa5a251b45e0abe95e",
        "stage": 1,
        "reserved": "sealed",
        "files": hashes(files(), ROOT),
    }
    MANIFEST.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    SUMS.write_text(sums(files() + [MANIFEST], ROOT))
    BINDING.write_text(json.dumps(binding(), sort_keys=True, indent=2) + "\n")
    SECOND.write_text(sums([*SCORER.glob("*.py"), BINDING], SCORER))
    verify()
