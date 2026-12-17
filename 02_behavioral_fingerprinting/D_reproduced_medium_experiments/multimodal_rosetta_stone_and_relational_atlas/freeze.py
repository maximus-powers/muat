"""Seal the development panel and the independent scorer inventory."""

import json

from score_frozen import (
    BINDING,
    DEV,
    RESULTS,
    ROOT,
    SCORER,
    STAGE,
    binding,
    digest,
    dump,
    sums,
    verify,
)


def freeze() -> None:
    manifest = {
        "base": "ff57dcdf55948403dae197aa5a251b45e0abe95e",
        "panel_sha256": digest((RESULTS / "panel.json").read_bytes()),
        "pairs": {"fit": 128, "validation": 64, "heldout": 96},
        "anchors": 64,
        "stage2": "sealed",
        "selection": "fit only",
        "bootstrap": {"seed": 34881, "draws": 10000, "rank": 99},
        "runtime": json.loads((RESULTS / "summary.json").read_bytes())["runtime"],
    }
    (ROOT / "dev_freeze_manifest.json").write_bytes(dump(manifest))
    (ROOT / "SHA256SUMS").write_bytes(sums(ROOT, DEV))
    (SCORER / "SHA256SUMS_STAGE2").write_bytes(sums(SCORER, STAGE))
    BINDING.write_bytes(dump(binding()))
    print(verify())


if __name__ == "__main__":
    freeze()
