"""Bind actual imports, scoring rules and panel membership before test forwards."""

from dataclasses import asdict
from pathlib import Path

import editing
import models
import panels
import planted
import scoring
import specialists
from weight_editing import loeo_attribution, multiblock_allocator, nullspace_merge


def protocol() -> dict:
    return {
        "allowed_dev": "Only dev associations and dev anchors calibrate edits. "
        "Fit specialists and their spans on train, tune scale and density on dev.",
        "edit_arms": editing.ARMS,
        "merge_arms": specialists.ARMS,
        "primary": "Per-batch mean of base miss AND full top-1 hit AND omission miss",
        "scoring": "Refit every omission from origin. Bootstrap edit rows with paired "
        "paraphrases and paired anchor texts separately. Logit interference.",
        "edit_selection": "Maximize dev flips minus positive excess anchor token NLL "
        "among configurations with at least two blocks. First maximum wins.",
        "merge_selection": "Minimize equal-weight domain dev mean nats per byte.",
        "calibration": [asdict(r) for r in panels.associations(True)],
        "test_batches": [
            {"size": n, "start": i} for i, n in ((0, 8), (8, 16), (24, 32))
        ],
        "test": [asdict(r) for r in panels.associations(False)],
        "dev_anchors": panels.anchors(True),
        "test_anchors": panels.anchors(False),
        "merge_english_indices": list(range(48)),
        "domains": {
            name: {
                split: panels.domain(name, split) for split in ("train", "dev", "test")
            }
            for name in "AB"
        },
    }


def imports() -> list[Path]:
    return [
        Path(m.__file__).resolve()
        for m in (
            editing,
            models,
            panels,
            planted,
            scoring,
            specialists,
            loeo_attribution,
            multiblock_allocator,
            nullspace_merge,
        )
    ] + [Path(__file__).resolve()]
