"""Write the two nested commitments after exact development replay."""

import json

import torch
from safetensors.torch import load_file

from collect import ROOT, STATE, sealed
from develop import compute
from score_frozen import (
    BINDING,
    MANIFEST,
    SCORER,
    binding,
    development_files,
    manifest,
    stage_sums,
    sums,
)


def main() -> None:
    sealed()
    report, state = compute()
    cached = load_file(STATE / "routing.safetensors")
    if json.loads(json.dumps(report)) != json.loads(
        (ROOT / "results/development.json").read_text()
    ) or any(not torch.equal(v, cached[k]) for k, v in state.items()):
        raise ValueError("Replay failed")
    MANIFEST.write_text(json.dumps(manifest(), indent=2, sort_keys=True) + "\n")
    (ROOT / "SHA256SUMS").write_text(sums(development_files() + [MANIFEST]))
    BINDING.write_text(json.dumps(binding(), indent=2, sort_keys=True) + "\n")
    (SCORER / "SHA256SUMS_STAGE2").write_text(stage_sums())
    sealed()
    print("Development replay matched all validation rows and fitted tensors.")


if __name__ == "__main__":
    main()
