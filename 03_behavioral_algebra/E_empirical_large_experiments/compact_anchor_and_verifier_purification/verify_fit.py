"""Run only the fitting split through the branch verifier."""

import torch
from safetensors.torch import save_file

from problems import clamp_mask
from resources import STATE

if __name__ == "__main__":
    torch.set_num_threads(4)
    STATE.mkdir(exist_ok=True, parents=True)
    mask = clamp_mask()
    save_file({"accepted": mask}, STATE / "branches.safetensors")
    print("Executed", mask.numel(), "branches. Accepted", mask.sum().item())
