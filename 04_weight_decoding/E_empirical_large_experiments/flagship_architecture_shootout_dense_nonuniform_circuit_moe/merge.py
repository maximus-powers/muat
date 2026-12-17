"""Unmodified mergekit CLI controls on all-suite admitted inputs."""

from __future__ import annotations

import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

from banks import read
from config_check import finish
from weights import ROOT

METHODS = ("ties", "dare_ties", "della", "model_stock", "slerp", "moe")


def inputs(size: str) -> list[str]:
    roster = read("eligibility.json")["admitted"]
    options = [key for key in roster if key.endswith("-" + size)]
    primary = "reason-3B" if size == "3B" else "math-7B"
    if primary not in options or len(options) < 2:
        raise ValueError("Two screened donors required")
    return [primary, next(x for x in options if x != primary)]


def merge(size: str, method: str) -> None:
    if version("mergekit") != "0.1.5" or method not in METHODS:
        raise ValueError("Unknown merge")
    arm = size + "-" + method
    output = ROOT / "compiled" / arm
    output.parent.mkdir(exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    stock = (ROOT / "weights" / size).resolve()
    donors = [(ROOT / "weights" / name).resolve() for name in inputs(size)]
    config = Path("/tmp") / (arm + ".yaml")
    if method == "moe":
        fit = read("X_fit.json")
        spec: dict[str, Any] = {
            "base_model": str(stock),
            "gate_mode": "hidden",
            "dtype": "bfloat16",
            "experts_per_token": 1,
            "shared_experts": [
                {
                    "source_model": str(stock),
                    "positive_prompts": [row[2] for row in fit[128:140]],
                }
            ],
            "experts": [
                {
                    "source_model": str(donor),
                    "positive_prompts": [row[2] for row in fit[i * 64 : i * 64 + 12]],
                }
                for i, donor in enumerate(donors)
            ],
        }
        config.write_text(json.dumps(spec, sort_keys=True))
        cli = ["mergekit-moe", str(config), str(output), "--cuda"]
    else:
        from weight_decoding.realistic_harness_contract import mergekit_yaml

        invocation = mergekit_yaml(
            method, donors, base_model=stock, config=config, output=output
        )
        cli = [*invocation.cli_argv, "--cuda", "--random-seed", "45"]
    (ROOT / (arm + ".yaml")).write_bytes(config.read_bytes())
    with (ROOT / (arm + ".log")).open("wb") as log:
        code = subprocess.run(
            cli, check=False, stdout=log, stderr=subprocess.STDOUT
        ).returncode
    if code:
        raise RuntimeError((ROOT / (arm + ".log")).read_text(errors="replace")[-1600:])
    finish(size, arm, output)
    print(arm, "verified")


if __name__ == "__main__":
    merge(*sys.argv[1:])
