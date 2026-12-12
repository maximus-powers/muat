"""Exercise the local Wave 3 entry point without the worker ML stack."""

import subprocess
import sys
from pathlib import Path


def test_wave3_client_can_validate_before_judging_without_ml_packages() -> None:
    """The orchestration client must reach validation with the Modal SDK alone."""
    script = """
import sys

for package in ("numpy", "torch", "scipy", "safetensors", "peft", "transformers"):
    sys.modules[package] = None

from milestones.scripts import modal_flagship1_hyper_decoder as driver

roster = driver.derive_canonical_wave3_arm_roster_spec()
try:
    driver.validate_wave3_cross_shard_pairing_and_roster(
        [],
        expected_ordered_llm_arm_ids=roster["ordered_llm_arm_ids"],
        expected_paired_references=roster["paired_reference_by_arm"],
    )
except ValueError as error:
    assert "shard_outputs must be non-empty" in str(error)
else:
    raise AssertionError("Missing Wave 3 inputs were accepted")
"""
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
        timeout=30,
    )
