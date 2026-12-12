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


def test_v1_8_slim_client_ast_gate_and_billing_constants_without_ml_packages() -> None:
    """Verify v1.8 AST gate and $0.03 CPU preflight cap work with zero ML packages."""
    script = """
import sys

for package in ("numpy", "torch", "scipy", "safetensors", "peft", "transformers"):
    sys.modules[package] = None

from milestones.scripts import modal_flagship1_hyper_decoder as driver
from model_zoo.muat_lib.harness.billing_guard import BatchReservationSpec

ast_meta = driver.verify_flagship1_driver_ast_and_phase1b_gate()
assert ast_meta["phase1a_v1_8_timeout_sec"] == 720
assert ast_meta["phase1a_v1_8_cpu_hard_limits"] == (16.0, 16.0)
assert ast_meta["phase1a_v1_8_memory_mb_hard_limits"] == (16384, 16384)
assert abs(ast_meta["phase1a_v1_8_published_750s_cost_usd"] - 0.183840) < 1e-9
assert abs(ast_meta["phase1a_v1_8_single_cpu_reservation_usd"] - 0.187500) < 1e-9
assert ast_meta["gpus_bound"]["run_phase1a_v1_8_cpu_preflight"] is None
assert abs(driver.FLAGSHIP1_V18_AUTHORIZED_CPU_STUDY_SUBCAP_USD - 18.650000) < 1e-6

spec = BatchReservationSpec(
    study_id=driver.FLAGSHIP1_STUDY_ID,
    stage="flagship1_phase1a_v1_8_cpu_preflight",
    decorated_timeout_sec=driver.FLAGSHIP1_PHASE1A_V18_CPU_TIMEOUT_SEC,
    n_workers=1,
    rate_usd_per_hr=driver.FLAGSHIP1_V18_CPU_RATE_USD_PER_HR,
)
assert abs(spec.upper_bound_usd - 0.187500) < 1e-6
"""
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
        timeout=30,
    )
