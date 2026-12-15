"""Read the frozen panel and verify the original response chain before use."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "probe_saturation"
STATE = HERE.parents[2] / ".local_agent_state/preflagship"
RESPONSE_SHA = "176ea37e222d53254633ab289d67d4e0bca086afa9e282304f5c8ff0f23350da"
PANEL_SHA = "f3ecc5bb21c3c090176224f3af231d871f37fde12c413630189ecd103f3e79ee"
SUMMARY_SHA = "f981a779dafc677395b104c1f3fda02709c06da5ebab72187f0c87cb2c11637b"


def disk_guard(reserve: int = 0) -> None:
    if shutil.disk_usage("/Users/max").free < 25 * 1024**3 + reserve:
        raise OSError("25 GiB free-space floor")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified(path: Path, expected: str) -> dict:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Digest mismatch for {path.name}")
    return json.loads(raw)


def panel() -> tuple[list, dict, dict]:
    disk_guard()
    folder = STATE / "responses"
    proof = verified(folder / "complete.json", RESPONSE_SHA)
    manifest = verified(SOURCE / "panel.json", PANEL_SHA)
    summary = verified(SOURCE / "study_summary.json", SUMMARY_SHA)
    bank = verified(STATE / "prompt_bank.json", manifest["prompt_bank_sha256"])
    rows = [row for row in manifest["records"] if row["status"] == "accepted"]
    if len(rows) != 200 or len({r["weights_sha256"] for r in rows}) != 200:
        raise ValueError("Expected 200 distinct accepted weights")
    if len(proof["receipts"]) != 224 or len(manifest["records"]) != 224:
        raise ValueError("Incomplete receipt ledger")
    for row in manifest["records"]:
        name = f"{row['index']:03d}.json"
        receipt = verified(folder / name, proof["receipts"][name])
        if (
            row["receipt_sha256"] != proof["receipts"][name]
            or receipt["status"] != row["status"]
        ):
            raise ValueError("Receipt status or hash mismatch")
        if row["status"] != "accepted":
            continue
        if sha((folder / name).with_suffix(".npz")) != row["response_sha256"]:
            raise ValueError("Response hash mismatch")
        if any(
            row[key] != receipt[key]
            for key in ("weights_sha256", "response_sha256", "status")
        ):
            raise ValueError("Receipt mismatch")
    for parent in {r["parent_lineage_id"] for r in rows}:
        if (
            len({r["model_type"] for r in rows if r["parent_lineage_id"] == parent})
            != 1
        ):
            raise ValueError("Parent crosses family boundary")
    if (
        len(bank["items"]) != 768
        or bank["target"] != [i for i in range(768) if i % 96 >= 64]
        or sorted(bank["observation_orders"][0])
        != [i for i in range(768) if i % 96 < 64]
    ):
        raise ValueError("Unexpected template split")
    return rows, bank, summary


def load_rows(rows: list) -> np.ndarray:
    output = []
    for row in rows:
        path = STATE / "responses" / f"{row['index']:03d}.npz"
        if sha(path) != row["response_sha256"]:
            raise ValueError("Altered response")
        with np.load(path, allow_pickle=False) as archive:
            values = archive["byte_nll"]
        if (
            values.dtype != np.float32
            or values.shape != (768, 4)
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid FP32 response")
        output.append(values)
    return np.array(output, dtype=np.float64)
