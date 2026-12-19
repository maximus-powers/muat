"""Authenticate metadata, then allow only verified development rows to reach disk."""

import hashlib
import io
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.with_name("probe_multichannel_joint_v2")
STATE = HERE.parents[2] / ".local_agent_state/multichannel"
SRC = HERE.parents[1] / "behavioral-fingerprinting/src/behavioral_fingerprinting"
PINS = {
    "complete_2b.json": "2f55793135c02bbf8f46819cd6ca8308304314c7016f562fc7b247a5c6accf14",
    "dev_2b_freeze_manifest.json": "b1da340c40a54c7fd27a2b6e05c1f600caf3eb29175eb931f00292aac168c3a9",
    "joint_results.json": "8871e7a387cb3238155606dedd851bc69ba055dab67a6411d7063139b4282035",
    "open_texts.json": "dc40b484de506309f66f9f3e483a105dbed9508dca41179e6184768b4be112ef",
    "readout_hillclimb.py": "f3bfd11fc173de40eba9318cf57a08cf96d077dac61aadfa006d9831dcba28d8",
}
COUNTS = {"full": (149, 111, 35), "parent_deduplicated": (92, 92, 19)}
sys.dont_write_bytecode = True
sys.path.insert(0, str(PRIOR))
import channels as prior


def require(ok: object, why: str) -> None:
    if not ok:
        raise ValueError(why)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def checked(path: Path, pin: str) -> bytes:
    raw = path.read_bytes()
    require(sha(raw) == pin, f"Digest mismatch for {path.name}")
    return raw


def check_closed(record: dict) -> None:
    require(record.get("reserved_families_opened") is False, "Expected closed freeze")


@dataclass(frozen=True)
class DevelopmentReader:
    rows: dict
    allowed: list[int]
    families: list[str]
    decode: Callable

    def read(self, indices: list[int]) -> list:
        require(set(indices) <= set(self.allowed), "Outside eligible development rows")
        require(
            all(self.rows[i]["model_type"] in self.families for i in indices),
            "Reserved family",
        )
        return [self.decode(i) for i in indices]


@dataclass
class Inputs:
    rows: dict
    proof: dict
    freeze: dict
    splits: dict
    domains: list[str]

    def development(self) -> dict:
        ids = self.splits["full"]["dev"]
        reader = DevelopmentReader(
            self.rows, ids, self.freeze["protocol"]["development"], self._decode
        )
        return dict(zip(ids, reader.read(ids), strict=True))

    def _decode(self, i: int) -> dict:
        name = f"{i:03d}.json"
        receipt = json.loads(checked(STATE / name, self.proof["receipts"][name]))
        identity = receipt["identity"]
        require(
            all(
                identity[k] == self.rows[i][k]
                for k in (
                    "index",
                    "repo_id",
                    "revision_sha",
                    "weights_sha256",
                    "entry_sha256",
                )
            ),
            "Panel mismatch",
        )
        raw = checked(STATE / f"{i:03d}.npz", receipt["npz_sha256"])
        schema = self.freeze["protocol"]["schema"]["1" if i < 30 else "2"]
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            require(
                json.loads(str(archive["identity"])) == identity, "Archive mismatch"
            )
            row = {}
            for key, (shape, dtype) in schema.items():
                a = archive[key]
                require(
                    list(a.shape) == shape
                    and a.dtype == dtype
                    and np.isfinite(a).all(),
                    f"Invalid array {key}",
                )
                row[key] = a
        if i < 30:
            side = json.loads(
                checked(
                    STATE / "legacy_eligibility" / name,
                    self.proof["legacy_eligibility"][name],
                )
            )
            require(
                side["index"] == i and side["legacy_verified"], "Unverified legacy row"
            )
            for key in (
                "observation",
                "target",
                "relational",
                "greedy",
                "fixed",
                "replay",
            ):
                row[key + "_valid"] = np.asarray(side[key + "_valid"], dtype=bool)
        require(row["target_valid"].all(), "Ineligible target")
        return row


def metadata() -> Inputs:
    def load(folder, name):
        return json.loads(checked(folder / name, PINS[name]))

    proof = load(STATE, "complete_2b.json")
    freeze = load(PRIOR, "dev_2b_freeze_manifest.json")
    sealed = load(PRIOR, "joint_results.json")["cohorts"]
    texts = load(SRC, "open_texts.json")
    require(len(texts) == 8 and all(len(v) == 16 for v in texts.values()), "Text bank")
    protocol = freeze["protocol"]
    checked(SRC / "readout_hillclimb.py", PINS["readout_hillclimb.py"])
    for name, pin in protocol["analysis"].items():
        checked(PRIOR / name, pin)
    panel = json.loads(
        checked(
            HERE.with_name("probe_saturation") / "panel.json", protocol["panel_sha256"]
        )
    )
    rows = {r["index"]: r for r in panel["records"] if r["status"] == "accepted"}
    splits = {}
    for key, counts in COUNTS.items():
        scope = freeze["cohorts"][key]["open_support"]["verified_primary"]
        dev = scope["allowed_indices"]
        reserved = sealed[key]["open_support"]["verified_primary"]["allowed_indices"]
        reps = scope["representatives"]
        require((len(set(dev)), len(set(reps)), len(set(reserved))) == counts, "Counts")
        require(
            len(dev) == len(set(dev)) and len(reserved) == len(set(reserved)),
            "Duplicates",
        )
        require(set(dev).isdisjoint(sealed["full"]["reserved_indices"]), "Overlap")
        families = {rows[i]["model_type"] for i in dev}
        require(
            len(families) == 11 and families <= set(protocol["development"]), "Families"
        )
        require(
            all(rows[i]["model_type"] in protocol["lockbox"] for i in reserved), "Split"
        )
        parents = {}
        for i in sorted(dev):
            r = rows[i]
            first = parents.setdefault(r["parent_lineage_id"], i)
            require(rows[first]["model_type"] == r["model_type"], "Split parent")
        require(list(parents.values()) == reps, "Representative mismatch")
        splits[key] = {
            "dev": dev,
            "reserved": reserved,
            "representatives": reps,
            "strata": scope["strata"],
        }
    return Inputs(rows, proof, freeze, splits, list(texts))


def panel(records: dict, rows: dict, ids: list[int]) -> prior.Panel:
    features = [prior.features(records[i]) for i in ids]
    x = {k: np.stack([f[k] for f in features]).astype(float) for k in features[0]}
    y = prior.responses(np.stack([records[i]["target"] for i in ids]))
    return prior.Panel(ids, np.array([rows[i]["model_type"] for i in ids]), x, y)
