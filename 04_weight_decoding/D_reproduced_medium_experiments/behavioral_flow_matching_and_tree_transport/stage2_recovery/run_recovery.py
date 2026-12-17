"""Single-use recovery for a spent confirmation. Default to read-only inspection."""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from hashlib import sha256
from pathlib import Path

import modal

# Workers import this module from the mounted study. No driver paths in closures.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reporting
import score_frozen as frozen
from reporting import Record
from runtime import IMAGE, STATE, VOL

HERE = frozen.ROOT / "stage2_recovery"
BINDING = HERE / "recovery_binding.json"
SUMS = HERE / "SHA256SUMS_RECOVERY"
MANIFEST = "b7755e63c4c2b933edc0da9cc2ced770061b6b6639121b729eef0773179b2199"
ORIGINAL = "fd1ffaaa8345bcd8de61933dd2fb173ebcf72ef5982f997baf7ec40ffb66729b"
CHECKPOINT = "00f8c34f8bbacb695c3cd4a35ba66d958de51417d0be6c0f98e48900127808a3"
FIRST = "ac9fe860597e3e9d682b4bd016563c8d30797608381925b855d056efb027f1a5"
KEY = frozen.CLAIM + ":recovery"
LOCK = "stage2.recovery.lock"
REPORT = "heldout_report.md"
OUTPUTS = (*frozen.FILES, REPORT)
CLAIMS = modal.Dict.from_name(
    "muat-refinement-unseal-claims", environment_name="main", create_if_missing=False
)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def pins(files: list[Path]) -> dict[str, str]:
    return {str(p.relative_to(frozen.ROOT)): frozen.digest(p) for p in sorted(files)}


def binding_record() -> Record:
    study = [
        *frozen.sources(),
        *frozen.stage_files(),
        frozen.ROOT / "SHA256SUMS",
        frozen.SCORER / "SHA256SUMS_STAGE2",
    ]
    return {
        "study": pins(study),
        "dependencies": frozen.inventory(),
        "manifest": MANIFEST,
        "original_binding": ORIGINAL,
        "checkpoint": CHECKPOINT,
        "attempt1_record_sha256": FIRST,
        "recovery_claim": KEY,
        "recovery_lock": LOCK,
        "recovery": pins(
            [
                HERE / name
                for name in (
                    "README.md",
                    "attempt1_abort_ledger.json",
                    "run_recovery.py",
                    "test_recovery.py",
                )
            ]
        ),
    }


def checksums(binding: Record) -> str:
    files = {**binding["study"], **binding["recovery"], **pins([BINDING])}
    return "".join(f"{value}  {path}\n" for path, value in sorted(files.items()))


def verify(pin: str) -> Record:
    require(
        sys.version_info[:2] == (3, 12) and modal.__version__ == "1.7.0",
        "Runtime drift",
    )
    require(pin == frozen.digest(BINDING), "Recovery binding mismatch")
    manifest = frozen.verify(ORIGINAL)
    require(
        frozen.digest(frozen.RESULTS / "dev_freeze_manifest.json") == MANIFEST
        and manifest["checkpoint"] == CHECKPOINT,
        "Development drift",
    )
    binding = binding_record()
    require(
        frozen.read(BINDING) == binding and SUMS.read_text() == checksums(binding),
        "Recovery source drift",
    )
    return manifest


def authorize(human: str) -> None:
    prefix = "human:recovery:"
    require(human.startswith(prefix), "Recovery-specific human approval required")
    value = human.removeprefix(prefix)
    reference = uuid.UUID(value)
    require(
        str(reference) == value and reference.int != 0, "Invalid approval reference"
    )


def verify_attempt1_spent() -> None:
    path = STATE / "stage2.lock"
    require(
        path.is_file() and not path.is_symlink() and frozen.digest(path) == FIRST,
        "Attempt 1 lock mismatch",
    )
    require(
        sha(frozen.encode(CLAIMS.get(frozen.CLAIM))) == FIRST,
        "Attempt 1 claim mismatch",
    )


def empty() -> None:
    if os.path.lexists(STATE / "results") or list(frozen.RESULTS.glob("heldout_*")):
        raise FileExistsError("Prior or partial export")


def inspect_state(pin: str, volume: modal.Volume) -> tuple[Record, Record]:
    volume.reload()
    manifest = verify(pin)
    verify_attempt1_spent()
    if CLAIMS.contains(KEY) or os.path.lexists(STATE / LOCK):
        raise FileExistsError("Recovery already spent")
    empty()
    path = STATE / "development" / (CHECKPOINT + ".safetensors")
    require(frozen.digest(path) == CHECKPOINT, "Checkpoint drift")
    worker = modal.current_input_id() or ""
    frozen.check_input(worker)
    count = len(frozen.read(BINDING)["study"])
    return manifest, {
        "binding": pin,
        "manifest": MANIFEST,
        "original_binding": ORIGINAL,
        "checkpoint": CHECKPOINT,
        "input": worker,
        "study_files": count,
        "verified_pins": count + 3,
        "attempt1_claim": 1,
        "attempt1_lock": 1,
        "recovery_claims": 0,
        "recovery_locks": 0,
        "outputs": 0,
    }


def reservation(pin: str, human: str, worker: str) -> Record:
    authorize(human)
    frozen.check_input(worker)
    return {
        "binding": pin,
        "authorization": human,
        "authorization_sha256": sha(human),
        "claim": KEY,
        "input": worker,
        "attempt1_record_sha256": FIRST,
    }


def verify_recovery_lock(record: Record) -> None:
    path = STATE / LOCK
    require(
        not path.is_symlink()
        and path.read_bytes() == frozen.encode(record).encode()
        and CLAIMS.get(KEY) == record,
        "Recovery lock or claim mismatch",
    )
    verify_attempt1_spent()


def guard(record: Record) -> None:
    require(
        record
        == reservation(
            frozen.digest(BINDING),
            record["authorization"],
            modal.current_input_id() or "",
        ),
        "Recovery owner mismatch",
    )
    verify_recovery_lock(record)
    empty()


def reserve(pin: str, human: str) -> tuple[Record, Record]:
    authorize(human)
    manifest, status = inspect_state(pin, VOL)
    previous = frozen.read(STATE / "stage2.lock")["authorization"]
    require(
        human.replace("human:recovery:", "human:", 1) != previous,
        "Attempt 1 approval cannot be reused",
    )
    record = reservation(pin, human, status["input"])
    if CLAIMS.put(KEY, record, skip_if_exists=True) is not True:
        raise FileExistsError("Recovery reservation lost")
    with (STATE / LOCK).open("x") as stream:
        stream.write(frozen.encode(record))
    VOL.commit()
    VOL.reload()
    guard(record)
    return manifest, record


def score(state: Path, manifest: Record, record: Record) -> Record:
    """Keep the original computation verbatim after the recovery lease check."""
    guard(record)
    import random

    import torch
    from evaluation import compare
    from fitting import Diffusion
    from panels import fingerprints, opened, tokens
    from safetensors.torch import load_file
    from weight_decoding.behavioral_flow_transport import Velocity
    from weight_decoding.decoder_bakeoff_contract import (
        BakeoffSplitManifest,
        SplitRecord,
    )

    if (
        str(torch.__version__) != manifest["torch"]
        or torch.cuda.get_device_name() != "NVIDIA L4"
    ):
        raise ValueError("Unexpected runtime")
    banks = opened()
    # Independent synthetic record and inventory prompts. Reject overlap before
    # scoring, including collisions after coarse tokenization.
    rng = random.Random(91831)
    for key in ("X_heldout", "G_heldout"):
        group: list[str] = []
        banned = {
            gram
            for bank in fingerprints(banks).values()
            for item in bank
            for gram in item.ngrams
        }
        for _ in range(4096):
            code = rng.randrange(10**8)
            count = rng.randrange(1, 4096)
            text = (
                f"Record {code} has {count} units. Add {code % 23} units."
                if key == "X_heldout"
                else f"Parcel {code} weighs {count} grams."
            )
            if text in group or banned & SplitRecord.from_text(key, text).ngrams:
                continue
            try:
                tokens({**banks, key: (*group, text)}, "cpu")
            except ValueError:
                continue
            group.append(text)
            if len(group) == 32:
                break
        if len(group) != 32:
            raise ValueError("Insufficient disjoint prompts")
        banks[key] = tuple(group)
    splits = BakeoffSplitManifest(**fingerprints(banks))
    path = state / "development" / (manifest["checkpoint"] + ".safetensors")
    weights = load_file(str(path), device="cuda")
    field = Velocity().cuda()
    diffusion = Diffusion().cuda()
    for prefix, model in (("flow.", field), ("diff.", diffusion)):
        model.load_state_dict(
            {
                k.removeprefix(prefix): v
                for k, v in weights.items()
                if k.startswith(prefix)
            },
            strict=True,
        )
    return compare(
        field.eval(),
        diffusion.eval(),
        weights["prior"],
        tokens(banks, "cuda"),
        91832,
        ("G_heldout_unseen", (1, 0)),
        splits,
    )


def json_canonicalize(payload: Record) -> Record:
    paired: Record = json.loads(json.dumps(payload, allow_nan=False))
    return paired


def report(summary: Record) -> str:
    lines = [
        "# Held-out recovery",
        "",
        "All arms, including failed controls, appear in the paired vectors and summary.",
        "",
        "| Setting | Passing schedules | Tree beats both controls |",
        "| --- | --- | --- |",
    ]
    for setting, item in sorted(summary.items()):
        passed = ", ".join(item["passed"]) or "None"
        wins = "Yes" if item["tree_wins_counts"] else "No"
        lines.append(f"| {setting} | {passed} | {wins} |")
    return "\n".join(lines) + "\n"


def export_record(record: Record, markdown: str) -> Record:
    # The original verifier recognizes only the original schema. Preserve the
    # complete new lease alongside its compatibility fields, including the prefix.
    reference = record["authorization"].removeprefix("human:recovery:")
    human = "human:" + reference
    return {
        "binding": ORIGINAL,
        "claim": frozen.CLAIM,
        "input": record["input"],
        "authorization": human,
        "authorization_sha256": sha(human),
        "recovery": record,
        "report_sha256": sha(markdown),
    }


def render(payload: Record, record: Record) -> dict[str, str]:
    paired = json_canonicalize(payload)
    summary = reporting.summarize(paired, True)
    markdown = report(summary)
    vectors, table, receipt = frozen.FILES
    data = {vectors: frozen.encode(paired), table: frozen.encode(summary)}
    data[receipt] = frozen.encode(frozen.receipt(export_record(record, markdown), data))
    return {**data, REPORT: markdown}


def validate_export(folder: Path, record: Record) -> dict[str, str]:
    frozen.replay(folder, ORIGINAL)
    data = {key: (folder / key).read_bytes().decode() for key in OUTPUTS}
    require(
        data == render(json.loads(data[frozen.FILES[0]]), record),
        "Recovery receipt or report drift",
    )
    return data


def write_new(folder: Path, data: dict[str, str]) -> None:
    require(set(data) == set(OUTPUTS), "Incomplete export")
    for key in OUTPUTS:
        with (folder / key).open("x") as stream:
            stream.write(data[key])


def evaluate(pin: str, human: str) -> dict[str, str]:
    manifest, record = reserve(pin, human)
    data = render(score(STATE, manifest, record), record)
    guard(record)
    folder = STATE / "results"
    folder.mkdir()
    write_new(folder, data)
    VOL.commit()
    VOL.reload()
    verify_recovery_lock(record)
    require(
        all((folder / k).read_bytes() == body.encode() for k, body in data.items()),
        "Committed output mismatch",
    )
    return {k: sha(body) for k, body in data.items()}


def read_export(pin: str, human: str, volume: modal.Volume) -> dict[str, str]:
    authorize(human)
    volume.reload()
    verify(pin)
    record = reservation(pin, human, frozen.read(STATE / LOCK)["input"])
    verify_recovery_lock(record)
    folder = STATE / "results"
    require({p.name for p in folder.iterdir()} == set(OUTPUTS), "Unexpected export set")
    return validate_export(folder, record)


cpu = modal.App("behavioral-flow-recovery-check")
scoring = modal.App("behavioral-flow-recovery-score")
READ_ONLY = VOL.with_mount_options(read_only=True)


@cpu.function(
    image=IMAGE,
    volumes={"/vol": READ_ONLY},
    cpu=1,
    retries=0,
    serialized=True,
    single_use_containers=True,
)
def recovery_preflight(pin: str) -> Record:
    from importlib import import_module

    worker = import_module("stage2_recovery.run_recovery")
    status: Record = worker.inspect_state(pin, worker.READ_ONLY)[1]
    return status


@scoring.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    gpu="L4",
    retries=0,
    serialized=True,
    single_use_containers=True,
    timeout=900,
)
def recovery_evaluate(pin: str, human: str) -> dict[str, str]:
    from importlib import import_module

    worker = import_module("stage2_recovery.run_recovery")
    hashes: dict[str, str] = worker.evaluate(pin, human)
    return hashes


@cpu.function(
    image=IMAGE,
    volumes={"/vol": READ_ONLY},
    cpu=1,
    retries=0,
    serialized=True,
    single_use_containers=True,
)
def recovery_export_reader(pin: str, human: str) -> dict[str, str]:
    from importlib import import_module

    worker = import_module("stage2_recovery.run_recovery")
    data: dict[str, str] = worker.read_export(pin, human, worker.READ_ONLY)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("action", choices=("preflight", "confirm", "export"))
    parser.add_argument("--binding", required=True)
    parser.add_argument("--human-authorization", default="")
    args = parser.parse_args()
    pin, human = args.binding, args.human_authorization
    verify(pin)
    require(not list(frozen.RESULTS.glob("heldout_*")), "Already exported")
    if args.action == "preflight":
        with cpu.run(environment_name="main"):
            call = recovery_preflight.spawn(pin)
            print(call.object_id, flush=True)
            print(json.dumps(call.get(), sort_keys=True))
        return
    authorize(human)
    expected = None
    if args.action == "confirm":
        with scoring.run(environment_name="main"):
            operation = recovery_evaluate.spawn(pin, human)
            print(operation.object_id, flush=True)
            expected = operation.get()
    with cpu.run(environment_name="main"):
        data = recovery_export_reader.remote(pin, human)
    require(
        expected is None or expected == {k: sha(v) for k, v in data.items()},
        "Export transfer mismatch",
    )
    record = reservation(
        pin, human, json.loads(data[frozen.FILES[2]])["record"]["input"]
    )
    write_new(frozen.RESULTS, data)
    validate_export(frozen.RESULTS, record)


if __name__ == "__main__":
    main()
