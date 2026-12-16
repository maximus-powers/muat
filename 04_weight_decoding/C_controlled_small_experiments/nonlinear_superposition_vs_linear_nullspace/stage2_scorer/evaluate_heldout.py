"""Single-use CPU scoring. All teacher construction follows a durable claim."""

import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score_frozen import (  # noqa: E402
    OUTPUTS,
    RESULTS,
    ROOT,
    STAGE,
    Row,
    digest,
    encoded,
    read,
    report,
    require,
    summarize,
    verify,
)

PROJECT = Path("/Users/max/muat")
NAME = "nonlinear_superposition_vs_linear_nullspace"
STATE_ROOT = PROJECT / ".local_agent_state/refinement_state"
LOCK = STATE_ROOT / "unseal_claims" / (NAME + ".lock")
BINDING = STAGE / "scorer_binding.json"
MIN_FREE = 16_106_127_360


def runtime(manifest: Row) -> Row:
    import torch
    from weight_decoding import gsvd_subspaces  # type: ignore[import-untyped]
    from development import STATE

    require(STATE == STATE_ROOT / NAME / "fit.pt", "Unexpected fitted state")
    require(digest(STATE) == manifest["state_sha256"], "Fitted state mismatch")
    require(
        manifest["runtime"]
        == dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            gsvd_sha256=digest(Path(gsvd_subspaces.__file__)),
        ),
        "Runtime mismatch",
    )
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    state: Row = torch.load(STATE, map_location="cpu", weights_only=True)
    return state


def claim(binding: str, authorization: str) -> Row:
    record = dict(
        binding_sha256=binding,
        authorization_sha256=hashlib.sha256(authorization.encode()).hexdigest(),
        retries=0,
    )
    fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as file:
        file.write(encoded(record))
        file.flush()
        os.fsync(file.fileno())
    directory = os.open(LOCK.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return record


def score(manifest: Row, state: Row) -> list[Row]:
    from blocks import cohort
    from measurement import measure

    data = cohort(manifest["heldout_start"], 4, state["retained"])
    return measure(data, state, manifest["linear_choice"])


def emit(name: str, content: str) -> None:
    with (RESULTS / name).open("x") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--claim-binding-sha256", required=True)
    parser.add_argument("--human-authorization", required=True)
    args = parser.parse_args(argv)
    auth = args.human_authorization
    require(
        auth.startswith("human:") and bool(auth[6:].strip()),
        "Human authorization required",
    )
    binding = args.claim_binding_sha256
    require(binding == digest(BINDING), "Incorrect binding digest")
    manifest = verify()
    config = read(BINDING)
    require(
        config["lock"] == str(LOCK) and config["retries"] == 0, "Claim policy mismatch"
    )
    require(
        ROOT == PROJECT / "04_weight_decoding/C_controlled_small_experiments" / NAME,
        "Unexpected workspace",
    )
    require(shutil.disk_usage(PROJECT).free >= MIN_FREE, "Insufficient disk")
    require(not any(RESULTS.glob("heldout_*")), "Prior results exist")
    state = runtime(manifest)
    receipt = claim(binding, auth)
    rows = score(manifest, state)
    summary = summarize(rows, manifest["linear_choice"], True)
    emit(OUTPUTS[0], encoded(rows))
    emit(OUTPUTS[1], encoded(summary))
    emit(OUTPUTS[2], report(summary, True))
    receipt.update(
        outputs={name: digest(RESULTS / name) for name in OUTPUTS},
        state_sha256=manifest["state_sha256"],
    )
    emit("heldout_receipt.json", encoded(receipt))


if __name__ == "__main__":
    main()
