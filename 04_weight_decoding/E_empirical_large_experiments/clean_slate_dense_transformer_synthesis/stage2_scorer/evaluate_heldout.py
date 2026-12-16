"""Mounted training and single-use confirmation workers."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import modal

APP = modal.App("muat-behavioral-refinement")
VOL = modal.Volume.from_name("muat-refinement-vol", create_if_missing=False)
ROOT = Path("/vol/refinement_state/clean_slate_dense_transformer_synthesis")
BASE = "39ad1ec00e60771b076131d3744825f8b55b00c4"
PACKAGES = (
    "02_behavioral_fingerprinting/behavioral-fingerprinting",
    "03_behavioral_algebra/behavioral-algebra",
    "04_weight_decoding/weight-decoding",
)
IMAGE = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git")
    .uv_pip_install(
        "torch==2.8.0",
        "transformers==4.57.6",
        "scipy",
        "safetensors",
        "numpy",
        "setuptools>=68",
    )
)
IMAGE = IMAGE.uv_pip_install("pyarrow==26.0.1")
SECRETS = [
    modal.Secret.from_name("zeno-github-pat"),
    modal.Secret.from_name("zeno-hf-token"),
]


def prepare(files: dict[str, str]) -> None:
    import json

    env = dict(
        os.environ,
        GIT_CONFIG_COUNT="1",
        GIT_CONFIG_KEY_0="credential.helper",
        GIT_CONFIG_VALUE_0='!f() { echo username=x-access-token; echo "password=$GITHUB_TOKEN"; }; f',
    )

    def git(*args: str) -> None:
        subprocess.run(["git", *args], check=True, env=env)

    git("init", "-q")
    git("remote", "add", "origin", "https://github.com/maximus-powers/muat.git")
    git("sparse-checkout", "set", *PACKAGES)
    git("fetch", "-q", "--filter=blob:none", "--depth=1", "origin", BASE)
    git("checkout", "-q", "FETCH_HEAD")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--no-deps",
            "--no-build-isolation",
            *[x for p in PACKAGES for x in ("-e", p)],
        ],
        check=True,
    )
    for name, data in files.items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(name)
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(data)
    print(json.dumps({"source": BASE, "worker": modal.current_input_id()}), flush=True)


@APP.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    secrets=SECRETS,
    gpu="L40S",
    timeout=5400,
    retries=0,
    single_use_containers=True,
    serialized=True,
    memory=49152,
)
def develop(job: str, files: dict[str, str]) -> str:
    VOL.reload()
    prepare(files)
    subprocess.run([sys.executable, "-u", "develop.py", job], check=True)
    VOL.commit()
    return job


def scratch_path(tag: str) -> Path:
    if len(tag) != 32 or any(c not in "0123456789abcdef" for c in tag):
        raise ValueError(tag)
    return ROOT / ("scratch_" + tag)


@APP.function(
    volumes={"/vol": VOL}, retries=0, serialized=True, single_use_containers=True
)
def scratch_writer(tag: str, remove: bool) -> dict[str, str]:
    VOL.reload()
    path = scratch_path(tag)
    path.parent.mkdir(exist_ok=True, parents=True)
    if remove:
        path.unlink()
    else:
        with path.open("x") as f:
            f.write(tag)
    VOL.commit()
    return {
        "action": "remove" if remove else "create",
        "commit": "ok",
        "container": os.environ["MODAL_TASK_ID"],
    }


@APP.function(
    volumes={"/vol": VOL}, retries=0, serialized=True, single_use_containers=True
)
def fresh_reader(tag: str = "") -> dict[str, str]:
    VOL.reload()
    if not tag:
        out = {p.name: p.read_text() for p in (ROOT / "results").glob("heldout_*")}
        if set(out) != {
            "heldout_paired_vectors.json",
            "heldout_summary.json",
            "heldout_receipt.json",
            "heldout_report.md",
        }:
            raise FileNotFoundError("incomplete export")
        return out
    path = scratch_path(tag)
    return {
        "reload": "ok",
        "container": os.environ["MODAL_TASK_ID"],
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
        if path.exists()
        else "absent",
    }


@APP.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    secrets=SECRETS,
    gpu="L40S",
    timeout=10800,
    retries=0,
    single_use_containers=True,
    serialized=True,
    memory=49152,
)
def evaluate_heldout(
    files: dict[str, str], human_authorization: str, approved_binding: str
) -> dict[str, str]:
    import json
    import uuid

    VOL.reload()
    lock = ROOT.parent / "unseal_claims" / (ROOT.name + ".lock")
    if (
        lock.exists()
        or any((ROOT / "results").glob("heldout_*"))
        or any(k.startswith("results/heldout_") for k in files)
    ):
        raise PermissionError("consumed or unauthorized")
    authorize(
        human_authorization,
        approved_binding,
        files["stage2_scorer/scorer_binding.json"],
    )
    prepare(files)
    subprocess.run([sys.executable, "-S", "score_frozen.py"], check=True)
    subprocess.run(
        [sys.executable, "confirm.py"],
        env=dict(os.environ, CONFIRM_ACTION="preflight"),
        check=True,
    )
    record = {
        "human_authorization": human_authorization,
        "binding": approved_binding,
        "attempt": uuid.uuid4().hex,
        "container": os.environ["MODAL_TASK_ID"],
    }
    claims = modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=False
    )
    if not claims.put(
        "clean_slate_dense_transformer_synthesis:stage2_v1", record, skip_if_exists=True
    ):
        raise FileExistsError("consumed")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("x") as stream:
        json.dump(record, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    VOL.commit()
    VOL.reload()
    if json.loads(lock.read_text()) != record:
        raise RuntimeError("lock not durable")
    subprocess.run(
        [sys.executable, "confirm.py"],
        check=True,
        env=dict(os.environ, CONFIRM_ACTION=record["attempt"]),
    )
    subprocess.run(
        [sys.executable, "-S", "score_frozen.py", "replay", "--verify"], check=True
    )
    out = {p.name: p.read_text() for p in Path("results").glob("heldout_*")}
    if len(out) != 4:
        raise RuntimeError("incomplete export")
    (ROOT / "results").mkdir(exist_ok=True)
    for name, text in out.items():
        with (ROOT / "results" / name).open("x") as f:
            f.write(text)
    VOL.commit()
    return out


def authorize(human_authorization: str, approved_binding: str, content: str) -> None:
    import re

    if not re.fullmatch(
        r"^human:[A-Za-z0-9][A-Za-z0-9._:/-]{2,127}$", human_authorization
    ):
        raise PermissionError("explicit --human-authorization required")
    if approved_binding != hashlib.sha256(content.encode()).hexdigest():
        raise PermissionError("binding mismatch")


@APP.local_entrypoint()
def confirm(human_authorization: str, approved_binding_sha256: str) -> None:
    """Requires --human-authorization and --approved-binding-sha256."""
    root = Path(__file__).resolve().parents[1]
    files = {
        str(p.relative_to(root)): p.read_text()
        for glob in (
            "*.py",
            "README.md",
            "SHA256SUMS",
            "stage2_scorer/*.py",
            "stage2_scorer/*.json",
            "stage2_scorer/SHA256SUMS_STAGE2",
            "results/*.json",
            "results/*.md",
        )
        for p in root.glob(glob)
    }
    authorize(
        human_authorization,
        approved_binding_sha256,
        files["stage2_scorer/scorer_binding.json"],
    )
    if any(k.startswith("results/heldout_") for k in files):
        raise FileExistsError("scored")
    out = evaluate_heldout.remote(files, human_authorization, approved_binding_sha256)
    committed = fresh_reader.remote("")
    if committed != out:
        raise RuntimeError("committed exports differ")
    for name, data in committed.items():
        with (root / "results" / name).open("x") as stream:
            stream.write(data)
    subprocess.run(
        [sys.executable, "-S", "score_frozen.py", "replay", "--verify"],
        cwd=root,
        check=True,
    )
