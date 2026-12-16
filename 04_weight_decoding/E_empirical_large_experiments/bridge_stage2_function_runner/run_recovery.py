"""Mounted, single-use recovery for the frozen bridge study."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol

import modal

HERE = Path(__file__).resolve().parent
STUDY = "orthogonal_1b_8b_bridge_gate"
ROOT = HERE.parent / STUDY
BINDING = HERE / "recovery_binding.json"
ORIGINAL = "56d2ca8bbf525fb6c732b30bd6a06fdbfe6480430777efc1ac0257e0949b5c57"
VOLUME_ID = "vo-ZAdu4iGhzULMl2hMn1InkG"
BASE = Path("/vol/refinement_state")
PROBES = BASE / "_scratch_commit_probes"
EXPORT = BASE / STUDY / "heldout_exports"
KEY = STUDY + ":post_commit_bug_recovery_v1"
OUTPUTS = (
    "heldout_paired_vectors.json",
    "heldout_summary.json",
    "heldout_recovery_receipt.json",
)
SOURCES = ("__init__.py", "README.md", "run_recovery.py", "test_recovery_preflight.py")
Record = dict[str, Any]
Inventory = dict[str, tuple[int, str]]

app = modal.App("muat-behavioral-refinement")
proof_app = modal.App("muat-behavioral-refinement")
synthetic_app = modal.App("muat-behavioral-refinement")
VOL = modal.Volume.from_name(
    "muat-refinement-vol", environment_name="main", create_if_missing=False
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint(data: bytes) -> tuple[int, str]:
    return len(data), sha(data)


def sync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(path: Path, data: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    sync_dir(path.parent)


def mounted() -> str:
    VOL.hydrate()
    require(
        VOL.object_id == VOLUME_ID
        and Path("/vol").resolve(strict=True).name == VOLUME_ID,
        "Unexpected volume mount",
    )
    return os.environ["MODAL_TASK_ID"]


def with_sources(image: modal.Image, study: bool = False) -> modal.Image:
    if not modal.is_local():
        return image
    ignore = [
        "**/__pycache__/**",
        "**/*.pyc",
        "**/.pytest_cache/**",
        "**/.mypy_cache/**",
        "**/.ruff_cache/**",
    ]
    if study:
        image = image.add_local_dir(ROOT, "/root/" + STUDY, copy=True, ignore=ignore)
    return image.add_local_dir(HERE, "/root/" + HERE.name, copy=True, ignore=ignore)


light = with_sources(modal.Image.debian_slim(python_version="3.12"))


@proof_app.function(
    image=light,
    volumes={"/vol": VOL},
    retries=0,
    cpu=1,
    single_use_containers=True,
    timeout=3600,
    include_source=False,
)
def verify_committed_volume_files(
    expected: Inventory, writer: str
) -> tuple[str, dict[str, bytes]]:
    reader = mounted()
    require(reader != writer, "Reader reused writer")
    VOL.reload()
    paths = [Path(name) for name in expected]
    probe = (
        len(paths) == 1
        and paths[0].parent == PROBES
        and re.fullmatch(r"[0-9a-f]{32}\.json", paths[0].name)
    )
    require(
        bool(probe) or set(paths) == {EXPORT / name for name in OUTPUTS},
        "Unexpected read set",
    )
    result = {}
    for path in paths:
        size, digest = expected[str(path)]
        require(
            path.is_file() and not path.is_symlink() and path.stat().st_size == size,
            "Missing or truncated file",
        )
        data = path.read_bytes()
        require(fingerprint(data) == (size, digest), "Committed bytes differ")
        result[path.name] = data
    return reader, result


def commit_probe() -> str:
    writer = mounted()
    PROBES.mkdir(exist_ok=True)
    nonce = uuid.uuid4().hex
    path = PROBES / (nonce + ".json")
    data = (json.dumps({"probe": nonce}) + "\n").encode()
    save(path, data)
    try:
        VOL.commit()
        reader, files = verify_committed_volume_files.remote(
            {str(path): fingerprint(data)}, writer
        )
        require(files == {path.name: data}, "Probe mismatch")
    finally:
        path.unlink()
        sync_dir(PROBES)
        VOL.commit()
    return (
        f"volume={VOL.object_id} writer={writer} probe={path}\n"
        f"VOL.commit() OK reader={reader} VOL.reload() OK bytes={len(data)} sha256={sha(data)} exact_match=true\n"
        "Probe removed and VOL.commit() OK"
    )


@proof_app.function(
    image=light,
    volumes={"/vol": VOL},
    retries=0,
    cpu=1,
    single_use_containers=True,
    timeout=3600,
    include_source=False,
)
def prove_volume_commit_cpu() -> str:
    return commit_probe()


app.include(proof_app)


def verify_ast(source: Path = HERE / "run_recovery.py") -> None:
    frozen = ast.parse((ROOT / "stage2_scorer/evaluate_heldout.py").read_text())
    runner = ast.parse(source.read_text())

    def body(tree: ast.Module, name: str) -> list[ast.stmt]:
        (node,) = [
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name
        ]
        return node.body

    for original, target, start, end in (
        ("evaluate", "score", 89, 136),
        ("main", "export", 152, 159),
    ):
        expected = [s for s in body(frozen, original) if start <= s.lineno <= end]
        require(
            expected[0].lineno == start
            and expected[-1].end_lineno == end
            and list(map(ast.dump, expected))
            == list(map(ast.dump, body(runner, target))),
            f"Frozen {target} AST mismatch",
        )


def score(
    manifest: Record,
    panel: Any,
    c: Any,
    d: Any,
    capture: Callable[..., Any],
    torch: ModuleType,
    load_file: Callable[..., Any],
    snapshot_download: Callable[..., str],
) -> tuple[Record, list[Record]]:
    items = list(panel.load_split("heldout", allow_unsealed_heldout=True))
    if [[i.item_id, i.cluster_id] for i in items] != manifest["order"]:
        raise ValueError("Reserved order mismatch")
    alphas = manifest["alphas"]
    pairs = [capture(c.source(n), items, alphas[n]) for n in c.NAMES]
    x = torch.stack([v[0] for v in pairs], 1)
    features = torch.stack([v[1] for v in pairs]).mean(0)
    router = load_file(c.STATE / "router.safetensors")
    weights = router["weights"][d.assign(router, features)]
    pooled = d.mix(x, weights)
    merged, _ = capture(c.STATE / "merged", items, alphas[c.SMOL])
    params = manifest["flow"]
    flow = load_file(c.STATE / "flow.safetensors")
    g = d.assign(flow, pairs[d.LADDER[0]][1])
    cal = x[:, d.LADDER] / x.new_tensor(params["T"])[None, :, None]
    predictions = [
        d.forecast(cal, flow["enabled"][g], params["damping"], params["power"]),
        cal[:, 2],
        x[:, d.LADDER[2]],
    ]
    path = snapshot_download(
        c.BASE,
        revision=c.PINS["sealed"][c.BASE],
        cache_dir=c.STATE / "hf/hub",
        allow_patterns=[
            "config.json",
            "tokenizer.json",
            "model*.safetensors",
            "model.safetensors.index.json",
        ],
        max_workers=3,
    )
    endpoint, _ = capture(Path(path), items, alphas[c.NAMES[d.LADDER[2]]])
    y = d.labels(items)
    losses = torch.stack([d.kl(endpoint, v) for v in predictions], 1)
    nll = torch.stack([d.nll(v, y) for v in predictions], 1)
    return manifest, [
        dict(  # noqa: C408 - frozen scoring AST
            id=i.item_id,
            cluster=i.cluster_id,
            donors=(x[j].argmax(1) == y[j]).int().tolist(),
            router=int(pooled[j].argmax() == y[j]),
            merged=int(merged[j].argmax() == y[j]),
            kl=losses[j].tolist(),
            nll=nll[j].tolist(),
        )
        for j, i in enumerate(items)
    ]


def export(
    f: ModuleType,
    write: Callable[..., None],
    replay: Callable[..., Record],
    m: Record,
    rows: list[Record],
    digest: str,
) -> None:
    write(f.VECTORS, rows)
    result = replay(rows, m["small"], m["order"])
    write(
        f.SUMMARY,
        dict(binding=digest, vectors=f.sha(f.VECTORS), count=len(rows), results=result),  # noqa: C408 - frozen export AST
    )
    f.offline()
    os.sync()


@dataclass(frozen=True)
class Layout:
    base: Path
    results: Path

    @property
    def first(self) -> Path:
        return self.base / "unseal_claims" / (STUDY + ".lock")

    @property
    def recovery(self) -> Path:
        return self.first.with_suffix(".recovery_v1.lock")

    @property
    def state(self) -> Path:
        return self.base / STUDY

    @property
    def durable(self) -> Path:
        return self.state / "heldout_exports"


LIVE = Layout(BASE, ROOT / "results")


class Ledger(Protocol):
    def contains(self, key: str) -> bool: ...
    def get(self, key: str) -> Any: ...
    def put(self, key: str, value: str, *, skip_if_exists: bool) -> bool: ...


def binding(digest: str, authorization: str) -> Record:
    raw = BINDING.read_bytes()
    require(
        bool(re.fullmatch("[0-9a-f]{64}", digest)) and sha(raw) == digest,
        "Recovery digest mismatch",
    )
    require(
        authorization.startswith("human:") and bool(authorization[6:].strip()),
        "Human authorization required",
    )
    b: Record = json.loads(raw)
    require(
        b["runner_file_sha256"] == {n: sha((HERE / n).read_bytes()) for n in SOURCES},
        "Runner drift",
    )
    for name, path in [
        ("manifest", "results/dev_freeze_manifest.json"),
        ("scorer_binding", "stage2_scorer/scorer_binding.json"),
        ("evaluate_heldout", "stage2_scorer/evaluate_heldout.py"),
    ]:
        require(
            sha((ROOT / path).read_bytes()) == b[f"original_{name}_sha256"],
            "Frozen input drift",
        )
    require(b["original_scorer_binding_sha256"] == ORIGINAL, "Wrong original binding")
    require(
        sha((ROOT / "stage2_scorer/SHA256SUMS_STAGE2").read_bytes())
        == b["stage2_sums_sha256"],
        "Scorer drift",
    )
    expected = {
        "app_name": "muat-behavioral-refinement",
        "environment_name": "main",
        "volume_name": "muat-refinement-vol",
        "volume_id": VOLUME_ID,
        "claims_dict_name": "muat-refinement-unseal-claims",
        "attempt1_dict_key": STUDY,
        "recovery_dict_key": KEY,
        "attempt1_lock_path": str(LIVE.first),
        "recovery_lock_path": str(LIVE.recovery),
        "durable_export_dir": str(EXPORT),
        "study_output_paths": ["results/" + n for n in OUTPUTS],
        "gpu": "L40S",
        "retries": 0,
        "max_inputs": 1,
        "max_containers": 1,
        "timeout": 3600,
        "runtime": json.loads((ROOT / "results/dev_freeze_manifest.json").read_bytes())[
            "versions"
        ],
    }
    require(b["modal_execution_contract"] == expected, "Execution contract drift")
    verify_ast()
    return b


def clean_results(results: Path) -> None:
    require(
        not any("heldout_" in p.name for p in results.iterdir()),
        "Existing study output",
    )


def pristine(layout: Layout) -> None:
    clean_results(layout.results)
    require(
        not layout.durable.is_symlink()
        and (not layout.durable.exists() or not any(layout.durable.iterdir())),
        "Existing durable output",
    )
    for _, dirs, files in os.walk(layout.state / "hf", onerror=raise_io):
        require(
            not any("Qwen2.5-7B" in name for name in dirs + files), "Base cache present"
        )


def raise_io(error: OSError) -> None:
    raise error


def pair(ledger: Ledger, key: str, path: Path, digest: str) -> None:
    require(
        ledger.get(key) == digest
        and path.is_file()
        and not path.is_symlink()
        and path.read_bytes() == (digest + "\n").encode(),
        f"Invalid claim {key}",
    )


def once(
    layout: Layout,
    ledger: Ledger,
    digest: str,
    commit: Callable[[], None],
    ready: Callable[[], None],
    run: Callable[[], Inventory],
) -> Inventory:
    from orthogonal_1b_8b_bridge_gate.stage2_scorer import evaluate_heldout as stage

    def reserve() -> bool:
        inserted = ledger.put(KEY, digest, skip_if_exists=True)
        require(inserted is True, "Reservation denied")
        return True

    def unspent() -> None:
        pair(ledger, STUDY, layout.first, ORIGINAL)
        require(
            ledger.contains(KEY) is False and not os.path.lexists(layout.recovery),
            "Recovery spent",
        )
        pristine(layout)

    unspent()
    ready()
    unspent()
    stage.claim(layout.recovery, digest, reserve, commit)
    pair(ledger, STUDY, layout.first, ORIGINAL)
    pair(ledger, KEY, layout.recovery, digest)
    pristine(layout)
    return run()


def verify_inventories(state: Path, manifest: Record) -> None:
    revisions = manifest["revisions"]["open"]
    require(len(revisions) == 11, "Wrong donor count")
    for model, revision in revisions.items():
        folder = (
            state
            / "hf/hub"
            / ("models--" + model.replace("/", "--"))
            / "snapshots"
            / revision
        )
        index = folder / "model.safetensors.index.json"
        shards = (
            set(json.loads(index.read_bytes())["weight_map"].values())
            if index.is_file()
            else {"model.safetensors"}
        )
        require(bool(shards), "Empty checkpoint index")
        for name in ("config.json", "tokenizer.json", *shards):
            path = folder / name
            require(
                path.is_file() and path.stat().st_size > 0,
                f"Incomplete donor {model}/{name}",
            )


def ready(manifest: Record, contract: Record) -> None:
    import torch
    from huggingface_hub import HfApi

    # isort: split
    from orthogonal_1b_8b_bridge_gate import content as c
    from orthogonal_1b_8b_bridge_gate import score_frozen as f

    require(
        f.ROOT == ROOT and f.STATE == LIVE.state and f.LOCK == LIVE.first, "Wrong study"
    )
    require(
        len(f.files(ROOT)) == 25
        and len(f.files(f.SCORER)) == 5
        and len(manifest["artifacts"]) == 30,
        "Freeze count",
    )
    f.artifacts(manifest)
    verify_inventories(f.STATE, manifest)
    require(manifest["versions"] == contract["runtime"], "Runtime contract mismatch")
    for name, expected in manifest["versions"].items():
        require(version(name).split("+")[0] == expected, f"Runtime mismatch for {name}")
    require(
        torch.cuda.is_available() and "L40S" in torch.cuda.get_device_name(0),
        "Expected L40S",
    )
    for directory in (
        LIVE.results,
        LIVE.first.parent,
        LIVE.durable if LIVE.durable.exists() else LIVE.state,
    ):
        require(os.access(directory, os.W_OK | os.X_OK), f"Cannot write {directory}")
    revision = c.PINS["sealed"][c.BASE]
    require(
        HfApi().model_info(c.BASE, revision=revision).sha == revision,
        "Endpoint revision unavailable",
    )
    VOL.reload()


def now() -> str:
    return datetime.now(UTC).isoformat()


def persist(layout: Layout, receipt: Record, commit: Callable[[], None]) -> Inventory:
    from orthogonal_1b_8b_bridge_gate.stage2_scorer import evaluate_heldout as stage

    files = {n: (layout.results / n).read_bytes() for n in OUTPUTS[:2]}
    receipt["output_sha256"] = {n: sha(data) for n, data in files.items()}
    receipt["scored_at"] = now()
    stage.write(layout.results / OUTPUTS[2], receipt)
    files[OUTPUTS[2]] = (layout.results / OUTPUTS[2]).read_bytes()
    layout.durable.mkdir(exist_ok=True)
    sync_dir(layout.state)
    for name, data in files.items():
        save(layout.durable / name, data)
    commit()
    return {str(layout.durable / n): fingerprint(data) for n, data in files.items()}


def materialize(
    root: Path, expected: Inventory, files: dict[str, bytes], digest: str
) -> None:
    from orthogonal_1b_8b_bridge_gate import score_frozen as f

    require(
        set(files) == set(OUTPUTS)
        and expected == {str(EXPORT / n): fingerprint(v) for n, v in files.items()},
        "Export mismatch",
    )
    receipt = json.loads(files[OUTPUTS[2]])
    require(
        receipt["original_scorer_binding_sha256"] == ORIGINAL
        and receipt["recovery_binding_sha256"] == digest
        and receipt["output_sha256"] == {n: sha(files[n]) for n in OUTPUTS[:2]},
        "Receipt mismatch",
    )
    clean_results(root / "results")
    for name, data in files.items():
        save(root / "results" / name, data)
    f.check()
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        copy = Path(tmp) / STUDY
        shutil.copytree(
            root, copy, ignore=shutil.ignore_patterns(".git", "__pycache__", ".*_cache")
        )
        subprocess.run(
            [sys.executable, "-S", "score_frozen.py", "replay", "--verify"],
            cwd=copy,
            check=True,
        )


def worker_image() -> modal.Image:
    image = modal.Image.debian_slim(python_version="3.12")
    if not modal.is_local():
        return image
    image = image.pip_install(
        "modal==1.7.0",
        "torch==2.8.0",
        "transformers==4.57.3",
        "safetensors==0.8.0",
        "tokenizers==0.22.2",
        "huggingface-hub==0.36.2",
        "accelerate==1.16.0",
        "einops",
        "packaging",
        "ninja",
    )
    for repo, package, release in [
        ("Dao-AILab/causal-conv1d", "causal_conv1d", "1.7.0"),
        ("state-spaces/mamba", "mamba_ssm", "2.3.2.post1"),
    ]:
        wheel = (
            f"{package}-{release}+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
        )
        image = image.run_commands(
            f"pip install --no-deps https://github.com/{repo}/releases/download/v{release}/{wheel}"
        )
    for folder in (
        "02_behavioral_fingerprinting/behavioral-fingerprinting",
        "03_behavioral_algebra/behavioral-algebra",
        "04_weight_decoding/weight-decoding",
    ):
        dest = "/opt/" + folder.split("/")[1]
        image = image.add_local_dir(
            HERE.parent.parent.parent / folder,
            dest,
            copy=True,
            ignore=["**/__pycache__/**", "**/*.egg-info/**", "**/.*"],
        ).run_commands(f"pip install --no-deps {dest}")
    return with_sources(image.env({"HF_HOME": str(LIVE.state / "hf")}), study=True)


@app.function(
    image=worker_image(),
    volumes={"/vol": VOL},
    gpu="L40S",
    retries=0,
    single_use_containers=True,
    max_containers=1,
    timeout=3600,
    include_source=False,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def execute(digest: str, authorization: str) -> tuple[str, Inventory]:
    started = now()
    b = binding(digest, authorization)
    contract = b["modal_execution_contract"]
    writer = mounted()
    require(contract["volume_id"] == VOL.object_id, "Volume drift")
    print(commit_probe())
    VOL.reload()
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    # isort: split
    from orthogonal_1b_8b_bridge_gate import content, decisions, panel
    from orthogonal_1b_8b_bridge_gate import score_frozen as f
    from orthogonal_1b_8b_bridge_gate.paired import replay
    from orthogonal_1b_8b_bridge_gate.stage2_scorer import evaluate_heldout as stage

    manifest = f.check()
    ledger = modal.Dict.from_name(
        "muat-refinement-unseal-claims",
        environment_name="main",
        create_if_missing=False,
    )
    receipt = {
        "original_scorer_binding_sha256": ORIGINAL,
        "recovery_binding_sha256": digest,
        "attempt1_abort_record": b["attempt1_abort_record"],
        "human_authorization": authorization,
        "function_call_id": modal.current_function_call_id(),
        "container_id": writer,
        "started_at": started,
    }
    require(bool(receipt["function_call_id"]), "Missing Function call ID")

    def run() -> Inventory:
        receipt["claimed_at"] = now()
        m, rows = score(
            manifest,
            panel,
            content,
            decisions,
            stage.capture,
            torch,
            load_file,
            snapshot_download,
        )
        export(f, stage.write, replay, m, rows, ORIGINAL)
        return persist(LIVE, receipt, VOL.commit)

    return writer, once(
        LIVE, ledger, digest, VOL.commit, lambda: ready(manifest, contract), run
    )


synthetic_image = with_sources(
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0+cpu", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("transformers==4.57.3", "safetensors==0.8.0", "pytest"),
    study=True,
)


@synthetic_app.function(
    image=synthetic_image,
    cpu=4,
    retries=0,
    single_use_containers=True,
    timeout=3600,
    include_source=False,
    block_network=True,
)
def synthetic_cpu() -> str:
    return subprocess.check_output(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-s",
            str(HERE / "test_recovery_preflight.py"),
        ],
        cwd=HERE.parent,
        text=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--prove-volume-commit-cpu", action="store_true")
    parser.add_argument("--synthetic-cpu", action="store_true")
    sub = parser.add_subparsers(dest="mode")
    launch = sub.add_parser("execute", allow_abbrev=False)
    launch.add_argument("--recovery-binding-sha256", required=True)
    launch.add_argument("--human-authorization", required=True)
    args = parser.parse_args()
    if (
        sum((args.prove_volume_commit_cpu, args.synthetic_cpu, args.mode == "execute"))
        != 1
    ):
        parser.error("Choose one mode")
    if args.prove_volume_commit_cpu:
        with proof_app.run(environment_name="main"):
            print(prove_volume_commit_cpu.remote())
    elif args.synthetic_cpu:
        with synthetic_app.run(environment_name="main"):
            print(synthetic_cpu.remote(), end="")
    else:
        digest = args.recovery_binding_sha256
        binding(digest, args.human_authorization)
        require(
            (HERE.parent.parent.parent / "02_behavioral_fingerprinting").is_dir(),
            "Full checkout required",
        )
        clean_results(LIVE.results)
        with app.run(environment_name="main"):
            writer, expected = execute.remote(digest, args.human_authorization)
            _, files = verify_committed_volume_files.remote(expected, writer)
        materialize(ROOT, expected, files, digest)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent))
    from bridge_stage2_function_runner import run_recovery  # noqa: PLW0406 - canonical Modal import path

    run_recovery.main()
