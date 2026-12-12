"""Modal driver for Flagship 1 Stage-1C: T2L representation swap + generalist.

Every mode reserves worst-case spend in the central locked billing registry
(`ProjectBillingGuard`, study `flagship1_stage1c_t2l_generalist`) before any
container starts, and finalizes it afterwards (a failure retains the full
reservation). Every non-generator Modal function pins `retries=0` (Modal
rejects `retries` on generators and never retries them), and every
function sets hard `(x, x)` CPU and memory limits. Coding answers are
graded only by a disposable judge with `block_network=True, secrets=[],
volumes={}` reached through 64 KiB `remote_gen` slices and inline-LZMA or
Queue-LZMA transport.

Modes:
1. `cpu-preflight` (default, $0 GPU): ruff (blocking `E9,F,I,B,UP,SIM`,
   advisory default rules), `py_compile`, `pytest -q -W error::RuntimeWarning`
   on the Stage-1C test file, Markdown hygiene, AST self-verification,
   LiveCodeBench dual-interface canaries in-container and through the isolated
   judge, and the CPU synthetic smokes for both experiments.
2. `exp1-qwen1p5b-gpu --confirm-astra-stage1c-exp1-approved` (1 x L4).
3. `exp2-qwen1p5b-generalist-gpu --confirm-astra-stage1c-exp2-approved
   --exp2-phase {bank,shared,fold} [--exp2-fold k] --exp2-roster-json PATH
   --run-id ID` (1 x L4 per phase).
4. `exp1-mistral7b-lol-gpu --confirm-astra-stage1c-lol7b-approved
   --confirm-max-over-2b-gpu-approved` (1 x A100-80GB).

No mode uploads to the Hugging Face Hub and no mode runs a full evaluation
automatically; sealed downstream benchmarks open once, after freeze.
"""

from __future__ import annotations

import ast
import base64
import contextlib
import hashlib
import json
import lzma
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import zlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import modal

_THIS_FILE = Path(__file__).resolve()
REPO_ROOT = (
    _THIS_FILE.parents[2]
    if len(_THIS_FILE.parents) > 2 and (_THIS_FILE.parents[2] / "milestones").exists()
    else Path("/workspace/muat")
)
REMOTE_REPO_ROOT = Path("/workspace/muat")

STAGE1C_STUDY_ID = "flagship1_stage1c_t2l_generalist"
STAGE1C_APP_NAME = "muat-flagship1-stage1c-t2l-generalist"
STAGE1C_VOLUME_NAME = "muat-flagship1-stage1c"
STAGE1C_STUDY_SUBCAP_EXPECTED_USD = 18.0
MAX_AUTHORIZED_PROJECT_ENVELOPE_USD = 100.0

LIB_RELPATH = "model_zoo/muat_lib/flagship1_stage1c_t2l_generalist.py"
TEST_RELPATH = "model_zoo/muat_lib/tests/test_flagship1_stage1c_t2l_generalist.py"
DRIVER_RELPATH = "milestones/scripts/modal_flagship1_stage1c.py"
PREREG_RELPATH = "milestones/06_empirical_and_open_llms/FLAGSHIP1_STAGE1C_PREREG.md"
STAGE1C_PY_RELPATHS: tuple[str, ...] = (LIB_RELPATH, TEST_RELPATH, DRIVER_RELPATH)
STAGE1C_ALL_RELPATHS: tuple[str, ...] = (*STAGE1C_PY_RELPATHS, PREREG_RELPATH)
RESULTS_DIR_RELPATH = "milestones/06_empirical_and_open_llms/flagship1_stage1c"
PREFLIGHT_RECEIPT_NAME = "flagship1_stage1c_cpu_preflight_receipt.json"

STAGE1B_VOLUME_NAME = "muat-flagship1-hyper-decoder"
STAGE1B_INDEX_RELPATH = (
    "stage1b_runs/stage1b_v1_10_f168eb80_20261212T1551Z/fit_only/"
    "quarantine_fingerprints_only.json"
)
STAGE1B_MOUNT = "/stage1b_ro"

# Ruff gates: blocking rule families vs advisory default run.
RUFF_BLOCKING_SELECT = "E9,F,I,B,UP,SIM"
MIN_STAGE1C_TESTS = 35

# Hard (request, limit) resources and decorated timeouts per function.
PREFLIGHT_CPU = 8.0
PREFLIGHT_MEMORY_MB = 16384
PREFLIGHT_TIMEOUT_SEC = 1200
JUDGE_CPU = 2.0
JUDGE_MEMORY_MB = 4096
JUDGE_TIMEOUT_SEC = 1800
GPU_CPU = 4.0
GPU_MEMORY_MB = 32768
EXP1_TIMEOUT_SEC = 14400
EXP2_BANK_TIMEOUT_SEC = 10800
EXP2_SHARED_TIMEOUT_SEC = 5400
EXP2_FOLD_TIMEOUT_SEC = 7200
LOL_CPU = 8.0
LOL_MEMORY_MB = 65536
LOL_TIMEOUT_SEC = 7200
STARTUP_TIMEOUT_SEC = 900

# Conservative reservation rates (GPU + requested CPU + memory, rounded up).
PREFLIGHT_RATE_USD_PER_HR = 0.60
JUDGE_RATE_USD_PER_HR = 0.40
L4_RATE_USD_PER_HR = 1.30
A100_80GB_RATE_USD_PER_HR = 3.50
JUDGE_MAX_CALLS: dict[str, int] = {
    "cpu-preflight": 1,
    "exp1-qwen1p5b-gpu": 0,
    "exp2-bank": 0,
    "exp2-shared": 1,
    "exp2-fold": 2,
    "exp1-mistral7b-lol-gpu": 0,
}

WIRE_SLICE_BYTES = 65536
WIRE_INLINE_MAX_BYTES = 1_400_000
WIRE_QUEUE_PUT_GROUP = 16

FORBIDDEN_HF_HUB_UPLOAD_CALLS: frozenset[str] = frozenset(
    {
        "create_commit",
        "create_repo",
        "push_to_hub",
        "upload_file",
        "upload_folder",
        "upload_large_folder",
    }
)

# Experiment 1 (Super-NaturalInstructions bank on Qwen2.5-1.5B-Instruct).
SNI_DATASET_ID = "Muennighoff/natural-instructions"
SNI_SPLIT = "train"
EXP1_N_TASKS = 72
EXP1_N_VAL_TASKS = 8
EXP1_MIN_HELDOUT_TASKS = 12
EXP1_EXAMPLES_PER_TASK = 96
EXP1_N_DEV_EXAMPLES = 4
EXP1_N_SUPPORT_EXAMPLES = 8
EXP1_MAX_SCAN_ROWS = 3_000_000
EXP1_LORA_STEPS = 120
EXP1_LORA_LR = 5e-4
EXP1_LORA_BATCH = 8
EXP1_MAX_SEQ_LEN = 384
EXP1_DESC_MAX_TOKENS = 256
EXP1_TAP_LAYER_FRACTIONS: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
EXP1_HYPER_STEPS = 2000
EXP1_SEED = 20261212
EXP1_SEALED_ITEMS = 100
# Predeclared derivative links between SNI source groups (closure is applied
# before held-out groups are drawn, so a derived source leaves with its parent).
SNI_DERIVATIVE_LINKS: dict[str, tuple[str, ...]] = {
    "squad1.1": ("squad2.0", "adversarial", "adversarialqa"),
    "squad2.0": ("squad1.1",),
    "mnli": ("snli", "anli", "glue"),
    "snli": ("mnli", "esnli"),
    "glue": ("mnli", "superglue"),
    "superglue": ("glue",),
    "cosmosqa": ("socialiqa",),
    "mathqa": ("gsm8k", "math"),
    "arc": ("ai2", "openbookqa"),
}
# Sealed downstream benchmark descriptions handed to the frozen T2L decoder.
SEALED_BENCHMARK_DESCRIPTIONS: dict[str, str] = {
    "ARC-Challenge": (
        "Answer grade-school science multiple-choice questions. Choose the "
        "single correct option letter."
    ),
    "GSM8K": (
        "Solve grade-school math word problems step by step and give the "
        "final numeric answer."
    ),
}

# Experiment 2 (Qwen2.5-1.5B-Instruct generalist, 8 packs x 8 states).
EXP2_PHASES: tuple[str, ...] = ("bank", "shared", "fold")
EXP2_STATE_LORA_STEPS = 100
EXP2_STATE_LORA_LR = 3e-4
EXP2_STATE_ROWS = 2400
EXP2_PROBE_ITEMS_PER_PILLAR = 32
EXP2_TEST_ITEMS_PER_SUBBENCH = 32
EXP2_TAUS: tuple[float, ...] = (0.0, 0.1, 1.0)
EXP2_RIDGE_LAMBDA = 1e-3
EXP2_DECODER_RIDGE = 1e-2
EXP2_TIES_DENSITY = 0.2
EXP2_DARE_DROP_P = 0.9
EXP2_MERGE_LAMBDA = 1.0
EXP2_GEN_BATCH = 16

# Mistral-7B LoL adapted public trial.
LOL_AUTHOR = "Lots-of-LoRAs"
LOL_MAX_ADAPTERS = 64

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,63}$")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "accelerate==1.16.0",
        "datasets==5.2.0",
        "huggingface_hub==2.7.0",
        "langdetect==1.0.9",
        "numpy==2.5.5",
        "peft==0.22.0",
        "pillow==13.0.0",
        "pyarrow==26.0.1",
        "pytest==9.2.0",
        "pyyaml==6.0.4",
        "requests==2.34.2",
        "ruff==0.17.7",
        "safetensors==0.8.0",
        "scikit-learn==1.10.0",
        "scipy==1.18.1",
        "tensorboard==2.22.0",
        "timm==1.0.32",
        "torch==2.15.0",
        "torchvision==0.29.2",
        "transformers==5.27.1",
    )
    .add_local_dir(
        str(REPO_ROOT / "model_zoo"),
        remote_path="/workspace/muat/model_zoo",
        ignore=[
            "**/__pycache__",
            "**/*.pyc",
            "**/runs/**",
            "**/related_works/**/*.pdf",
        ],
    )
    .add_local_dir(
        str(REPO_ROOT / "milestones"),
        remote_path="/workspace/muat/milestones",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
)

app = modal.App(STAGE1C_APP_NAME, image=image)
stage1c_volume = modal.Volume.from_name(STAGE1C_VOLUME_NAME, create_if_missing=True)
stage1b_volume = modal.Volume.from_name(STAGE1B_VOLUME_NAME)
hf_secret = modal.Secret.from_name("zeno-hf-token")


# ---------------------------------------------------------------------------
# Pure helpers (no Modal runtime, no torch)
# ---------------------------------------------------------------------------


def _ensure_repo_on_path(root: Path) -> None:
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, allow_nan=False, indent=2, sort_keys=True) + "\n"


def compute_stage1c_code_digests(root: Path) -> dict[str, str]:
    """SHA-256 of the four Stage-1C files (library, tests, driver, prereg)."""
    out: dict[str, str] = {}
    for rel in STAGE1C_ALL_RELPATHS:
        out[rel] = hashlib.sha256((root / rel).read_bytes()).hexdigest()
    return out


def safe_run_id(run_id: str) -> str:
    """Validate a volume run id (no separators, no traversal)."""
    if not _RUN_ID_RE.fullmatch(run_id) or ".." in run_id:
        raise ValueError(f"Invalid run id {run_id!r}")
    return run_id


def resolve_volume_run_dir(run_id: str, *, create: bool) -> Path:
    """Symlink-safe `/vol/stage1c_runs/<run_id>` (fails on any redirection)."""
    base = Path("/vol").resolve(strict=True)
    if base != Path("/vol"):
        raise RuntimeError(f"/vol resolves elsewhere: {base}")
    runs = base / "stage1c_runs"
    if create:
        runs.mkdir(exist_ok=True)
    if runs.is_symlink() or runs.resolve(strict=True) != runs:
        raise RuntimeError("stage1c_runs is redirected")
    run_dir = runs / safe_run_id(run_id)
    if create:
        run_dir.mkdir(exist_ok=True)
    resolved = run_dir.resolve(strict=True)
    if run_dir.is_symlink() or resolved != run_dir:
        raise RuntimeError(f"Run dir resolved path mismatch: {resolved}")
    return run_dir


def resolve_child(run_dir: Path, rel: str) -> Path:
    """Child path that must stay inside `run_dir` after resolution."""
    if rel.startswith("/") or ".." in Path(rel).parts:
        raise ValueError(f"Unsafe relative path {rel!r}")
    child = run_dir / rel
    if child.exists() and child.resolve(strict=True) != child:
        raise RuntimeError(f"{rel} is a redirected path")
    return child


def write_json_atomic(path: Path, doc: Any) -> str:
    """Write canonical JSON atomically; return its SHA-256."""
    txt = _canonical_json(doc)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(txt, encoding="utf-8")
    os.replace(tmp, path)
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def slice_bytes(raw: bytes, size: int = WIRE_SLICE_BYTES) -> Iterator[bytes]:
    """Yield `raw` in fixed-size slices (the judge's 64 KiB stream)."""
    for pos in range(0, len(raw), size):
        yield raw[pos : pos + size]


def pack_wire_payload(doc: Mapping[str, Any]) -> tuple[bytes, str]:
    """Compact JSON -> LZMA bytes and their SHA-256."""
    raw = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    comp = lzma.compress(raw, preset=6)
    return comp, hashlib.sha256(comp).hexdigest()


def unpack_wire_bytes(comp: bytes, expected_sha256: str) -> dict[str, Any]:
    """Verify the SHA-256 and decode an LZMA JSON payload."""
    got = hashlib.sha256(comp).hexdigest()
    if got != expected_sha256:
        raise RuntimeError(f"Wire LZMA SHA-256 mismatch: {got} != {expected_sha256}")
    doc = json.loads(lzma.decompress(comp).decode("utf-8"))
    if not isinstance(doc, dict):
        raise TypeError("Wire payload must decode to a JSON object.")
    return doc


def decode_lcb_private_tests(raw: str) -> list[dict[str, Any]]:
    """LiveCodeBench private tests: base64 -> zlib -> restricted pickle -> JSON."""
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        safe_unpickle_primitive,
    )

    if not raw:
        return []
    try:
        tests = json.loads(raw)
    except (TypeError, ValueError):
        blob = zlib.decompress(base64.b64decode(raw.encode("utf-8")))
        inner = safe_unpickle_primitive(blob)
        tests = json.loads(inner) if isinstance(inner, str) else inner
    if not isinstance(tests, list):
        raise ValueError("LiveCodeBench private tests must decode to a list.")
    return [dict(t) for t in tests if isinstance(t, Mapping)]


def sni_source_group(task_name: str) -> str:
    """Upstream source group: the first token after `taskNNN_`."""
    m = re.fullmatch(r"task\d+_([A-Za-z0-9.\-]+?)(?:_.*)?", task_name)
    if not m:
        raise ValueError(f"Unparseable SNI task name {task_name!r}")
    return m.group(1).lower()


def census_sni_tasks(
    rows: Iterable[Mapping[str, Any]],
    *,
    n_tasks: int,
    examples_per_task: int,
    max_rows: int,
) -> dict[str, Any]:
    """Collect the first `n_tasks` English tasks with enough examples.

    Fails closed (`EXP1_SNI_CENSUS_SHORTFALL`) if the scan cap is reached
    before enough complete tasks are found.
    """
    by_task: dict[str, dict[str, Any]] = {}
    complete: list[str] = []
    scanned = 0
    for row in rows:
        scanned += 1
        if scanned > max_rows:
            break
        name = str(row.get("task_name") or "")
        if not name or name in complete:
            continue
        rec = by_task.setdefault(
            name,
            {"definition": str(row.get("definition") or ""), "examples": []},
        )
        inp = str(row.get("inputs") or "").strip()
        tgt = row.get("targets")
        tgt_s = str(tgt[0] if isinstance(tgt, list) and tgt else tgt or "").strip()
        if inp and tgt_s:
            rec["examples"].append({"input": inp, "target": tgt_s})
        if len(rec["examples"]) >= examples_per_task and rec["definition"]:
            complete.append(name)
            if len(complete) >= n_tasks:
                break
    if len(complete) < n_tasks:
        raise RuntimeError(
            f"EXP1_SNI_CENSUS_SHORTFALL: {len(complete)} < {n_tasks} complete tasks "
            f"after {scanned} rows"
        )
    tasks = {
        name: {
            "definition": by_task[name]["definition"],
            "examples": by_task[name]["examples"][:examples_per_task],
            "source_group_id": sni_source_group(name),
        }
        for name in complete
    }
    return {"rows_scanned": scanned, "tasks": tasks}


def draw_heldout_source_groups(
    groups_to_counts: Mapping[str, int],
    derivative_links: Mapping[str, Sequence[str]],
    *,
    min_tasks: int,
    seed: int,
) -> list[str]:
    """Hash-ordered held-out groups (closed under links) until `min_tasks`."""

    def _key(g: str) -> str:
        return hashlib.sha256(f"{seed}:{g}".encode()).hexdigest()

    chosen: set[str] = set()
    n = 0
    for g in sorted(groups_to_counts, key=_key):
        if n >= min_tasks:
            break
        closure = {g}
        frontier = [g]
        while frontier:
            cur = frontier.pop()
            for nxt in derivative_links.get(cur, ()):
                if nxt not in closure:
                    closure.add(nxt)
                    frontier.append(nxt)
        new = closure - chosen
        chosen |= new
        n += sum(int(groups_to_counts.get(x, 0)) for x in new)
    if n < min_tasks:
        raise RuntimeError(f"Held-out groups cover {n} < {min_tasks} tasks")
    return sorted(chosen)


def format_sni_prompt(definition: str, example_input: str) -> str:
    """Fixed T2L-style instruction prompt for SNI LoRA training and probing."""
    return f"{definition.strip()}\n\nInput: {example_input.strip()}\nOutput:"


def plan_reservation_stages(mode: str, exp2_phase: str | None) -> dict[str, Any]:
    """Map a mode to (stage label, timeout, rate, gpu label, judge calls)."""
    if mode == "cpu-preflight":
        return {
            "gpu": "none",
            "judge_calls": JUDGE_MAX_CALLS["cpu-preflight"],
            "function": "run_stage1c_cpu_preflight_remote",
            "rate": PREFLIGHT_RATE_USD_PER_HR,
            "stage": "stage1c_cpu_preflight",
            "timeout": PREFLIGHT_TIMEOUT_SEC,
        }
    if mode == "exp1-qwen1p5b-gpu":
        return {
            "gpu": "L4",
            "judge_calls": JUDGE_MAX_CALLS["exp1-qwen1p5b-gpu"],
            "function": "run_stage1c_exp1_qwen_remote",
            "rate": L4_RATE_USD_PER_HR,
            "stage": "stage1c_exp1_qwen1p5b",
            "timeout": EXP1_TIMEOUT_SEC,
        }
    if mode == "exp2-qwen1p5b-generalist-gpu":
        if exp2_phase not in EXP2_PHASES:
            raise ValueError(f"--exp2-phase must be one of {EXP2_PHASES}")
        timeout = {
            "bank": EXP2_BANK_TIMEOUT_SEC,
            "fold": EXP2_FOLD_TIMEOUT_SEC,
            "shared": EXP2_SHARED_TIMEOUT_SEC,
        }[exp2_phase]
        return {
            "gpu": "L4",
            "judge_calls": JUDGE_MAX_CALLS[f"exp2-{exp2_phase}"],
            "function": f"run_stage1c_exp2_{exp2_phase}_remote",
            "rate": L4_RATE_USD_PER_HR,
            "stage": f"stage1c_exp2_{exp2_phase}",
            "timeout": timeout,
        }
    if mode == "exp1-mistral7b-lol-gpu":
        return {
            "gpu": "A100-80GB",
            "judge_calls": JUDGE_MAX_CALLS["exp1-mistral7b-lol-gpu"],
            "function": "run_stage1c_exp1_mistral_lol_remote",
            "rate": A100_80GB_RATE_USD_PER_HR,
            "stage": "stage1c_exp1_mistral7b_lol",
            "timeout": LOL_TIMEOUT_SEC,
        }
    raise ValueError(f"Unsupported mode {mode!r}")


# ---------------------------------------------------------------------------
# AST self-verification of this driver and the library
# ---------------------------------------------------------------------------


def _module_constants(tree: ast.Module) -> dict[str, Any]:
    consts: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name):
                try:
                    consts[tgt.id] = ast.literal_eval(node.value)
                except ValueError:
                    continue
    return consts


def _eval_kw(node: ast.expr, consts: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Name):
        if node.id not in consts:
            raise ValueError(f"Unresolved decorator constant {node.id}")
        return consts[node.id]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_kw(e, consts) for e in node.elts)
    if isinstance(node, ast.List) and not node.elts:
        return []
    if isinstance(node, ast.Dict) and not node.keys:
        return {}
    if isinstance(node, ast.Constant):
        return node.value
    return ast.unparse(node)


def scan_forbidden_hub_uploads(paths: Sequence[Path]) -> list[str]:
    """Every call whose name is a Hub upload / repo-creation API."""
    hits: list[str] = []
    for p in paths:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name in FORBIDDEN_HF_HUB_UPLOAD_CALLS:
                hits.append(f"{p.name}:{node.lineno}:{name}")
    return hits


def verify_stage1c_driver_ast(root: Path) -> dict[str, Any]:
    """Fail closed unless every Modal function is retry-free and hard-limited.

    Checks: `retries=0` on every non-generator function (Modal rejects any
    `retries` on generator functions and never retries them, so the streaming
    judge must omit it); `cpu=(c, c)` and `memory=(m, m)`; the judge binds
    `gpu=None, block_network=True, secrets=[], volumes={}`; GPU functions
    request the expected GPU type; zero Hub upload calls in the library and
    driver; every GPU mode names its confirmation flag in `main`.
    """
    path = root / DRIVER_RELPATH
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    consts = _module_constants(tree)
    funcs: dict[str, dict[str, Any]] = {}
    generators: set[str] = set()
    main_src = ""
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name == "main":
            main_src = ast.unparse(node)
        if any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(node)):
            generators.add(node.name)
        for dec in node.decorator_list:
            if not (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and dec.func.attr == "function"
                and isinstance(dec.func.value, ast.Name)
                and dec.func.value.id == "app"
            ):
                continue
            kws = {k.arg: _eval_kw(k.value, consts) for k in dec.keywords if k.arg}
            funcs[node.name] = kws
    if not funcs:
        raise RuntimeError("No @app.function found in driver.")
    problems: list[str] = []
    for name, kw in sorted(funcs.items()):
        if name in generators:
            if "retries" in kw:
                problems.append(f"{name}: generator must not set retries")
        elif kw.get("retries") != 0:
            problems.append(f"{name}: retries must be 0")
        for res in ("cpu", "memory"):
            val = kw.get(res)
            if not (isinstance(val, tuple) and len(val) == 2 and val[0] == val[1]):
                problems.append(f"{name}: {res} must be a hard (x, x) tuple")
        if not isinstance(kw.get("timeout"), int):
            problems.append(f"{name}: integer timeout required")
    judge = funcs.get("run_stage1c_isolated_code_judge_stream_remote", {})
    if not (
        judge.get("gpu") is None
        and "gpu" in judge
        and judge.get("block_network") is True
        and judge.get("secrets") == []
        and judge.get("volumes") == {}
    ):
        problems.append("judge must bind gpu=None, block_network=True, secrets=[]")
    expected_gpu = {
        "run_stage1c_exp1_qwen_remote": "L4",
        "run_stage1c_exp2_bank_remote": "L4",
        "run_stage1c_exp2_shared_remote": "L4",
        "run_stage1c_exp2_fold_remote": "L4",
        "run_stage1c_exp1_mistral_lol_remote": "A100-80GB",
    }
    for name, gpu in expected_gpu.items():
        if funcs.get(name, {}).get("gpu") != gpu:
            problems.append(f"{name}: gpu must be {gpu}")
    pre = funcs.get("run_stage1c_cpu_preflight_remote", {})
    if pre.get("gpu", "missing") is not None or pre.get("secrets") != []:
        problems.append("preflight must be gpu=None with no secrets")
    for flag in (
        "confirm_astra_stage1c_exp1_approved",
        "confirm_astra_stage1c_exp2_approved",
        "confirm_astra_stage1c_lol7b_approved",
        "confirm_max_over_2b_gpu_approved",
    ):
        if flag not in main_src:
            problems.append(f"main does not gate on {flag}")
    uploads = scan_forbidden_hub_uploads([root / LIB_RELPATH, path])
    if uploads:
        problems.append(f"forbidden Hub upload calls: {uploads}")
    if problems:
        raise RuntimeError("Stage-1C driver AST gate failed: " + "; ".join(problems))
    return {
        "functions": sorted(funcs),
        "hub_upload_calls": 0,
        "judge_isolated": True,
        "generator_functions_without_retries": sorted(generators & set(funcs)),
        "retries_all_zero": True,
        "timeouts": {n: int(k["timeout"]) for n, k in sorted(funcs.items())},
    }


def check_markdown_links(paths: Sequence[Path]) -> dict[str, int]:
    """Zero `file:///` and zero `sidecar://` links in the given Markdown."""
    counts = {"file_uri": 0, "sidecar_uri": 0}
    for p in paths:
        txt = p.read_text(encoding="utf-8")
        counts["file_uri"] += txt.count("file:///")
        counts["sidecar_uri"] += txt.count("sidecar://")
    if counts["file_uri"] or counts["sidecar_uri"]:
        raise ValueError(f"Forbidden local links in Markdown: {counts}")
    return {"markdown_files_checked": len(paths), **counts}


# ---------------------------------------------------------------------------
# Benchmark panels (D_val / D_test_1c) from raw rows (pure)
# ---------------------------------------------------------------------------

# (sub_benchmark, dataset id, config, split, eval-only role). Stage-1B consumed
# the leading rows of most of these; every candidate is deduplicated against the
# pinned Stage-1B one-way index, P_probe, D_fit and D_val before admission.
EXP2_PANEL_SOURCES: tuple[tuple[str, str, str | None, str], ...] = (
    ("LiveCodeBench", "livecodebench/code_generation_lite", None, "test"),
    ("HumanEval", "evalplus/humanevalplus", None, "test"),
    ("MBPP", "evalplus/mbppplus", None, "test"),
    ("GSM8K", "openai/gsm8k", "main", "test"),
    ("MATH-500", "HuggingFaceH4/MATH-500", None, "test"),
    ("TheoremQA", "TIGER-Lab/TheoremQA", None, "test"),
    ("MMLU-Pro", "TIGER-Lab/MMLU-Pro", None, "test"),
    ("ARC", "allenai/ai2_arc", "ARC-Challenge", "test"),
    ("IFEval", "google/IFEval", None, "train"),
    ("BBH", "SaylorTwift/bbh", None, "test"),
)
EXP2_BBH_SUBTASKS: tuple[str, ...] = (
    "date_understanding",
    "navigate",
    "causal_judgement",
    "logical_deduction_five_objects",
)
EXP2_PANEL_SCAN_ROWS = 400


def _letters(n: int) -> str:
    return "".join(chr(ord("A") + i) for i in range(n))


def build_panel_item(sub: str, row: Mapping[str, Any], idx: int) -> dict[str, Any]:
    """Convert one raw benchmark row into a gradeable panel item.

    `prompt` is the user turn (chat template applied at generation time),
    `text` is the problem text used for deduplication, and `grader` carries
    only what the grader needs. Caps come from `GENERATION_TOKEN_CAPS`.
    """
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        GENERATION_TOKEN_CAPS,
        SUBBENCHMARK_PILLAR,
        build_livecodebench_prompt,
    )

    cap = int(GENERATION_TOKEN_CAPS[sub])
    pillar = SUBBENCHMARK_PILLAR[sub]
    if sub == "LiveCodeBench":
        pub = row.get("public_test_cases") or "[]"
        tests = json.loads(pub) if isinstance(pub, str) else list(pub)
        tests += decode_lcb_private_tests(str(row.get("private_test_cases") or ""))
        item = {
            "metadata": row.get("metadata") or "{}",
            "question_content": str(row.get("question_content") or ""),
            "starter_code": str(row.get("starter_code") or ""),
            "tests": [dict(t) for t in tests],
        }
        return {
            "cluster_id": f"{sub}:{row.get('platform', 'na')}:{row.get('difficulty')}",
            "grader": {"kind": "lcb", "item": item},
            "item_id": f"{sub}:{row.get('question_id', idx)}",
            "max_new_tokens": cap,
            "pillar": pillar,
            "prompt": build_livecodebench_prompt(item),
            "sub_benchmark": sub,
            "text": item["question_content"],
        }
    if sub == "HumanEval":
        prompt = str(row.get("prompt") or "")
        ep = str(row.get("entry_point") or "solution")
        return {
            "cluster_id": sub,
            "grader": {
                "entry_point": ep,
                "kind": "assert",
                "prefix_code": prompt,
                "test_code": f"{row.get('test', '')}\ncheck({ep})\n",
            },
            "item_id": f"{sub}:{row.get('task_id', idx)}",
            "max_new_tokens": cap,
            "pillar": pillar,
            "prompt": (
                "Complete the following Python function. Return the full "
                f"function in one ```python code block.\n\n```python\n{prompt}```"
            ),
            "sub_benchmark": sub,
            "text": prompt,
        }
    if sub == "MBPP":
        text = str(row.get("prompt") or row.get("text") or "")
        tl = [str(x) for x in (row.get("test_list") or []) if str(x).strip()]
        ch = [str(x) for x in (row.get("challenge_test_list") or []) if str(x).strip()]
        imports = "\n".join(str(x) for x in (row.get("test_imports") or []))
        test_code = (imports + "\n" if imports else "") + "\n".join([*tl, *ch])
        return {
            "cluster_id": sub,
            "grader": {"kind": "assert", "prefix_code": "", "test_code": test_code},
            "item_id": f"{sub}:{row.get('task_id', idx)}",
            "max_new_tokens": cap,
            "pillar": pillar,
            "prompt": (
                f"{text}\nYour code must satisfy this test:\n{tl[0] if tl else ''}\n"
                "Return the code in one ```python code block."
            ),
            "sub_benchmark": sub,
            "text": text,
        }
    if sub in ("GSM8K", "MATH-500", "TheoremQA"):
        if sub == "GSM8K":
            q = str(row.get("question") or "")
            raw = str(row.get("answer") or "")
            gt = raw.rsplit("####", 1)[-1].strip() if "####" in raw else raw.strip()
        elif sub == "MATH-500":
            q = str(row.get("problem") or "")
            gt = str(row.get("answer") or "")
        else:
            q = str(row.get("Question") or "")
            gt = str(row.get("Answer") or "")
        cid = f"{sub}:{row.get('subject') or row.get('Answer_type') or 'all'}"
        return {
            "cluster_id": cid,
            "grader": {"ground_truth": gt, "kind": "math"},
            "item_id": f"{sub}:{row.get('unique_id') or row.get('id') or idx}",
            "max_new_tokens": cap,
            "pillar": pillar,
            "prompt": (
                "Solve the problem. Reason briefly and put the final answer in "
                f"\\boxed{{}}.\n\n{q}"
            ),
            "sub_benchmark": sub,
            "text": q,
        }
    if sub in ("MMLU-Pro", "ARC"):
        if sub == "MMLU-Pro":
            q = str(row.get("question") or "")
            opts = [str(o) for o in (row.get("options") or [])][:10]
            ans = str(row.get("answer") or "A").strip()
            if ans.isdigit():
                ans = chr(ord("A") + int(ans))
            cid = f"{sub}:{row.get('category', 'all')}"
            iid = row.get("question_id", idx)
        else:
            q = str(row.get("question") or "")
            opts = [str(t) for t in ((row.get("choices") or {}).get("text") or [])]
            ans = str(row.get("answerKey") or "A").strip().upper()
            if ans in ("1", "2", "3", "4", "5"):
                ans = chr(ord("A") + int(ans) - 1)
            cid = sub
            iid = row.get("id", idx)
        letters = _letters(len(opts))
        lines = "\n".join(f"({letters[i]}) {o}" for i, o in enumerate(opts))
        return {
            "cluster_id": cid,
            "grader": {"correct_letter": ans, "kind": "mc", "num_choices": len(opts)},
            "item_id": f"{sub}:{iid}",
            "max_new_tokens": cap,
            "pillar": pillar,
            "prompt": (
                "Choose the single best option and end with \\boxed{LETTER}.\n\n"
                f"{q}\n{lines}"
            ),
            "sub_benchmark": sub,
            "text": q,
        }
    if sub == "IFEval":
        p = str(row.get("prompt") or "")
        return {
            "cluster_id": sub,
            "grader": {
                "instruction_id_list": [str(x) for x in row["instruction_id_list"]],
                "kind": "ifeval",
                "kwargs_list": [dict(k or {}) for k in (row.get("kwargs") or [])],
            },
            "item_id": f"{sub}:{row.get('key', idx)}",
            "max_new_tokens": cap,
            "pillar": pillar,
            "prompt": p,
            "sub_benchmark": sub,
            "text": p,
        }
    if sub == "BBH":
        inp = str(row.get("input") or "")
        subtask = str(row.get("_bbh_subtask") or "bbh")
        return {
            "cluster_id": f"{sub}:{subtask}",
            "grader": {"kind": "bbh", "target": str(row.get("target") or "")},
            "item_id": f"{sub}:{subtask}:{idx}",
            "max_new_tokens": cap,
            "pillar": pillar,
            "prompt": f"{inp}\n\nAnswer concisely; end with 'the answer is X'.",
            "sub_benchmark": sub,
            "text": inp,
        }
    raise ValueError(f"Unknown sub-benchmark {sub!r}")


def split_dval_dtest(
    candidates_by_sub: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    exclusion_indices: Mapping[str, Mapping[str, Any]],
    n_val: int,
    n_test: int,
) -> dict[str, Any]:
    """Admit D_val first, then D_test_1c deduplicated against D_val too.

    Fails closed (`EXP2_PANEL_SHORTFALL`) when any sub-benchmark cannot fill
    its quota after deduplication.
    """
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        build_one_way_digest_index,
        deduplicate_d_test_1c,
    )

    pool = [
        dict(c) for sub in sorted(candidates_by_sub) for c in candidates_by_sub[sub]
    ]
    pre_val = {**exclusion_indices, "d_val": build_one_way_digest_index([])}
    first = deduplicate_d_test_1c(pool, pre_val)
    kept = set(first["kept_item_ids"])
    d_val: list[dict[str, Any]] = []
    rest: list[dict[str, Any]] = []
    per_sub_val: dict[str, int] = {}
    for c in pool:
        if c["item_id"] not in kept:
            continue
        sub = c["sub_benchmark"]
        if per_sub_val.get(sub, 0) < n_val:
            d_val.append(c)
            per_sub_val[sub] = per_sub_val.get(sub, 0) + 1
        else:
            rest.append(c)
    val_index = build_one_way_digest_index(c["text"] for c in d_val)
    second = deduplicate_d_test_1c(rest, {**exclusion_indices, "d_val": val_index})
    kept2 = set(second["kept_item_ids"])
    d_test: list[dict[str, Any]] = []
    per_sub_test: dict[str, int] = {}
    for c in rest:
        sub = c["sub_benchmark"]
        if c["item_id"] in kept2 and per_sub_test.get(sub, 0) < n_test:
            d_test.append(c)
            per_sub_test[sub] = per_sub_test.get(sub, 0) + 1
    short = {
        s: (per_sub_val.get(s, 0), per_sub_test.get(s, 0))
        for s in sorted(candidates_by_sub)
        if per_sub_val.get(s, 0) < n_val or per_sub_test.get(s, 0) < n_test
    }
    if short:
        raise RuntimeError(f"EXP2_PANEL_SHORTFALL (val, test) per sub: {short}")
    return {
        "d_test_1c": d_test,
        "d_val": d_val,
        "dedup_audit": {
            "test_pass": {k: v for k, v in second.items() if k != "kept_item_ids"},
            "val_pass": {k: v for k, v in first.items() if k != "kept_item_ids"},
        },
        "val_index": val_index,
    }


# ---------------------------------------------------------------------------
# Hugging Face access inside containers (pinned revisions, eval-role guard)
# ---------------------------------------------------------------------------


def _hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def resolve_hub_revision(repo_id: str, *, repo_type: str) -> str:
    """Resolve and return the immutable 40-hex commit SHA for a Hub repo."""
    from huggingface_hub import HfApi

    api = HfApi(token=_hf_token())
    info = (
        api.dataset_info(repo_id) if repo_type == "dataset" else api.model_info(repo_id)
    )
    sha = info.sha
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError(f"Unpinnable revision for {repo_id}: {sha!r}")
    return sha


def stream_hf_rows(
    ds_id: str,
    cfg: str | None,
    split: str,
    max_rows: int,
    *,
    revision: str,
    role: str,
) -> Iterator[dict[str, Any]]:
    """Stream rows at a pinned SHA; eval-role access is guard-checked first.

    Fit-role reads refuse `test` splits. No split fallback is ever attempted.
    """
    import datasets

    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        assert_eval_split_access_allowed,
    )

    if role == "eval":
        assert_eval_split_access_allowed(f"stage1c_stream:{ds_id}:{split}")
    elif role == "fit":
        if split.strip().lower() in ("test", "eval"):
            raise RuntimeError(f"Fit-role stream refuses split {split!r} of {ds_id}")
    else:
        raise ValueError(f"Unknown role {role!r}")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise RuntimeError(f"Unpinned revision for {ds_id}: {revision!r}")
    kw: dict[str, Any] = {
        "path": ds_id,
        "revision": revision,
        "split": split,
        "streaming": True,
        "token": _hf_token(),
    }
    if cfg is not None:
        kw["name"] = cfg
    for n, row in enumerate(datasets.load_dataset(**kw)):
        if n >= max_rows:
            break
        yield dict(row)


def load_panel_candidates(
    *, scan_rows: int = EXP2_PANEL_SCAN_ROWS
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    """Stream every Experiment 2 panel source (eval role) into items."""
    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        is_ifeval_item_fully_supported,
    )

    out: dict[str, list[dict[str, Any]]] = {}
    revisions: dict[str, str] = {}
    for sub, ds_id, cfg, split in EXP2_PANEL_SOURCES:
        rev = revisions.get(ds_id) or resolve_hub_revision(ds_id, repo_type="dataset")
        revisions[ds_id] = rev
        rows: list[dict[str, Any]] = []
        if sub == "BBH":
            per = max(1, scan_rows // len(EXP2_BBH_SUBTASKS))
            for st in EXP2_BBH_SUBTASKS:
                for r in stream_hf_rows(
                    ds_id, st, split, per, revision=rev, role="eval"
                ):
                    r["_bbh_subtask"] = st
                    rows.append(r)
        else:
            rows = list(
                stream_hf_rows(ds_id, cfg, split, scan_rows, revision=rev, role="eval")
            )
        items = []
        for i, r in enumerate(rows):
            if sub == "IFEval" and not is_ifeval_item_fully_supported(
                [str(x) for x in (r.get("instruction_id_list") or [])]
            ):
                continue
            try:
                items.append(build_panel_item(sub, r, i))
            except (KeyError, TypeError, ValueError):
                continue
        out[sub] = items
    return out, revisions


# ---------------------------------------------------------------------------
# Grading (non-code graders run in the worker; code runs in the judge)
# ---------------------------------------------------------------------------


def grade_noncode_item(item: Mapping[str, Any], response: str) -> dict[str, Any]:
    """Deterministic graders reused from Stage-1B; code items are rejected."""
    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        evaluate_ifeval_constraints,
        extract_boxed_or_final_answer,
        grade_bbh_response,
        grade_multiple_choice_response,
        grade_science_math_response,
    )

    g = item["grader"]
    kind = g["kind"]
    if kind == "math":
        ok = grade_science_math_response(response, str(g["ground_truth"]))
        extracted = bool(str(extract_boxed_or_final_answer(response) or "").strip())
    elif kind == "mc":
        ok = grade_multiple_choice_response(
            response, str(g["correct_letter"]), num_choices=int(g["num_choices"])
        )
        extracted = bool(re.search(r"\\boxed\{\s*[A-J]\s*\}|\([A-J]\)", response))
    elif kind == "ifeval":
        res = evaluate_ifeval_constraints(
            response, g["instruction_id_list"], g["kwargs_list"]
        )
        ok = bool(res["prompt_level_strict_passed"])
        extracted = bool(response.strip())
    elif kind == "bbh":
        ok = grade_bbh_response(response, str(g["target"]))
        extracted = "answer is" in response.lower()
    else:
        raise ValueError(f"grade_noncode_item cannot grade kind {kind!r}")
    return {"answer_extracted": bool(extracted), "score": 1.0 if ok else 0.0}


def build_code_judge_job(
    job_id: str, item: Mapping[str, Any], response: str
) -> tuple[dict[str, Any], bool]:
    """Code job for the isolated judge, plus whether a code block was found."""
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        extract_python_code_block,
    )

    code, extracted = extract_python_code_block(response)
    g = item["grader"]
    if g["kind"] == "lcb":
        return {"code": code, "item": g["item"], "job_id": job_id, "kind": "lcb"}, (
            extracted
        )
    if g["kind"] != "assert":
        raise ValueError(f"Not a code item: {g['kind']!r}")
    ep = str(g.get("entry_point") or "")
    if ep and f"def {ep}" not in code:
        code = f"{g.get('prefix_code', '')}{code}"
    return {
        "code": code,
        "job_id": job_id,
        "kind": "assert",
        "test_code": g["test_code"],
    }, extracted


def run_judge_jobs(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Grade code jobs. Runs only inside the isolated judge container."""
    import socket

    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        default_sandboxed_executor,
        grade_livecodebench_item,
        verify_livecodebench_dual_interface_canaries,
    )
    from model_zoo.muat_lib.hyper_tangent_flagship1 import (
        grade_coding_candidate_sandboxed,
        verify_isolated_code_judge_environment,
    )

    t0 = time.time()
    env = verify_isolated_code_judge_environment(forbidden_volume_path="/vol")
    if Path(STAGE1B_MOUNT).exists():
        raise RuntimeError("Judge boundary violation: Stage-1B mount present")
    network_blocked = False
    try:
        socket.create_connection(("1.1.1.1", 443), timeout=3.0).close()
    except OSError:
        network_blocked = True
    if not network_blocked:
        raise RuntimeError("Judge boundary violation: outbound network reachable")
    executor = default_sandboxed_executor()
    results: dict[str, dict[str, Any]] = {}
    canaries = None
    if payload.get("run_lcb_canaries"):
        canaries = verify_livecodebench_dual_interface_canaries(executor)
    for job in payload.get("jobs", []):
        jid = str(job["job_id"])
        if jid in results:
            raise ValueError(f"Duplicate judge job id {jid}")
        if job["kind"] == "lcb":
            res = grade_livecodebench_item(job["code"], job["item"], executor=executor)
        elif job["kind"] == "assert":
            res = grade_coding_candidate_sandboxed(
                job["code"],
                {"sub_benchmark": "stage1c", "test_code": job["test_code"]},
            )
        else:
            raise ValueError(f"Unknown judge job kind {job['kind']!r}")
        results[jid] = {"passed": bool(res["passed"]), "score": float(res["score"])}
    return {
        "elapsed_sec": round(time.time() - t0, 3),
        "environment": {**env, "network_blocked": network_blocked},
        "lcb_canaries": canaries,
        "n_jobs": len(results),
        "results": results,
    }


def unpack_judge_wire(wire: Mapping[str, Any]) -> dict[str, Any]:
    """Inline-LZMA or Queue-LZMA envelope -> payload (no blob storage)."""
    mode = wire.get("_wire_transport")
    if mode == "inline_lzma_v1":
        comp = bytes(wire["lzma_bytes"])
    elif mode == "queue_lzma_v1":
        n_chunks = int(wire["n_chunks"])
        q = wire["queue"]
        chunks: list[bytes] = []
        while len(chunks) < n_chunks:
            got = q.get_many(n_chunks - len(chunks), block=True, timeout=120.0)
            if not got:
                raise RuntimeError(f"Queue-LZMA truncated at {len(chunks)}/{n_chunks}")
            chunks.extend(bytes(c) for c in got)
        comp = b"".join(chunks)
    else:
        raise ValueError(f"Unsupported judge _wire_transport={mode!r}")
    return unpack_wire_bytes(comp, str(wire["sha256"]))


@app.function(
    gpu=None,
    cpu=(JUDGE_CPU, JUDGE_CPU),
    memory=(JUDGE_MEMORY_MB, JUDGE_MEMORY_MB),
    timeout=JUDGE_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    block_network=True,
    secrets=[],
    volumes={},
)
def run_stage1c_isolated_code_judge_stream_remote(
    wire: dict[str, Any],
) -> Iterator[bytes]:
    """Disposable judge: no network, no secrets, no volumes; 64 KiB stream."""
    _ensure_repo_on_path(REMOTE_REPO_ROOT)
    payload = unpack_judge_wire(wire)
    out = run_judge_jobs(payload)
    raw = json.dumps(out, allow_nan=False, separators=(",", ":")).encode("utf-8")
    yield from slice_bytes(raw)


_JUDGE_ELAPSED_SEC: list[float] = []


def invoke_isolated_judge(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Send a payload to the judge without exceeding Modal's inline cap.

    Wall time of every call is appended to `_JUDGE_ELAPSED_SEC` so the worker
    can report it for the judge reservation's finalization.
    """
    t0 = time.time()
    try:
        return _invoke_isolated_judge_inner(payload)
    finally:
        _JUDGE_ELAPSED_SEC.append(round(time.time() - t0, 3))


def _invoke_isolated_judge_inner(payload: Mapping[str, Any]) -> dict[str, Any]:
    comp, sha = pack_wire_payload(payload)
    if len(comp) <= WIRE_INLINE_MAX_BYTES:
        wire: dict[str, Any] = {
            "_wire_transport": "inline_lzma_v1",
            "lzma_bytes": comp,
            "sha256": sha,
        }
        return json.loads(
            b"".join(run_stage1c_isolated_code_judge_stream_remote.remote_gen(wire))
        )
    chunks = list(slice_bytes(comp))
    with modal.Queue.ephemeral() as q:
        for start in range(0, len(chunks), WIRE_QUEUE_PUT_GROUP):
            q.put_many(chunks[start : start + WIRE_QUEUE_PUT_GROUP])
        wire = {
            "_wire_transport": "queue_lzma_v1",
            "n_chunks": len(chunks),
            "queue": q,
            "sha256": sha,
        }
        return json.loads(
            b"".join(run_stage1c_isolated_code_judge_stream_remote.remote_gen(wire))
        )


# ---------------------------------------------------------------------------
# GPU toolkit (imported lazily inside containers)
# ---------------------------------------------------------------------------


def _file_safe(state_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "__", state_id)


def load_causal_lm(repo_id: str, revision: str, *, device: str = "cuda") -> Any:
    """BF16 causal LM + left-padding tokenizer at a pinned revision."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo_id, revision=revision, token=_hf_token())
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        repo_id, revision=revision, dtype=torch.bfloat16, token=_hf_token()
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def count_params(model: Any) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def chat_prompt(tok: Any, user_text: str) -> str:
    """Single-turn chat prompt with the generation header appended."""
    return tok.apply_chat_template(
        [{"content": user_text, "role": "user"}],
        tokenize=False,
        add_generation_prompt=True,
    )


def generate_greedy(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    caps: Sequence[int],
    *,
    batch_size: int = EXP2_GEN_BATCH,
) -> list[tuple[str, int]]:
    """Greedy decoding grouped by cap; returns (text, n_new_tokens) per prompt."""
    import torch

    out: list[tuple[str, int]] = [("", 0)] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: (caps[i], len(prompts[i])))
    dev = next(model.parameters()).device
    eos = tok.eos_token_id
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        cap = max(int(caps[i]) for i in idx)
        texts = [chat_prompt(tok, prompts[i]) for i in idx]
        enc = tok(texts, return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                do_sample=False,
                max_new_tokens=cap,
                pad_token_id=tok.pad_token_id,
            )
        new = gen[:, enc["input_ids"].shape[1] :]
        for row, i in enumerate(idx):
            toks = new[row].tolist()
            n = len(toks)
            if eos is not None and eos in toks:
                n = toks.index(eos) + 1
            n = min(n, int(caps[i]))
            out[i] = (tok.decode(toks[:n], skip_special_tokens=True), n)
    return out


@contextlib.contextmanager
def dense_delta_applied(model: Any, deltas: Mapping[str, Any]) -> Iterator[Any]:
    """Add dense per-module deltas in place; restore exact weights on exit."""
    import torch

    saved: dict[str, Any] = {}
    try:
        with torch.no_grad():
            for path, d in deltas.items():
                lin = model.get_submodule(path)
                saved[path] = lin.weight.detach().clone()
                upd = d.to(lin.weight.device, torch.float32)
                lin.weight.add_(upd.to(lin.weight.dtype))
        yield model
    finally:
        with torch.no_grad():
            for path, w in saved.items():
                model.get_submodule(path).weight.copy_(w)


def adapter_from_peft_model(peft_model: Any) -> dict[str, Any]:
    """Extract `{path: LowRankDelta}` (fp32, CPU) from a PEFT LoRA model."""
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import LowRankDelta

    out: dict[str, Any] = {}
    for name, mod in peft_model.named_modules():
        la = getattr(mod, "lora_A", None)
        if la is None or "default" not in la:
            continue
        path = name.removeprefix("base_model.model.")
        out[path] = LowRankDelta(
            b=mod.lora_B["default"].weight.detach().float().cpu().clone(),
            a=mod.lora_A["default"].weight.detach().float().cpu().clone(),
            scale=float(mod.scaling["default"]),
        )
    if not out:
        raise RuntimeError("No LoRA modules found in PEFT model.")
    return out


def wrap_peft_lora(model: Any, recipe: Any) -> Any:
    """Attach one fp32 LoRA (`recipe`) to a frozen BF16 parent."""
    import torch
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=int(recipe.rank),
        lora_alpha=float(recipe.alpha),
        target_modules=list(recipe.target_modules),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        use_rslora=False,
    )
    peft_model = get_peft_model(model, cfg)
    for n, p in peft_model.named_parameters():
        if "lora_" in n:
            p.data = p.data.to(torch.float32)
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    return peft_model


def reset_lora_(peft_model: Any, seed: int) -> None:
    """Deterministic LoRA re-init: kaiming-uniform A, zero B."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    with torch.no_grad():
        for mod in peft_model.modules():
            la = getattr(mod, "lora_A", None)
            if la is None or "default" not in la:
                continue
            w = la["default"].weight
            tmp = torch.empty(w.shape, dtype=torch.float32)
            torch.nn.init.kaiming_uniform_(tmp, a=math.sqrt(5), generator=gen)
            w.copy_(tmp.to(w.device))
            mod.lora_B["default"].weight.zero_()


def _encode_pair(
    tok: Any, prompt: str, response: str, max_len: int
) -> tuple[list[int], list[int]]:
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    r_ids = tok(response, add_special_tokens=False)["input_ids"]
    if tok.eos_token_id is not None:
        r_ids = [*r_ids, int(tok.eos_token_id)]
    ids = (p_ids + r_ids)[:max_len]
    labels = ([-100] * len(p_ids) + r_ids)[:max_len]
    return ids, labels


def train_lora_on_pairs(
    peft_model: Any,
    tok: Any,
    pairs: Sequence[tuple[str, str]],
    *,
    steps: int,
    lr: float,
    batch_size: int,
    max_len: int,
    seed: int,
) -> dict[str, Any]:
    """Response-only LM loss; returns token exposure and GPU seconds."""
    import torch

    if not pairs:
        raise ValueError("No training pairs.")
    reset_lora_(peft_model, seed)
    params = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng = random.Random(seed)
    enc = [_encode_pair(tok, p, r, max_len) for p, r in pairs]
    dev = next(peft_model.parameters()).device
    pad = int(tok.pad_token_id)
    tokens_seen = 0
    t0 = time.time()
    peft_model.train()
    last = float("nan")
    for _ in range(int(steps)):
        batch = [enc[rng.randrange(len(enc))] for _b in range(batch_size)]
        width = max(len(ids) for ids, _l in batch)
        ids_t = torch.full((len(batch), width), pad, dtype=torch.long)
        lab_t = torch.full((len(batch), width), -100, dtype=torch.long)
        att_t = torch.zeros((len(batch), width), dtype=torch.long)
        for row, (ids, labs) in enumerate(batch):
            ids_t[row, : len(ids)] = torch.tensor(ids)
            lab_t[row, : len(labs)] = torch.tensor(labs)
            att_t[row, : len(ids)] = 1
        tokens_seen += int(att_t.sum())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = peft_model(
                input_ids=ids_t.to(dev),
                attention_mask=att_t.to(dev),
                labels=lab_t.to(dev),
            ).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last = float(loss.detach())
    peft_model.eval()
    torch.cuda.synchronize()
    return {
        "final_loss": last,
        "gpu_seconds": round(time.time() - t0, 3),
        "steps": int(steps),
        "token_exposure": tokens_seen,
    }


def mean_reference_logprob(
    model: Any,
    tok: Any,
    pairs: Sequence[tuple[str, str]],
    *,
    max_len: int = 512,
    batch_size: int = 16,
) -> list[float]:
    """Per-item mean token log-prob of the reference response (teacher-forced)."""
    import torch
    from torch.nn import functional as F

    dev = next(model.parameters()).device
    pad = int(tok.pad_token_id)
    out: list[float] = []
    for start in range(0, len(pairs), batch_size):
        chunk = [
            _encode_pair(tok, chat_prompt(tok, p), r, max_len)
            for p, r in pairs[start : start + batch_size]
        ]
        width = max(len(ids) for ids, _l in chunk)
        ids_t = torch.full((len(chunk), width), pad, dtype=torch.long)
        lab_t = torch.full((len(chunk), width), -100, dtype=torch.long)
        att_t = torch.zeros((len(chunk), width), dtype=torch.long)
        for row, (ids, labs) in enumerate(chunk):
            ids_t[row, : len(ids)] = torch.tensor(ids)
            lab_t[row, : len(labs)] = torch.tensor(labs)
            att_t[row, : len(ids)] = 1
        with torch.no_grad():
            logits = model(input_ids=ids_t.to(dev), attention_mask=att_t.to(dev)).logits
        lp = F.log_softmax(logits[:, :-1].float(), dim=-1)
        tgt = lab_t[:, 1:].to(dev)
        mask = tgt != -100
        gathered = lp.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        tot = (gathered * mask).sum(dim=1)
        cnt = mask.sum(dim=1).clamp_min(1)
        out.extend((tot / cnt).tolist())
    return out


def _weights_ctx(
    model: Any,
    adapter: Mapping[str, Any] | None,
    dense: Mapping[str, Any] | None,
) -> Any:
    """Context applying a low-rank adapter, dense deltas, or nothing."""
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        temporarily_merged_adapter,
    )

    if adapter is not None and dense is not None:
        raise ValueError("Pass either a low-rank adapter or dense deltas.")
    if adapter is not None:
        return temporarily_merged_adapter(model, adapter)
    if dense is not None:
        return dense_delta_applied(model, dense)
    return contextlib.nullcontext()


def behavior_shift_vector(
    model: Any,
    tok: Any,
    probe_by_pillar: Mapping[str, Sequence[tuple[str, str]]],
    base_logprobs: Mapping[str, Sequence[float]],
    *,
    adapter: Mapping[str, Any] | None = None,
    dense: Mapping[str, Any] | None = None,
) -> list[float]:
    """Delta-b: per-pillar mean reference log-prob gain over the parent."""
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import PILLARS

    vec = []
    with _weights_ctx(model, adapter, dense):
        for pillar in PILLARS:
            got = mean_reference_logprob(model, tok, probe_by_pillar[pillar])
            base = base_logprobs[pillar]
            gain = math.fsum(g - b for g, b in zip(got, base, strict=True))
            vec.append(gain / len(got))
    return vec


def evaluate_arm_on_panel(
    model: Any,
    tok: Any,
    panel: Sequence[Mapping[str, Any]],
    arm: str,
    *,
    adapter: Mapping[str, Any] | None = None,
    dense: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate once per item; grade non-code now, queue code for the judge."""
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import GenerationRecord

    with _weights_ctx(model, adapter, dense):
        gens = generate_greedy(
            model,
            tok,
            [str(it["prompt"]) for it in panel],
            [int(it["max_new_tokens"]) for it in panel],
        )
    scores: dict[str, float | None] = {}
    jobs: list[dict[str, Any]] = []
    records: list[Any] = []
    for it, (text, n_new) in zip(panel, gens, strict=True):
        iid = str(it["item_id"])
        if it["grader"]["kind"] in ("lcb", "assert"):
            job, extracted = build_code_judge_job(f"{arm}|{iid}", it, text)
            jobs.append(job)
            scores[iid] = None
        else:
            res = grade_noncode_item(it, text)
            extracted = bool(res["answer_extracted"])
            scores[iid] = float(res["score"])
        records.append(
            GenerationRecord(
                arm=arm,
                sub_benchmark=str(it["sub_benchmark"]),
                item_id=iid,
                n_new_tokens=int(n_new),
                max_new_tokens=int(it["max_new_tokens"]),
                answer_extracted=bool(extracted),
            )
        )
    return {"arm": arm, "jobs": jobs, "records": records, "scores": scores}


def resolve_code_scores(
    arm_results: Sequence[dict[str, Any]], judge_out: Mapping[str, Any]
) -> None:
    """Fill pending code scores from the judge; fail closed on any gap."""
    res = judge_out["results"]
    for ar in arm_results:
        for iid, sc in list(ar["scores"].items()):
            if sc is None:
                key = f"{ar['arm']}|{iid}"
                if key not in res:
                    raise RuntimeError(f"Judge result missing for {key}")
                ar["scores"][iid] = float(res[key]["score"])


def scored_items_from_arms(
    panel: Sequence[Mapping[str, Any]],
    arm_results: Mapping[str, Mapping[str, Any]],
    *,
    item_prefix: str = "",
) -> list[Any]:
    """Paired `ScoredItem`s across arms (every arm must score every item)."""
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import ScoredItem

    items = []
    for it in panel:
        iid = str(it["item_id"])
        sc = {}
        for arm, ar in arm_results.items():
            v = ar["scores"].get(iid)
            if v is None:
                raise RuntimeError(f"Unscored item {iid} for arm {arm}")
            sc[arm] = float(v)
        items.append(
            ScoredItem(
                item_id=f"{item_prefix}{iid}",
                pillar=str(it["pillar"]),
                cluster_id=f"{item_prefix}{it['cluster_id']}",
                scores=sc,
            )
        )
    return items


def pillar_means(
    panel: Sequence[Mapping[str, Any]], scores: Mapping[str, float | None]
) -> dict[str, float]:
    """Per-pillar mean score (every pillar must be present)."""
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import PILLARS

    acc: dict[str, list[float]] = {p: [] for p in PILLARS}
    for it in panel:
        v = scores[str(it["item_id"])]
        if v is None:
            raise RuntimeError(f"Unscored item {it['item_id']}")
        acc[str(it["pillar"])].append(float(v))
    missing = [p for p, v in acc.items() if not v]
    if missing:
        raise RuntimeError(f"Panel lacks pillars {missing}")
    return {p: math.fsum(v) / len(v) for p, v in acc.items()}


def save_adapter(adapter: Mapping[str, Any], path: Path) -> str:
    """Persist a low-rank adapter as safetensors; return its SHA-256."""
    import torch
    from safetensors.torch import save_file

    tensors = {}
    scales = {}
    for k in sorted(adapter):
        d = adapter[k]
        tensors[f"{k}::a"] = d.a.detach().to(torch.float32).contiguous().cpu()
        tensors[f"{k}::b"] = d.b.detach().to(torch.float32).contiguous().cpu()
        scales[k] = repr(float(d.scale))
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path), metadata={"scales": json.dumps(scales)})
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_adapter(path: Path) -> dict[str, Any]:
    """Inverse of `save_adapter` (fp32, CPU)."""
    from safetensors import safe_open

    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import LowRankDelta

    with safe_open(str(path), framework="pt") as fh:
        scales = json.loads(fh.metadata()["scales"])
        out = {
            k: LowRankDelta(
                b=fh.get_tensor(f"{k}::b"),
                a=fh.get_tensor(f"{k}::a"),
                scale=float(scales[k]),
            )
            for k in sorted(scales)
        }
    return out


def adapter_digest(adapter: Mapping[str, Any]) -> str:
    """Order-stable SHA-256 over adapter factor bytes and scales."""
    import torch

    h = hashlib.sha256()
    for k in sorted(adapter):
        d = adapter[k]
        h.update(k.encode("utf-8"))
        h.update(repr(float(d.scale)).encode("utf-8"))
        for t in (d.a, d.b):
            h.update(t.detach().to(torch.float32).contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Experiment 1: T2L representation swap (shared by Qwen and Mistral LoL)
# ---------------------------------------------------------------------------


def _tap_layers(n_layers: int) -> list[int]:
    taps = sorted({max(1, round(f * n_layers)) for f in EXP1_TAP_LAYER_FRACTIONS})
    return [min(t, n_layers) for t in taps]


def _hyper_kwargs_for(model: Any, recipe: Any, n_layers: int) -> dict[str, Any]:
    shapes = {}
    for mod in recipe.target_modules:
        w = model.get_submodule(f"model.layers.0.self_attn.{mod}").weight
        shapes[mod] = (int(w.shape[0]), int(w.shape[1]))
    return {
        "layer_indices": list(range(n_layers)),
        "module_shapes": shapes,
        "rank": int(recipe.rank),
    }


def load_gte_encoder(revision: str, device: str) -> tuple[Any, Any]:
    """gte-large-en-v1.5 (custom code, pinned model revision), fp32, eval."""
    from transformers import AutoModel, AutoTokenizer

    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        GTE_TEXT_ENCODER_REPO_ID,
    )

    tok = AutoTokenizer.from_pretrained(
        GTE_TEXT_ENCODER_REPO_ID, revision=revision, token=_hf_token()
    )
    model = AutoModel.from_pretrained(
        GTE_TEXT_ENCODER_REPO_ID,
        revision=revision,
        trust_remote_code=True,
        token=_hf_token(),
    ).to(device)
    model.eval()
    return model, tok


def compute_exp1_media(
    model: Any,
    tok: Any,
    gte: tuple[Any, Any],
    texts: Sequence[str],
    *,
    tap_layers: Sequence[int],
    device: str,
) -> dict[str, Any]:
    """Raw features for arms A (gte), B (active probe) and C (passive parent)."""
    import torch

    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        ARM_A_GTE_TEXT,
        ARM_B_MUAT_ACTIVE_PROBE,
        ARM_C_PASSIVE_PARENT,
        DEFAULT_PROBE_SUFFIXES,
        NEUTRAL_BASELINE_TEXT,
        build_length_matched_neutral_ids,
        encode_gte_text,
        extract_active_probe_contrast_features,
        extract_passive_parent_features_flop_matched,
        verify_matched_parent_flop_schedule,
    )

    with torch.no_grad():
        feat_a = encode_gte_text(list(texts), gte[0], gte[1], device=device)
    probes = [
        tok(s, add_special_tokens=False)["input_ids"] for s in DEFAULT_PROBE_SUFFIXES
    ]
    neutral = tok(NEUTRAL_BASELINE_TEXT, add_special_tokens=False)["input_ids"]
    rows_b, rows_c = [], []
    flop_checks = 0
    for text in texts:
        d = tok(text, add_special_tokens=False)["input_ids"][:EXP1_DESC_MAX_TOKENS]
        base = build_length_matched_neutral_ids(d, neutral)
        with torch.no_grad():
            fb, acct_b = extract_active_probe_contrast_features(
                model, d, base, probes, tap_layers=tap_layers, device=device
            )
            fc, acct_c = extract_passive_parent_features_flop_matched(
                model,
                d,
                probes,
                tap_layers=tap_layers,
                pad_token_id=int(tok.pad_token_id),
                device=device,
            )
        verify_matched_parent_flop_schedule(acct_b, acct_c)
        flop_checks += 1
        rows_b.append(fb.reshape(-1).double().cpu())
        rows_c.append(fc.reshape(-1).double().cpu())
    return {
        "features": {
            ARM_A_GTE_TEXT: feat_a.double().cpu(),
            ARM_B_MUAT_ACTIVE_PROBE: torch.stack(rows_b),
            ARM_C_PASSIVE_PARENT: torch.stack(rows_c),
        },
        "flop_matched_checks": flop_checks,
    }


def build_exp1_arm_inputs(
    feats: Mapping[str, Any],
    train_idx: Sequence[int],
    eval_idx: Sequence[int],
    train_ids: Sequence[str],
    *,
    seed: int,
) -> dict[str, Any]:
    """Frozen train-only projections for A, C, B plus the N1/N2 nulls."""
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        ARM_A_GTE_TEXT,
        MEDIUM_ARMS,
        build_exp1_null_arm_inputs,
        project_arm_features,
    )

    inputs: dict[str, Any] = {}
    for arm in MEDIUM_ARMS:
        raw = feats[arm]
        inputs[arm] = project_arm_features(
            raw[list(train_idx)], raw[list(eval_idx)], fit_ids=train_ids, seed=seed
        )
    inputs.update(build_exp1_null_arm_inputs(inputs[ARM_A_GTE_TEXT], seed=seed + 11))
    return inputs


def _strip_models(doc: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in doc.items() if k != "_models"}


def _dev_input_ids(tok: Any, task: Mapping[str, Any], device: str) -> Any:
    import torch

    seqs = [
        tok(
            format_sni_prompt(task["definition"], ex["input"]) + " " + ex["target"],
            add_special_tokens=False,
        )["input_ids"]
        for ex in task["examples"][:EXP1_N_DEV_EXAMPLES]
    ]
    width = max(8, min(128, min(len(s) for s in seqs)))
    return torch.tensor([s[:width] for s in seqs], dtype=torch.long, device=device)


def train_exp1_lora_bank(
    model: Any,
    tok: Any,
    tasks: Mapping[str, Mapping[str, Any]],
    order: Sequence[str],
    recipe: Any,
    run_dir: Path,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """One LoRA per task (identical recipe/budget); returns the unwrapped parent."""
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        export_peft_adapter_dir,
    )

    peft_model = wrap_peft_lora(model, recipe)
    first = EXP1_N_DEV_EXAMPLES + EXP1_N_SUPPORT_EXAMPLES
    bank: dict[str, Any] = {}
    receipts: dict[str, Any] = {}
    for i, name in enumerate(order):
        task = tasks[name]
        pairs = [
            (format_sni_prompt(task["definition"], ex["input"]), " " + ex["target"])
            for ex in task["examples"][first:]
        ]
        rec = train_lora_on_pairs(
            peft_model,
            tok,
            pairs,
            steps=EXP1_LORA_STEPS,
            lr=EXP1_LORA_LR,
            batch_size=EXP1_LORA_BATCH,
            max_len=EXP1_MAX_SEQ_LEN,
            seed=EXP1_SEED + i,
        )
        adapter = adapter_from_peft_model(peft_model)
        out_dir = resolve_child(run_dir, f"bank/{_file_safe(name)}")
        exp = export_peft_adapter_dir(
            adapter,
            out_dir,
            recipe=recipe,
            base_model_name_or_path=recipe.parent_repo_id,
        )
        bank[name] = adapter
        receipts[name] = {**rec, "export": exp, "n_pairs": len(pairs)}
    parent = peft_model.unload()
    parent.eval()
    for p in parent.parameters():
        p.requires_grad_(False)
    return parent, bank, receipts


def _gate_codes_suite(
    *,
    codes_train: Any,
    codes_eval: Any,
    train_adapters: Sequence[Any],
    eval_adapters: Sequence[Any],
    stats: Any,
    hyper_kwargs: Mapping[str, Any],
    train_config: Any,
    device: str,
    functional_recovery_fn: Any = None,
) -> dict[str, Any]:
    """Train one HyperModulator on given codes and run the anti-collapse gate."""
    import torch

    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        T2LHyperModulator,
        combine_adapters,
        compute_cross_cosine_matrix,
        deterministic_derangement,
        evaluate_anti_collapse_alignment_gate,
        normalized_action_error,
        predict_adapters,
        summarize_functional_recovery,
        train_t2l_hypermodulator,
    )

    torch.manual_seed(int(train_config.seed))
    hyper = T2LHyperModulator(**dict(hyper_kwargs)).to(device)
    summary = train_t2l_hypermodulator(
        hyper, codes_train, list(train_adapters), stats, train_config
    )
    preds = predict_adapters(hyper, codes_eval, stats)
    mean_ad = combine_adapters(
        list(train_adapters), [1.0 / len(train_adapters)] * len(train_adapters)
    )
    gate = evaluate_anti_collapse_alignment_gate(
        compute_cross_cosine_matrix(preds, list(eval_adapters)),
        compute_cross_cosine_matrix(preds, preds),
        action_errors=[
            normalized_action_error(p, t)
            for p, t in zip(preds, eval_adapters, strict=True)
        ],
        train_mean_action_errors=[
            normalized_action_error(mean_ad, t) for t in eval_adapters
        ],
        functional_recovery=summarize_functional_recovery(
            functional_recovery_fn, preds, list(eval_adapters)
        ),
        derangement=deterministic_derangement(len(eval_adapters), 7),
        metric_label="identity",
    )
    return {"gate": gate, "train": summary}


def run_stratum_1b(
    model: Any,
    tok: Any,
    *,
    train_adapters: Sequence[Any],
    eval_adapters: Sequence[Any],
    train_ids: Sequence[str],
    stats: Any,
    hyper_kwargs: Mapping[str, Any],
    train_config: Any,
    tap_layers: Sequence[int],
    device: str,
    functional_recovery_fn: Any = None,
) -> dict[str, Any]:
    """Adapter-in-hand reconstruction through four matched-bit bottlenecks."""
    import torch

    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        DEFAULT_PROBE_SUFFIXES,
        NEUTRAL_BASELINE_TEXT,
        PINNED_TASK_EMB_DIM,
        STRATUM_1B,
        AdapterCodeBottleneck,
        ProbePanel,
        blackbox_logprob_shift_features,
        build_stratum_record,
        internal_hidden_logit_shift_features,
        make_effective_delta_w_sketch_fn,
        require_bottleneck_code,
        verify_matched_bottleneck_budgets,
        whitebox_factor_probe_features,
    )

    prompts = tuple(
        tuple(tok(NEUTRAL_BASELINE_TEXT + s, add_special_tokens=False)["input_ids"])
        for s in DEFAULT_PROBE_SUFFIXES
    )
    readout_words = (" the", " yes", " no", " 1", " 0", " a", " is", " not")
    readout = tuple(
        int(tok(w, add_special_tokens=False)["input_ids"][0]) for w in readout_words
    )
    panel = ProbePanel(
        prompt_ids=prompts, readout_token_ids=readout, tap_layers=tuple(tap_layers)
    )
    encoders = [
        AdapterCodeBottleneck(
            "blackbox_logprob_shift",
            blackbox_logprob_shift_features,
            code_dim=PINNED_TASK_EMB_DIM,
            requires_internal_activations=False,
        ),
        AdapterCodeBottleneck(
            "internal_hidden_logit_shift",
            internal_hidden_logit_shift_features,
            code_dim=PINNED_TASK_EMB_DIM,
            requires_internal_activations=True,
        ),
        AdapterCodeBottleneck(
            "whitebox_factor_probe",
            whitebox_factor_probe_features,
            code_dim=PINNED_TASK_EMB_DIM,
            requires_internal_activations=True,
        ),
        AdapterCodeBottleneck(
            "effective_delta_w_sketch",
            make_effective_delta_w_sketch_fn(seed=EXP1_SEED),
            code_dim=PINNED_TASK_EMB_DIM,
            requires_internal_activations=False,
        ),
    ]
    budgets = verify_matched_bottleneck_budgets(encoders)
    out: dict[str, Any] = {"budgets": budgets, "panel_sha256": panel.sha256()}
    for enc in encoders:
        enc.fit_projection(
            model, train_adapters, panel, fit_ids=train_ids, seed=EXP1_SEED
        )

        def _codes(ads: Sequence[Any], enc: Any = enc) -> Any:
            rows = [require_bottleneck_code(enc.encode(model, a, panel)) for a in ads]
            return torch.stack(rows).float()

        with torch.no_grad():
            tr = _codes(train_adapters)
            ev = _codes(eval_adapters)
        out[enc.encoder_id] = _gate_codes_suite(
            codes_train=tr,
            codes_eval=ev,
            train_adapters=train_adapters,
            eval_adapters=eval_adapters,
            stats=stats,
            hyper_kwargs=hyper_kwargs,
            train_config=train_config,
            device=device,
            functional_recovery_fn=functional_recovery_fn,
        )
    return build_stratum_record(STRATUM_1B, out)


def verify_peft_reload_parity(
    model: Any,
    adapter: Mapping[str, Any],
    recipe: Any,
    out_dir: Path,
    probe_ids: Any,
) -> dict[str, Any]:
    """Exported PEFT dir reloaded with `peft` must match the merged forward."""
    import torch
    from peft import PeftModel

    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        export_peft_adapter_dir,
        temporarily_merged_adapter,
    )

    exp = export_peft_adapter_dir(
        adapter, out_dir, recipe=recipe, base_model_name_or_path=recipe.parent_repo_id
    )
    with torch.no_grad(), temporarily_merged_adapter(model, adapter):
        merged = model(input_ids=probe_ids).logits.float()
    peft_model = PeftModel.from_pretrained(model, str(out_dir))
    peft_model.eval()
    with torch.no_grad():
        reloaded = peft_model(input_ids=probe_ids).logits.float()
    peft_model.unload()
    diff = float((merged - reloaded).abs().max())
    scale = float(merged.abs().max().clamp_min(1e-6))
    rel = diff / scale
    if not math.isfinite(rel) or rel > 2e-2:
        raise RuntimeError(f"PEFT_RELOAD_PARITY_FAILED: rel max diff {rel:.3e}")
    return {"export": exp, "max_abs_diff": diff, "rel_max_diff": rel}


def run_sealed_downstream(
    model: Any,
    tok: Any,
    gte: tuple[Any, Any],
    *,
    suite: Mapping[str, Any],
    inputs: Mapping[str, Any],
    unlocked_arms: Sequence[str],
    tap_layers: Sequence[int],
    revisions: Mapping[str, str],
    device: str,
) -> dict[str, Any]:
    """Freeze, then open ARC-Challenge and GSM8K once each (100 items)."""
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        ARM_N0_ORIGIN_NOOP,
        SealedDownstreamBenchmarkVault,
        canonical_json_sha256,
        exact_paired_permutation_pvalue,
        predict_adapters,
        summarize_generation_accounting,
    )

    models = suite["_models"]
    descs = SEALED_BENCHMARK_DESCRIPTIONS
    media = compute_exp1_media(
        model, tok, gte, [descs[b] for b in sorted(descs)], tap_layers=tap_layers,
        device=device,
    )["features"]
    bench_adapters: dict[str, dict[str, Any]] = {}
    digests: dict[str, str] = {}
    for arm in unlocked_arms:
        codes = inputs[arm].projection(media[arm].float())
        preds = predict_adapters(models["hypermods"][arm], codes, models["stats"])
        for bench, ad in zip(sorted(descs), preds, strict=True):
            bench_adapters.setdefault(bench, {})[arm] = ad
            digests[f"{arm}:{bench}"] = adapter_digest(ad)
    frozen = canonical_json_sha256(digests)

    def _loader(ds: str, cfg: str | None, sub: str) -> Any:
        def _load() -> list[dict[str, Any]]:
            rows = stream_hf_rows(
                ds, cfg, "test", EXP1_SEALED_ITEMS, revision=revisions[ds], role="eval"
            )
            return [build_panel_item(sub, r, i) for i, r in enumerate(rows)]

        return _load

    vault = SealedDownstreamBenchmarkVault(
        {
            "ARC-Challenge": _loader("allenai/ai2_arc", "ARC-Challenge", "ARC"),
            "GSM8K": _loader("openai/gsm8k", "main", "GSM8K"),
        }
    )
    vault.freeze(frozen)
    out: dict[str, Any] = {"frozen_sha256": frozen, "benchmarks": {}}
    records: list[Any] = []
    for bench in sorted(descs):
        panel = vault.open_once(bench)
        base = evaluate_arm_on_panel(model, tok, panel, ARM_N0_ORIGIN_NOOP)
        records += base["records"]
        bench_doc: dict[str, Any] = {
            ARM_N0_ORIGIN_NOOP: {"accuracy": _mean_scores(base["scores"])}
        }
        for arm in unlocked_arms:
            ar = evaluate_arm_on_panel(
                model, tok, panel, arm, adapter=bench_adapters[bench][arm]
            )
            records += ar["records"]
            diffs = [
                float(ar["scores"][str(it["item_id"])])
                - float(base["scores"][str(it["item_id"])])
                for it in panel
            ]
            bench_doc[arm] = {
                "accuracy": _mean_scores(ar["scores"]),
                "paired_vs_n0": exact_paired_permutation_pvalue(diffs),
            }
        out["benchmarks"][bench] = bench_doc
    out["generation_accounting"] = summarize_generation_accounting(records)
    out["vault_access_log"] = vault.access_log
    return out


def _mean_scores(scores: Mapping[str, float | None]) -> float:
    vals = [float(v) for v in scores.values() if v is not None]
    if len(vals) != len(scores):
        raise RuntimeError("Unscored items remain.")
    return math.fsum(vals) / len(vals)


def run_exp1_pipeline(
    *,
    run_id: str,
    parent_repo_id: str,
    recipe: Any,
    tasks: Mapping[str, Mapping[str, Any]],
    bank: Mapping[str, Any] | None,
    score_sealed: bool,
    confirm_over_2b: bool,
    revisions: dict[str, str],
) -> dict[str, Any]:
    """Experiment 1 on one parent; `bank=None` trains the same-recipe bank."""
    import torch

    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        ARM_N0_ORIGIN_NOOP,
        GTE_TEXT_ENCODER_REPO_ID,
        MEDIUM_ARMS,
        STRATUM_1A,
        STRATUM_1A_SUPP,
        HyperTrainConfig,
        StreamingInputSecondMoment,
        TaskRecord,
        assert_gpu_model_authorized,
        assert_no_automatic_full_eval,
        assign_exp1_eval_buckets,
        build_stratum_record,
        compose_stratum_condition_text,
        compute_train_only_zscore_stats,
        fingerprint_text,
        functional_recovery_on_dev_prompts,
        predict_adapters,
        run_exp1_arm_suite,
        run_exp1_loss_followup,
        select_winning_medium,
        stage1c_fit_guard,
    )

    t0 = time.time()
    device = "cuda"
    assert_no_automatic_full_eval({"full_eval": False, "eval_on_benchmarks": False})
    run_dir = resolve_volume_run_dir(run_id, create=True)
    revisions[parent_repo_id] = resolve_hub_revision(parent_repo_id, repo_type="model")
    revisions[GTE_TEXT_ENCODER_REPO_ID] = resolve_hub_revision(
        GTE_TEXT_ENCODER_REPO_ID, repo_type="model"
    )
    model, tok = load_causal_lm(parent_repo_id, revisions[parent_repo_id])
    auth = assert_gpu_model_authorized(
        parent_repo_id, count_params(model), confirm_over_2b=confirm_over_2b
    )
    n_layers = int(model.config.num_hidden_layers)
    taps = _tap_layers(n_layers)

    # Buckets: held-out source groups (closed under derivative links) + val.
    counts: dict[str, int] = {}
    for t in tasks.values():
        counts[t["source_group_id"]] = counts.get(t["source_group_id"], 0) + 1
    heldout_groups = draw_heldout_source_groups(
        counts, SNI_DERIVATIVE_LINKS, min_tasks=EXP1_MIN_HELDOUT_TASKS, seed=EXP1_SEED
    )
    hg = set(heldout_groups)
    candidates = sorted(
        (n for n, t in tasks.items() if t["source_group_id"] not in hg),
        key=lambda n: hashlib.sha256(f"val:{EXP1_SEED}:{n}".encode()).hexdigest(),
    )
    val_ids = candidates[:EXP1_N_VAL_TASKS]
    records = [
        TaskRecord(
            task_id=n,
            source_group_id=t["source_group_id"],
            descriptions=(t["definition"],),
            example_texts=tuple(
                f"{ex['input']}\n{ex['target']}" for ex in t["examples"]
            ),
        )
        for n, t in sorted(tasks.items())
    ]
    buckets = assign_exp1_eval_buckets(
        records,
        task_disjoint_val_ids=val_ids,
        heldout_source_groups=heldout_groups,
        derivative_links=SNI_DERIVATIVE_LINKS,
        sealed_downstream_benchmarks=tuple(sorted(SEALED_BENCHMARK_DESCRIPTIONS)),
        n_train_descriptions=1,
    )
    train_ids = list(buckets.train_task_ids)
    order = [
        *train_ids,
        *buckets.task_disjoint_val,
        *buckets.source_group_disjoint_heldout,
    ]
    index = {n: i for i, n in enumerate(order)}

    with stage1c_fit_guard():
        if bank is None:
            model, bank, bank_receipts = train_exp1_lora_bank(
                model, tok, tasks, order, recipe, run_dir
            )
        else:
            bank_receipts = {"source": "public_lol_adapters", "n": len(bank)}
        paths = sorted(next(iter(bank.values())))
        with StreamingInputSecondMoment(model, paths) as sm, torch.no_grad():
            for n in train_ids:
                ex = tasks[n]["examples"][-1]
                ids = tok(
                    format_sni_prompt(tasks[n]["definition"], ex["input"]),
                    add_special_tokens=False,
                    return_tensors="pt",
                )["input_ids"][:, :EXP1_MAX_SEQ_LEN].to(device)
                model(input_ids=ids)
        sigmas_fit = sm.sigmas()
        stats = compute_train_only_zscore_stats(
            [bank[n] for n in train_ids], fit_ids=train_ids
        )

    gte = load_gte_encoder(revisions[GTE_TEXT_ENCODER_REPO_ID], device)
    hyper_kwargs = _hyper_kwargs_for(model, recipe, n_layers)
    cfg = HyperTrainConfig(steps=EXP1_HYPER_STEPS, seed=EXP1_SEED, batch_size=32)
    dev_ids = {n: _dev_input_ids(tok, tasks[n], device) for n in order}

    def _media(texts: Mapping[str, str]) -> dict[str, Any]:
        return compute_exp1_media(
            model, tok, gte, [texts[n] for n in order], tap_layers=taps, device=device
        )

    def _suite(media: Mapping[str, Any], eval_names: Sequence[str]) -> dict[str, Any]:
        inputs = build_exp1_arm_inputs(
            media["features"],
            [index[n] for n in train_ids],
            [index[n] for n in eval_names],
            train_ids,
            seed=EXP1_SEED,
        )

        def _func(i: int, pred: Any, true: Any) -> Mapping[str, float]:
            return functional_recovery_on_dev_prompts(
                model, pred, true, dev_ids[eval_names[i]]
            )

        suite = run_exp1_arm_suite(
            arm_inputs=inputs,
            train_adapters=[bank[n] for n in train_ids],
            eval_adapters=[bank[n] for n in eval_names],
            train_ids=train_ids,
            hyper_kwargs=hyper_kwargs,
            train_config=cfg,
            sigmas_fit=sigmas_fit,
            functional_recovery_fn=_func,
            device=device,
            keep_models=True,
        )
        return {"inputs": inputs, "media_flop_checks": media["flop_matched_checks"],
                "suite": suite}

    text_1a = {
        n: compose_stratum_condition_text(tasks[n]["definition"], STRATUM_1A)
        for n in order
    }
    media_1a = _media(text_1a)
    val_run = _suite(media_1a, list(buckets.task_disjoint_val))
    held_run = _suite(media_1a, list(buckets.source_group_disjoint_heldout))
    winner = select_winning_medium(val_run["suite"])
    result: dict[str, Any] = {
        "bank_receipts": bank_receipts,
        "buckets": {
            "heldout_source_groups": list(buckets.heldout_source_groups),
            "n_train": len(train_ids),
            "seen_tasks_unseen_descriptions": len(
                buckets.seen_tasks_unseen_descriptions
            ),
            "source_group_disjoint_heldout": list(
                buckets.source_group_disjoint_heldout
            ),
            "task_disjoint_val": list(buckets.task_disjoint_val),
        },
        "gpu_authorization": auth,
        "parent_repo_id": parent_repo_id,
        "recipe_label": recipe.label,
        "strata": {
            STRATUM_1A: build_stratum_record(
                STRATUM_1A,
                {
                    "heldout": _strip_models(held_run["suite"]),
                    "val": _strip_models(val_run["suite"]),
                },
            )
        },
        "tap_layers": taps,
        "winner_on_val": winner,
    }

    held_names = list(buckets.source_group_disjoint_heldout)

    def _held_func(i: int, pred: Any, true: Any) -> Mapping[str, float]:
        return functional_recovery_on_dev_prompts(
            model, pred, true, dev_ids[held_names[i]]
        )

    # 1C_loss: fixed winning medium, three pinned losses, held-out bucket.
    if winner["winner"] is not None:
        result["strata"]["1C_loss"] = run_exp1_loss_followup(
            winner_inputs=held_run["inputs"][winner["winner"]],
            train_adapters=[bank[n] for n in train_ids],
            eval_adapters=[bank[n] for n in buckets.source_group_disjoint_heldout],
            train_ids=train_ids,
            hyper_kwargs=hyper_kwargs,
            train_config=cfg,
            sigmas_fit=sigmas_fit,
            functional_recovery_fn=_held_func,
            device=device,
        )
        w_model = held_run["suite"]["_models"]["hypermods"][winner["winner"]]
        pred0 = predict_adapters(
            w_model,
            held_run["inputs"][winner["winner"]].eval_codes[:1],
            held_run["suite"]["_models"]["stats"],
        )[0]
        held0 = buckets.source_group_disjoint_heldout[0]
        result["peft_reload_parity"] = verify_peft_reload_parity(
            model, pred0, recipe, resolve_child(run_dir, "peft_parity"), dev_ids[held0]
        )

    # 1A_supp: descriptions plus 8 support prompts (disjoint from dev prompts).
    supp_texts = {}
    for n in order:
        ex = tasks[n]["examples"]
        dev_fps = [
            fingerprint_text(e["input"]).norm_sha256 for e in ex[:EXP1_N_DEV_EXAMPLES]
        ]
        lo = EXP1_N_DEV_EXAMPLES
        support = [e["input"] for e in ex[lo : lo + EXP1_N_SUPPORT_EXAMPLES]]
        supp_texts[n] = compose_stratum_condition_text(
            tasks[n]["definition"],
            STRATUM_1A_SUPP,
            support_prompts=support,
            test_prompt_fingerprints=dev_fps,
        )
    supp_run = _suite(_media(supp_texts), list(buckets.source_group_disjoint_heldout))
    result["strata"][STRATUM_1A_SUPP] = build_stratum_record(
        STRATUM_1A_SUPP, {"heldout": _strip_models(supp_run["suite"])}
    )

    # 1B: adapter-in-hand reconstruction / compression (never zero-shot).
    result["strata"]["1B"] = run_stratum_1b(
        model,
        tok,
        train_adapters=[bank[n] for n in train_ids],
        eval_adapters=[bank[n] for n in buckets.source_group_disjoint_heldout],
        train_ids=train_ids,
        stats=stats,
        hyper_kwargs=hyper_kwargs,
        train_config=cfg,
        tap_layers=taps,
        device=device,
        functional_recovery_fn=_held_func,
    )

    # Sealed downstream: only gate-unlocked media (and N0), only on request.
    unlocked = [
        a
        for a in MEDIUM_ARMS
        if held_run["suite"]["arms"][a]["benchmark_scoring_unlocked"]
    ]
    result["sealed_unlocked_arms"] = unlocked
    if score_sealed and unlocked:
        for ds in ("allenai/ai2_arc", "openai/gsm8k"):
            revisions[ds] = resolve_hub_revision(ds, repo_type="dataset")
        result["sealed_downstream"] = run_sealed_downstream(
            model,
            tok,
            gte,
            suite=held_run["suite"],
            inputs=held_run["inputs"],
            unlocked_arms=unlocked,
            tap_layers=taps,
            revisions=revisions,
            device=device,
        )
    else:
        result["sealed_downstream"] = {
            "status": "NOT_OPENED",
            "reason": "flag_not_set" if unlocked else "no_arm_unlocked",
            "n0_arm": ARM_N0_ORIGIN_NOOP,
        }
    result["revisions"] = dict(sorted(revisions.items()))
    result["elapsed_sec"] = round(time.time() - t0, 3)
    write_json_atomic(resolve_child(run_dir, "exp1_results.json"), result)
    stage1c_volume.commit()
    return result


# ---------------------------------------------------------------------------
# Experiment 2: generalist via protected dictionary + hull-projected utopia
# ---------------------------------------------------------------------------

EXP2_ROSTER_SCHEMA = "muat_stage1c_exp2_roster_v1"
EXP2_SOURCE_FIELDS: tuple[str, ...] = (
    "dataset_id",
    "config",
    "split",
    "prompt_field",
    "response_field",
)
EXP2_PAIRS_PER_STATE = 512
EXP2_MIN_FAMILY_ROWS = 256
EXP2_SIGMA_D_PROMPTS = 32
EXP2_N_VAL_PER_SUB = 8
EXP2_N_TEST_PER_SUB = 16
EXP2_LORA_BATCH = 8
EXP2_MT_LORA_BATCH = 32
EXP2_MAX_SEQ_LEN = 512
EXP2_TA_LAMBDA = 0.5
EXP2_PROTECT_MINORITY_WEIGHT = 0.25
EXP2_TOKEN_MATCH_REL_TOL = 0.02


def validate_exp2_roster(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed roster check: schema, pillars, splits, disjoint families."""
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import PILLARS

    if doc.get("schema_version") != EXP2_ROSTER_SCHEMA:
        raise ValueError(f"EXP2_ROSTER_SCHEMA: expected {EXP2_ROSTER_SCHEMA}")
    fams = list(doc.get("families") or [])
    ids = [str(f.get("family_id")) for f in fams]
    groups = [str(f.get("source_group_id")) for f in fams]
    if len(set(ids)) != len(ids) or len(set(groups)) != len(groups):
        raise ValueError("EXP2_ROSTER: family ids and source groups must be unique")
    for f in fams:
        if f.get("pillar") not in PILLARS:
            raise ValueError(f"EXP2_ROSTER: bad pillar in {f.get('family_id')}")
        for key in EXP2_SOURCE_FIELDS:
            if key not in f:
                raise ValueError(f"EXP2_ROSTER: {f.get('family_id')} lacks {key}")
        if str(f["split"]).lower() in ("test", "eval"):
            raise ValueError(f"EXP2_ROSTER: {f['family_id']} uses a test split")
    probes = dict(doc.get("probe_sources") or {})
    if set(probes) != set(PILLARS):
        raise ValueError("EXP2_ROSTER: probe_sources must cover every pillar")
    for pillar, src in probes.items():
        for key in EXP2_SOURCE_FIELDS:
            if key not in src:
                raise ValueError(f"EXP2_ROSTER: probe source {pillar} lacks {key}")
        if str(src["split"]).lower() in ("test", "eval"):
            raise ValueError(f"EXP2_ROSTER: probe source {pillar} uses a test split")
    per_pillar = {p: sum(1 for f in fams if f["pillar"] == p) for p in PILLARS}
    return {"families_per_pillar": per_pillar, "n_families": len(fams)}


def _pairs_from_source(
    src: Mapping[str, Any], n: int, revisions: dict[str, str]
) -> list[tuple[str, str]]:
    ds = str(src["dataset_id"])
    revisions.setdefault(ds, resolve_hub_revision(ds, repo_type="dataset"))
    pairs = []
    for row in stream_hf_rows(
        ds, src.get("config"), str(src["split"]), n * 2, revision=revisions[ds],
        role="fit",
    ):
        p = str(row.get(src["prompt_field"]) or "").strip()
        r = row.get(src["response_field"])
        r_s = str(r[0] if isinstance(r, list) and r else r or "").strip()
        if p and r_s:
            pairs.append((p, r_s))
        if len(pairs) >= n:
            break
    return pairs


def _state_pairs(
    state: Any,
    pack_families: Mapping[str, Any],
    family_rows: Mapping[str, Sequence[tuple[str, str]]],
    *,
    seed: int,
) -> list[tuple[str, str]]:
    """Mixture by counts: `round(w_p * N)` rows from the pack's pillar family."""
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import PILLARS

    out: list[tuple[str, str]] = []
    for pillar, w in zip(PILLARS, state.weights, strict=True):
        k = round(float(w) * EXP2_PAIRS_PER_STATE)
        if k <= 0:
            continue
        rows = list(family_rows[pack_families[pillar].family_id])
        random.Random(f"{seed}:{state.state_id}:{pillar}").shuffle(rows)
        out += rows[:k]
    return out


def _sha_pairs(pairs: Iterable[tuple[str, str]], which: int) -> str:
    h = hashlib.sha256()
    for item in sorted(p[which] for p in pairs):
        h.update(item.encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def exp2_bank_phase(run_dir: Path, roster: Mapping[str, Any]) -> dict[str, Any]:
    """Train all 64 state adapters (8 packs x 8 states) and save fit indices."""
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        PILLARS,
        QWEN_PARENT_REPO_ID,
        QWEN_SAME_RECIPE,
        SourceFamily,
        build_eight_pack_design,
        build_one_way_digest_index,
        count_independent_n,
        stage1c_fit_guard,
    )

    roster_audit = validate_exp2_roster(roster)
    fams = [
        SourceFamily(str(f["family_id"]), str(f["pillar"]), str(f["source_group_id"]))
        for f in roster["families"]
    ]
    design = build_eight_pack_design(fams)
    if not design.fully_powered:
        raise RuntimeError(f"EXP2_DESIGN_UNDERPOWERED: {design.shortfall_reason}")
    by_id = {str(f["family_id"]): f for f in roster["families"]}
    revisions: dict[str, str] = {}
    revisions[QWEN_PARENT_REPO_ID] = resolve_hub_revision(
        QWEN_PARENT_REPO_ID, repo_type="model"
    )
    with stage1c_fit_guard():
        family_rows = {}
        for fam in fams:
            rows = _pairs_from_source(by_id[fam.family_id], EXP2_STATE_ROWS, revisions)
            if len(rows) < EXP2_MIN_FAMILY_ROWS:
                raise RuntimeError(
                    f"EXP2_FAMILY_SHORTFALL: {fam.family_id} has {len(rows)} rows"
                )
            family_rows[fam.family_id] = rows
        probe: dict[str, Any] = {"p_cap": {}, "p_probe": {}}
        for pillar in PILLARS:
            n = EXP2_PROBE_ITEMS_PER_PILLAR
            rows = _pairs_from_source(roster["probe_sources"][pillar], 2 * n, revisions)
            if len(rows) < 2 * n:
                raise RuntimeError(f"EXP2_PROBE_SHORTFALL: {pillar} has {len(rows)}")
            probe["p_probe"][pillar] = rows[:n]
            probe["p_cap"][pillar] = rows[n : 2 * n]
        model, tok = load_causal_lm(QWEN_PARENT_REPO_ID, revisions[QWEN_PARENT_REPO_ID])
        peft_model = wrap_peft_lora(model, QWEN_SAME_RECIPE)
        receipts: dict[str, Any] = {}
        state_pairs: dict[str, list[tuple[str, str]]] = {}
        for i, state in enumerate(design.states):
            pack_fams = {f.pillar: f for f in design.packs[state.pack]}
            pairs = _state_pairs(state, pack_fams, family_rows, seed=EXP1_SEED)
            chat_pairs = [(chat_prompt(tok, p), r) for p, r in pairs]
            rec = train_lora_on_pairs(
                peft_model,
                tok,
                chat_pairs,
                steps=EXP2_STATE_LORA_STEPS,
                lr=EXP2_STATE_LORA_LR,
                batch_size=EXP2_LORA_BATCH,
                max_len=EXP2_MAX_SEQ_LEN,
                seed=EXP1_SEED + 1000 + i,
            )
            ad = adapter_from_peft_model(peft_model)
            sha = save_adapter(
                ad, resolve_child(run_dir, f"bank/{_file_safe(state.state_id)}.st")
            )
            receipts[state.state_id] = {
                **rec,
                "accepted_label_sha256": _sha_pairs(pairs, 1),
                "adapter_sha256": sha,
                "n_pairs": len(pairs),
                "prompt_set_sha256": _sha_pairs(pairs, 0),
            }
            state_pairs[state.state_id] = pairs
    d_fit_texts = [f"{p}\n{r}" for rows in family_rows.values() for p, r in rows]
    p_texts = [
        f"{p}\n{r}"
        for part in ("p_probe", "p_cap")
        for rows in probe[part].values()
        for p, r in rows
    ]
    write_json_atomic(
        resolve_child(run_dir, "exp2_d_fit_index.json"),
        build_one_way_digest_index(d_fit_texts),
    )
    write_json_atomic(
        resolve_child(run_dir, "exp2_p_probe_index.json"),
        build_one_way_digest_index(p_texts),
    )
    write_json_atomic(resolve_child(run_dir, "exp2_probe_sets.json"), probe)
    write_json_atomic(
        resolve_child(run_dir, "exp2_state_pairs.json"),
        {k: [list(x) for x in v] for k, v in state_pairs.items()},
    )
    design_doc = {
        "families_available_per_pillar": dict(design.families_available_per_pillar),
        "fully_powered": design.fully_powered,
        "independent_n": count_independent_n(design.states),
        "n_packs_effective": design.n_packs_effective,
        "packs": [[f.family_id for f in pack] for pack in design.packs],
        "states": [
            {
                "is_blind_reference": s.is_blind_reference,
                "kind": s.kind,
                "pack": s.pack,
                "state_id": s.state_id,
                "weights": list(s.weights),
            }
            for s in design.states
        ],
    }
    doc = {
        "bank_receipts": receipts,
        "design": design_doc,
        "revisions": revisions,
        "roster_audit": roster_audit,
        "roster_sha256": hashlib.sha256(
            json.dumps(roster, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
    write_json_atomic(resolve_child(run_dir, "exp2_bank.json"), doc)
    stage1c_volume.commit()
    return {k: v for k, v in doc.items() if k != "bank_receipts"} | {
        "n_states_trained": len(receipts)
    }


def _rebuild_design(roster: Mapping[str, Any]) -> Any:
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        SourceFamily,
        build_eight_pack_design,
    )

    fams = [
        SourceFamily(str(f["family_id"]), str(f["pillar"]), str(f["source_group_id"]))
        for f in roster["families"]
    ]
    return build_eight_pack_design(fams)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _probe_pairs(doc: Mapping[str, Any], part: str) -> dict[str, list[tuple[str, str]]]:
    return {p: [(a, b) for a, b in rows] for p, rows in doc[part].items()}


def _second_moment(
    model: Any, tok: Any, paths: Sequence[str], prompts: Sequence[str]
) -> Any:
    import torch

    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        StreamingInputSecondMoment,
    )

    dev = next(model.parameters()).device
    with StreamingInputSecondMoment(model, paths) as sm, torch.no_grad():
        for p in prompts:
            ids = tok(chat_prompt(tok, p), return_tensors="pt")["input_ids"]
            model(input_ids=ids[:, :EXP2_MAX_SEQ_LEN].to(dev))
    return sm.sigmas()


def exp2_shared_phase(run_dir: Path, roster: Mapping[str, Any]) -> dict[str, Any]:
    """Panels, protected dictionary, Delta-b tables, fold-free comparators."""
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        EXTERNAL_CHALLENGER_REPO_IDS,
        PILLARS,
        QWEN_PARENT_REPO_ID,
        build_locked_eight_fold_protocol,
        make_effective_delta_w_sketch_fn,
        pack_heldout_capability_prediction,
        stage1c_fit_guard,
        stream_protected_operator_dictionary,
        summarize_generation_accounting,
        verify_pinned_stage1b_exclusion_index,
    )

    bank_doc = _read_json(resolve_child(run_dir, "exp2_bank.json"))
    design = _rebuild_design(roster)
    probe = _read_json(resolve_child(run_dir, "exp2_probe_sets.json"))
    state_pairs = _read_json(resolve_child(run_dir, "exp2_state_pairs.json"))
    s1b_root = Path(STAGE1B_MOUNT).resolve(strict=True)
    s1b_path = (s1b_root / STAGE1B_INDEX_RELPATH).resolve(strict=True)
    if s1b_path.parent.parent.parent != s1b_root / "stage1b_runs":
        raise RuntimeError("Stage-1B index path escapes the read-only mount")
    s1b_bytes = s1b_path.read_bytes()
    s1b_audit = verify_pinned_stage1b_exclusion_index(s1b_bytes)
    exclusion = {
        "d_fit": _read_json(resolve_child(run_dir, "exp2_d_fit_index.json")),
        "p_probe": _read_json(resolve_child(run_dir, "exp2_p_probe_index.json")),
        "stage1b_one_way": json.loads(s1b_bytes.decode("utf-8")),
    }
    candidates, panel_revs = load_panel_candidates()
    panels = split_dval_dtest(
        candidates,
        exclusion_indices=exclusion,
        n_val=EXP2_N_VAL_PER_SUB,
        n_test=EXP2_N_TEST_PER_SUB,
    )
    write_json_atomic(
        resolve_child(run_dir, "exp2_panels.json"),
        {"d_test_1c": panels["d_test_1c"], "d_val": panels["d_val"]},
    )
    revisions = dict(bank_doc["revisions"]) | panel_revs
    model, tok = load_causal_lm(QWEN_PARENT_REPO_ID, revisions[QWEN_PARENT_REPO_ID])
    p_probe = _probe_pairs(probe, "p_probe")
    p_cap = _probe_pairs(probe, "p_cap")
    sketch_fn = make_effective_delta_w_sketch_fn(seed=EXP1_SEED)
    with stage1c_fit_guard():
        base_probe = {
            p: mean_reference_logprob(model, tok, p_probe[p]) for p in PILLARS
        }
        base_cap = {p: mean_reference_logprob(model, tok, p_cap[p]) for p in PILLARS}
        first = load_adapter(
            resolve_child(run_dir, f"bank/{_file_safe(design.states[0].state_id)}.st")
        )
        paths = sorted(first)
        sig_prot_p = {
            p: _second_moment(
                model, tok, paths, [q for q, _r in p_probe[p]]
            )
            for p in PILLARS
        }
        delta_b: dict[str, dict[str, list[float]]] = {}
        cap_target: dict[str, float] = {}
        sketches: dict[str, list[float]] = {}
        for state in design.states:
            sid = state.state_id
            raw = load_adapter(resolve_child(run_dir, f"bank/{_file_safe(sid)}.st"))
            minority = [
                p
                for p, w in zip(PILLARS, state.weights, strict=True)
                if w < EXP2_PROTECT_MINORITY_WEIGHT
            ] or list(PILLARS)
            prompts = [p for p, _r in state_pairs[sid][:EXP2_SIGMA_D_PROMPTS]]
            sig_d = _second_moment(model, tok, paths, prompts)

            def _load_layer(path: str, raw: Any = raw, sig_d: Any = sig_d,
                            minority: Sequence[str] = minority) -> Any:
                key = path.rsplit(".", 1)[0]
                sp = sum(sig_prot_p[p][key] for p in minority) / len(minority)
                return raw[path], sig_d[key], sp

            variants: dict[str, dict[str, Any]] = {}
            for layer in stream_protected_operator_dictionary(
                paths, _load_layer, taus=EXP2_TAUS, ridge_lambda=EXP2_RIDGE_LAMBDA
            ):
                lp = layer["path"]
                for t, d in layer["protected"].items():
                    variants.setdefault(f"prot_tau{t:g}", {})[lp] = d
                for t, d in layer["norm_matched"].items():
                    if t > 0:
                        variants.setdefault(f"normmatch_tau{t:g}", {})[lp] = d
            for name, ad in variants.items():
                if name.startswith("prot_"):
                    save_adapter(
                        ad, resolve_child(run_dir, f"dict/{name}/{_file_safe(sid)}.st")
                    )
            delta_b[sid] = {
                "raw": behavior_shift_vector(
                    model, tok, p_probe, base_probe, adapter=raw
                )
            }
            for name, ad in variants.items():
                delta_b[sid][name] = behavior_shift_vector(
                    model, tok, p_probe, base_probe, adapter=ad
                )
            cap = behavior_shift_vector(model, tok, p_cap, base_cap, adapter=raw)
            cap_target[sid] = math.fsum(cap) / len(cap)
            sketches[sid] = [float(x) for x in sketch_fn(None, raw, None).tolist()]
            del sig_d, variants
    folds = build_locked_eight_fold_protocol(design)
    cap_pred = pack_heldout_capability_prediction(
        {
            "behavior_delta_b": {s: v["raw"] for s, v in delta_b.items()},
            "mixture_weights": {s.state_id: list(s.weights) for s in design.states},
            "weight_sketch": sketches,
        },
        cap_target,
        folds,
    )
    # Fold-free comparators on D_val and D_test_1c: parent and challengers.
    arm_results: dict[str, dict[str, Any]] = {}
    for split in ("d_val", "d_test_1c"):
        arm_results[f"base@{split}"] = evaluate_arm_on_panel(
            model, tok, panels[split], f"base@{split}"
        )
    del model
    for repo in EXTERNAL_CHALLENGER_REPO_IDS:
        revisions[repo] = resolve_hub_revision(repo, repo_type="model")
        cm, ct = load_causal_lm(repo, revisions[repo])
        arm = f"external:{repo}"
        arm_results[f"{arm}@d_test_1c"] = evaluate_arm_on_panel(
            cm, ct, panels["d_test_1c"], f"{arm}@d_test_1c"
        )
        del cm, ct
    jobs = [j for ar in arm_results.values() for j in ar["jobs"]]
    judge = invoke_isolated_judge({"jobs": jobs, "run_lcb_canaries": True})
    resolve_code_scores(list(arm_results.values()), judge)
    records = [r for ar in arm_results.values() for r in ar["records"]]
    doc = {
        "capability_prediction": cap_pred,
        "cap_target": cap_target,
        "dedup_audit": panels["dedup_audit"],
        "delta_b": delta_b,
        "fold_free_scores": {k: v["scores"] for k, v in arm_results.items()},
        "generation_accounting": summarize_generation_accounting(records),
        "judge": {k: v for k, v in judge.items() if k != "results"},
        "panel_sizes": {k: len(panels[k]) for k in ("d_val", "d_test_1c")},
        "revisions": revisions,
        "stage1b_index_audit": s1b_audit,
    }
    write_json_atomic(resolve_child(run_dir, "exp2_shared.json"), doc)
    stage1c_volume.commit()
    return {k: v for k, v in doc.items() if k not in ("delta_b", "fold_free_scores")}


def _composite(pm: Mapping[str, float]) -> float:
    return math.fsum(pm.values()) / len(pm)


def _dense_merge(
    adapters: Sequence[Mapping[str, Any]], how: str, seed: int
) -> dict[str, Any]:
    import torch

    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        dare_ties_merge_tensors,
        task_arithmetic_merge_tensors,
        ties_merge_tensors,
    )

    out = {}
    for path in sorted(adapters[0]):
        dense = [ad[path].dense(torch.float32) for ad in adapters]
        if how == "ta":
            out[path] = task_arithmetic_merge_tensors(dense, lam=EXP2_TA_LAMBDA)
        elif how == "ties":
            out[path] = ties_merge_tensors(
                dense, density=EXP2_TIES_DENSITY, lam=EXP2_MERGE_LAMBDA
            )
        elif how == "dare_ties":
            out[path] = dare_ties_merge_tensors(
                dense,
                drop_p=EXP2_DARE_DROP_P,
                density=EXP2_TIES_DENSITY,
                lam=EXP2_MERGE_LAMBDA,
                seed=seed,
            )
        else:
            raise ValueError(how)
    return out


def _knots_merge(adapters: Sequence[Mapping[str, Any]], seed: int) -> dict[str, Any]:
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        knots_align_and_merge,
    )

    return {
        path: knots_align_and_merge(
            [ad[path] for ad in adapters],
            merge="ties",
            lam=EXP2_MERGE_LAMBDA,
            density=EXP2_TIES_DENSITY,
            seed=seed,
        )
        for path in sorted(adapters[0])
    }


def verify_hf_static_reload(
    out_dir: Path, reference: Any, probe_ids: Any
) -> dict[str, Any]:
    """Reload the BF16 export with `from_pretrained`; 0 hooks, exact logits."""
    import torch
    from transformers import AutoModelForCausalLM

    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        assert_zero_peft_hooks,
    )

    fresh = AutoModelForCausalLM.from_pretrained(str(out_dir), dtype=torch.bfloat16)
    fresh.eval()
    hooks = assert_zero_peft_hooks(fresh)
    with torch.no_grad():
        a = fresh(input_ids=probe_ids).logits
        b = reference(input_ids=probe_ids).logits
    if not torch.equal(a, b):
        raise AssertionError("STATIC_RELOAD_PARITY_FAILED")
    return {"exact_logit_parity": True, **hooks}


def exp2_fold_phase(
    run_dir: Path, roster: Mapping[str, Any], fold_index: int
) -> dict[str, Any]:
    """One locked outer fold: Gate 0, eta on dev, test-panel comparators."""
    import torch
    from transformers import AutoModelForCausalLM

    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        GATE0_ABS_TOLERANCE,
        PILLARS,
        QWEN_PARENT_REPO_ID,
        QWEN_SAME_RECIPE,
        TRUST_REGION_ETA_GRID,
        BehavioralKernelRidgeDecoder,
        adapter_cosine,
        build_locked_eight_fold_protocol,
        build_static_hull_sum_and_decoder_adapters,
        classify_recovery_regime,
        combine_adapters,
        compute_compute_matched_mt_lora_steps,
        evaluate_gate0_basis_retention,
        export_static_bf16_checkpoint,
        plan_convex_hull_target,
        select_trust_region_eta_on_dev,
        stage1c_fit_guard,
        summarize_generation_accounting,
        verify_data_matched_mt_lora,
        verify_fold_isolation,
    )

    design = _rebuild_design(roster)
    folds = build_locked_eight_fold_protocol(design)
    if not 0 <= fold_index < len(folds):
        raise ValueError(f"--exp2-fold must be in [0, {len(folds)})")
    fold = folds[fold_index]
    train = list(fold.train_state_ids)
    iso = verify_fold_isolation(
        fold,
        basis_state_ids=train,
        decoder_state_ids=train,
        standardizer_state_ids=train,
        dev_selection_state_ids=fold.dev_state_ids,
    )
    bank_doc = _read_json(resolve_child(run_dir, "exp2_bank.json"))
    shared = _read_json(resolve_child(run_dir, "exp2_shared.json"))
    panels = _read_json(resolve_child(run_dir, "exp2_panels.json"))
    probe = _read_json(resolve_child(run_dir, "exp2_probe_sets.json"))
    state_pairs = _read_json(resolve_child(run_dir, "exp2_state_pairs.json"))
    states = {s.state_id: s for s in design.states}
    db = shared["delta_b"]

    # Gate 0 on training states only; tau* = largest passing tau, else raw.
    gate0 = {}
    for t in EXP2_TAUS:
        name = f"prot_tau{t:g}"
        gate0[name] = evaluate_gate0_basis_retention(
            {s: dict(zip(PILLARS, db[s]["raw"], strict=True)) for s in train},
            {s: dict(zip(PILLARS, db[s][name], strict=True)) for s in train},
        )
    passing = [t for t in EXP2_TAUS if gate0[f"prot_tau{t:g}"]["passed"]]
    variant = f"prot_tau{max(passing):g}" if passing else "raw"

    def _dict_adapter(sid: str) -> dict[str, Any]:
        if variant == "raw":
            return load_adapter(resolve_child(run_dir, f"bank/{_file_safe(sid)}.st"))
        return load_adapter(
            resolve_child(run_dir, f"dict/{variant}/{_file_safe(sid)}.st")
        )

    dictionary = {s: _dict_adapter(s) for s in train}
    train_db = {s: db[s][variant] for s in train}
    with stage1c_fit_guard():
        decoder = BehavioralKernelRidgeDecoder(ridge_lambda=EXP2_DECODER_RIDGE).fit(
            train_db
        )
    model, tok = load_causal_lm(
        QWEN_PARENT_REPO_ID, bank_doc["revisions"][QWEN_PARENT_REPO_ID]
    )
    base_val_scores = shared["fold_free_scores"]["base@d_val"]
    base_val = pillar_means(panels["d_val"], base_val_scores)

    # Eta on the dev panel only (decoder output at the hull-projected utopia).
    dev_arms: dict[float, dict[str, Any]] = {}
    plans: dict[float, Any] = {}
    built: dict[float, dict[str, Any]] = {}
    for eta in TRUST_REGION_ETA_GRID:
        plans[eta] = plan_convex_hull_target(train_db, eta=eta)
        built[eta] = build_static_hull_sum_and_decoder_adapters(
            plans[eta], train_db, decoder, dictionary
        )
        dev_arms[eta] = evaluate_arm_on_panel(
            model, tok, panels["d_val"], f"decoder_eta{eta:g}@d_val",
            adapter=built[eta]["decoder_adapter"],
        )
    dev_judge = invoke_isolated_judge(
        {"jobs": [j for ar in dev_arms.values() for j in ar["jobs"]]}
    )
    resolve_code_scores(list(dev_arms.values()), dev_judge)
    dev_results = {}
    for eta, ar in dev_arms.items():
        pm = pillar_means(panels["d_val"], ar["scores"])
        dev_results[eta] = {
            "dev_composite": _composite(pm),
            "pillar_means": pm,
            "retention_ok": all(
                pm[p] - base_val[p] >= -GATE0_ABS_TOLERANCE for p in PILLARS
            ),
        }
    sel = select_trust_region_eta_on_dev(dev_results)
    result: dict[str, Any] = {
        "dev_results": {f"{k:g}": v for k, v in dev_results.items()},
        "dictionary_variant": variant,
        "eta_selection": sel,
        "fold": fold_index,
        "fold_isolation": iso,
        "gate0": gate0,
    }
    if sel["eta"] is None:
        result["status"] = "NO_ETA_PASSES_RETENTION"
        write_json_atomic(resolve_child(run_dir, f"exp2_fold{fold_index}.json"), result)
        stage1c_volume.commit()
        return result
    eta = float(sel["eta"])
    plan = plans[eta]
    cand = built[eta]
    result["hull_plan"] = {
        "coefficients": plan.coefficients(),
        "fw_duality_gap": plan.fw_duality_gap,
        "origin_weight": plan.origin_weight,
        "target_raw": list(plan.target_raw),
        "utopia_raw": list(plan.utopia_raw),
    }
    result["static_hull_sum_parity"] = cand["parity"]

    # Comparators on D_test_1c (fold-dependent).
    specialists = {}
    for k, pillar in enumerate(PILLARS):
        singles = [s for s in train if states[s].kind == f"single_{_kind_tag(pillar)}"]
        best = max(singles, key=lambda s, k=k: db[s]["raw"][k])
        specialists[pillar] = best
    raw_specs = [
        load_adapter(resolve_child(run_dir, f"bank/{_file_safe(s)}.st"))
        for s in specialists.values()
    ]
    panel = panels["d_test_1c"]
    arms: dict[str, dict[str, Any]] = {}
    arms["decoder_hull"] = evaluate_arm_on_panel(
        model, tok, panel, "decoder_hull", adapter=cand["decoder_adapter"]
    )
    arms["static_hull_sum"] = evaluate_arm_on_panel(
        model, tok, panel, "static_hull_sum", adapter=cand["static_adapter"]
    )
    for pillar, ad in zip(specialists, raw_specs, strict=True):
        name = f"specialist_{pillar}"
        arms[name] = evaluate_arm_on_panel(model, tok, panel, name, adapter=ad)
    for how in ("ta", "ties", "dare_ties"):
        arms[f"merge_{how}"] = evaluate_arm_on_panel(
            model, tok, panel, f"merge_{how}",
            dense=_dense_merge(raw_specs, how, EXP1_SEED + fold_index),
        )
    arms["merge_knots_ties"] = evaluate_arm_on_panel(
        model, tok, panel, "merge_knots_ties",
        adapter=_knots_merge(raw_specs, EXP1_SEED + fold_index),
    )

    # Direct multi-task LoRA: data-matched, then compute-matched.
    receipts = bank_doc["bank_receipts"]
    union = sorted({(p, r) for s in train for p, r in state_pairs[s]})
    target_tokens = sum(int(receipts[s]["token_exposure"]) for s in train)
    bank_budget = {
        "accepted_label_sha256": _sha_pairs(union, 1),
        "alpha": QWEN_SAME_RECIPE.alpha,
        "parent_repo_id": QWEN_SAME_RECIPE.parent_repo_id,
        "prompt_set_sha256": _sha_pairs(union, 0),
        "rank": QWEN_SAME_RECIPE.rank,
        "retention_examples_sha256": "none",
        "target_modules": list(QWEN_SAME_RECIPE.target_modules),
        "teacher_distribution_sha256": "none",
        "token_exposure": target_tokens,
        "tuning_budget_trials": 1,
        "validation_set_sha256": hashlib.sha256(
            json.dumps(sorted(str(i["item_id"]) for i in panels["d_val"])).encode()
        ).hexdigest(),
    }
    mean_tokens = max(1.0, target_tokens / max(
        1, sum(int(receipts[s]["steps"]) * EXP2_LORA_BATCH for s in train)
    ))
    data_steps = math.ceil(target_tokens / (mean_tokens * EXP2_MT_LORA_BATCH))
    peft_model = wrap_peft_lora(model, QWEN_SAME_RECIPE)
    chat_union = [(chat_prompt(tok, p), r) for p, r in union]
    mt_data = train_lora_on_pairs(
        peft_model, tok, chat_union, steps=data_steps, lr=EXP2_STATE_LORA_LR,
        batch_size=EXP2_MT_LORA_BATCH, max_len=EXP2_MAX_SEQ_LEN,
        seed=EXP1_SEED + 77 + fold_index,
    )
    dev_tok = abs(mt_data["token_exposure"] - target_tokens) / target_tokens
    if dev_tok > EXP2_TOKEN_MATCH_REL_TOL:
        result["mt_lora_token_match_warning"] = round(dev_tok, 4)
    mt_data_ad = adapter_from_peft_model(peft_model)
    matched = verify_data_matched_mt_lora(bank_budget, dict(bank_budget))
    cm = compute_compute_matched_mt_lora_steps(
        bank_gpu_seconds=sum(float(receipts[s]["gpu_seconds"]) for s in train),
        probing_gpu_seconds=0.0,
        dev_search_gpu_seconds=0.0,
        mt_lora_seconds_per_step=float(mt_data["gpu_seconds"]) / max(1, data_steps),
        data_matched_steps=data_steps,
    )
    mt_comp = train_lora_on_pairs(
        peft_model, tok, chat_union, steps=int(cm["compute_matched_steps"]),
        lr=EXP2_STATE_LORA_LR, batch_size=EXP2_MT_LORA_BATCH,
        max_len=EXP2_MAX_SEQ_LEN, seed=EXP1_SEED + 177 + fold_index,
    )
    mt_comp_ad = adapter_from_peft_model(peft_model)
    model = peft_model.unload()
    model.eval()
    arms["mt_lora_data_matched"] = evaluate_arm_on_panel(
        model, tok, panel, "mt_lora_data_matched", adapter=mt_data_ad
    )
    arms["mt_lora_compute_matched"] = evaluate_arm_on_panel(
        model, tok, panel, "mt_lora_compute_matched", adapter=mt_comp_ad
    )
    test_judge = invoke_isolated_judge(
        {"jobs": [j for ar in arms.values() for j in ar["jobs"]]}
    )
    resolve_code_scores(list(arms.values()), test_judge)

    # Recovery (teacher-forced Delta-b) for dev, test and blind states.
    p_probe = _probe_pairs(probe, "p_probe")
    base_probe = {p: mean_reference_logprob(model, tok, p_probe[p]) for p in PILLARS}
    recovery = []
    for sid in [*fold.dev_state_ids, *fold.test_state_ids, fold.blind_test_state_id]:
        target = db[sid]["raw"]
        coeffs = decoder.coefficients(list(target))
        ad = combine_adapters(
            [dictionary[s] for s in sorted(coeffs)], [coeffs[s] for s in sorted(coeffs)]
        )
        got = behavior_shift_vector(model, tok, p_probe, base_probe, adapter=ad)
        num = math.fsum(a * b for a, b in zip(got, target, strict=True))
        den = math.sqrt(
            math.fsum(a * a for a in got) * math.fsum(b * b for b in target)
        )
        true_ad = load_adapter(resolve_child(run_dir, f"bank/{_file_safe(sid)}.st"))
        recovery.append(
            {
                "behavior_cosine": num / den if den > 0 else 0.0,
                "regime": classify_recovery_regime(states[sid], fold),
                "state_id": sid,
                "weight_cosine": adapter_cosine(ad, true_ad),
            }
        )

    # One static BF16 export of the candidate (0 PEFT hooks), exact reload.
    fresh = AutoModelForCausalLM.from_pretrained(
        QWEN_PARENT_REPO_ID,
        revision=bank_doc["revisions"][QWEN_PARENT_REPO_ID],
        dtype=torch.bfloat16,
        token=_hf_token(),
    )
    out_dir = resolve_child(run_dir, f"static_fold{fold_index}")
    export = export_static_bf16_checkpoint(fresh, cand["decoder_adapter"], out_dir)
    fresh.eval()
    probe_ids = tok("Static export parity probe.", return_tensors="pt")["input_ids"]
    export["reload"] = verify_hf_static_reload(out_dir, fresh, probe_ids)

    shared_test = {
        k.split("@")[0]: v
        for k, v in shared["fold_free_scores"].items()
        if k.endswith("@d_test_1c")
    }
    all_scores = {k: v["scores"] for k, v in arms.items()} | shared_test
    records = [r for ar in arms.values() for r in ar["records"]]
    result.update(
        {
            "generation_accounting": summarize_generation_accounting(records),
            "judge": {
                "dev": {k: v for k, v in dev_judge.items() if k != "results"},
                "test": {k: v for k, v in test_judge.items() if k != "results"},
            },
            "mt_lora": {
                "compute_matched": {**mt_comp, **cm},
                "data_matched": {**mt_data, **matched, "budget": bank_budget},
            },
            "recovery": recovery,
            "scores_d_test_1c": all_scores,
            "specialists": specialists,
            "static_export": export,
            "status": "COMPLETED",
        }
    )
    write_json_atomic(resolve_child(run_dir, f"exp2_fold{fold_index}.json"), result)
    stage1c_volume.commit()
    agg = maybe_aggregate_exp2(run_dir, len(folds), panel)
    return {k: v for k, v in result.items() if k != "scores_d_test_1c"} | {
        "aggregate": agg
    }


def _kind_tag(pillar: str) -> str:
    return {
        "coding": "code",
        "general_knowledge": "gk",
        "knowledge_work_if": "if",
        "science_math": "math",
    }[pillar]


def maybe_aggregate_exp2(
    run_dir: Path, n_folds: int, panel: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Pooled IUT (B=4000, alpha=0.01) once every fold has completed."""
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        ScoredItem,
        hierarchical_paired_bootstrap_iut,
        render_iut_markdown_table,
    )

    docs = []
    for k in range(n_folds):
        p = resolve_child(run_dir, f"exp2_fold{k}.json")
        if not p.is_file():
            return {"status": "WAITING_FOR_FOLDS", "missing_from": k}
        docs.append(_read_json(p))
    if any(d.get("status") != "COMPLETED" for d in docs):
        return {"status": "NOT_CONFIRMABLE_SOME_FOLD_WITHOUT_ETA"}
    items = []
    for d in docs:
        scores = d["scores_d_test_1c"]
        arms = sorted(scores)
        for it in panel:
            iid = str(it["item_id"])
            items.append(
                ScoredItem(
                    item_id=f"f{d['fold']}:{iid}",
                    pillar=str(it["pillar"]),
                    cluster_id=f"f{d['fold']}:{it['cluster_id']}",
                    scores={a: float(scores[a][iid]) for a in arms},
                )
            )
    comparators = [
        a for a in sorted(docs[0]["scores_d_test_1c"]) if a != "decoder_hull"
    ]
    iut = hierarchical_paired_bootstrap_iut(items, "decoder_hull", comparators)
    table, counts = render_iut_markdown_table(iut)
    doc = {"iut": iut, "markdown_table": table, "table_counts": counts}
    write_json_atomic(resolve_child(run_dir, "exp2_iut.json"), doc)
    stage1c_volume.commit()
    return {"status": "AGGREGATED", **doc}


# ---------------------------------------------------------------------------
# Mistral-7B LoL adapted public trial (q, k, v; r16 / a32)
# ---------------------------------------------------------------------------


def collect_sni_tasks_by_number(
    rows: Iterable[Mapping[str, Any]],
    numbers: Iterable[int],
    *,
    examples_per_task: int,
    max_rows: int,
) -> dict[int, dict[str, Any]]:
    """Definitions + examples for specific SNI task numbers (fail closed)."""
    wanted = set(numbers)
    found: dict[int, dict[str, Any]] = {}
    for n, row in enumerate(rows):
        if n >= max_rows:
            break
        name = str(row.get("task_name") or "")
        m = re.match(r"task(\d+)_", name)
        if not m or int(m.group(1)) not in wanted:
            continue
        rec = found.setdefault(
            int(m.group(1)),
            {
                "definition": str(row.get("definition") or ""),
                "examples": [],
                "source_group_id": sni_source_group(name),
                "task_name": name,
            },
        )
        tgt = row.get("targets")
        tgt_s = str(tgt[0] if isinstance(tgt, list) and tgt else tgt or "").strip()
        if len(rec["examples"]) < examples_per_task and str(row.get("inputs") or ""):
            rec["examples"].append({"input": str(row["inputs"]), "target": tgt_s})
    short = sorted(k for k in wanted if len(found.get(k, {}).get("examples", [])) < (
        EXP1_N_DEV_EXAMPLES + EXP1_N_SUPPORT_EXAMPLES + 1
    ))
    if short:
        raise RuntimeError(f"LOL_SNI_TASKS_MISSING: {short[:10]} (n={len(short)})")
    return found


def load_lol_adapters(n_layers: int, revisions: dict[str, str]) -> dict[int, Any]:
    """Discover Lots-of-LoRAs Mistral adapters; verify recipe and q/k/v."""
    from huggingface_hub import HfApi, hf_hub_download
    from safetensors.torch import load_file

    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        MISTRAL_LOL_ADAPTED_RECIPE,
        LowRankDelta,
        verify_lol_qkv_modules_preserved,
    )

    recipe = MISTRAL_LOL_ADAPTED_RECIPE
    api = HfApi(token=_hf_token())
    ids = sorted(
        m.id
        for m in api.list_models(
            author=LOL_AUTHOR, search="Mistral-7B-Instruct-v0.2-4b-r16-task"
        )
    )
    out: dict[int, Any] = {}
    rejected: list[str] = []
    for repo in ids:
        if len(out) >= LOL_MAX_ADAPTERS:
            break
        m = re.search(r"task(\d+)$", repo)
        if not m:
            continue
        rev = api.model_info(repo).sha
        cfg_path = hf_hub_download(
            repo, "adapter_config.json", revision=rev, token=_hf_token()
        )
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        mods = set(cfg.get("target_modules") or [])
        if int(cfg.get("r", 0)) != recipe.rank or float(cfg.get("lora_alpha", 0)) != (
            recipe.alpha
        ) or not set(recipe.target_modules) <= mods:
            rejected.append(repo)
            continue
        st = load_file(
            hf_hub_download(
                repo, "adapter_model.safetensors", revision=rev, token=_hf_token()
            )
        )
        verify_lol_qkv_modules_preserved(st.keys(), n_layers=n_layers)
        ad = {}
        for key, a in st.items():
            if ".lora_A." not in key:
                continue
            path = key.split(".lora_A.")[0].removeprefix("base_model.model.")
            if path.rsplit(".", 1)[-1] not in recipe.target_modules:
                continue
            b = st[key.replace(".lora_A.", ".lora_B.")]
            ad[path] = LowRankDelta(b=b.float(), a=a.float(), scale=recipe.scale)
        out[int(m.group(1))] = ad
        revisions[repo] = rev
    if len(out) < EXP1_N_VAL_TASKS + EXP1_MIN_HELDOUT_TASKS + 16:
        raise RuntimeError(
            f"LOL_ADAPTER_SHORTFALL: {len(out)} usable, {len(rejected)} rejected"
        )
    return out


# ---------------------------------------------------------------------------
# Modal functions
# ---------------------------------------------------------------------------


def _worker_envelope(t0: float, payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "code_sha256": compute_stage1c_code_digests(REMOTE_REPO_ROOT),
        "elapsed_sec": round(time.time() - t0, 3),
        "judge_elapsed_secs": list(_JUDGE_ELAPSED_SEC),
        "payload": json.loads(json.dumps(payload, allow_nan=False, default=str)),
    }


@app.function(
    gpu="L4",
    cpu=(GPU_CPU, GPU_CPU),
    memory=(GPU_MEMORY_MB, GPU_MEMORY_MB),
    timeout=EXP1_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    retries=0,
    secrets=[hf_secret],
    volumes={"/vol": stage1c_volume},
)
def run_stage1c_exp1_qwen_remote(run_id: str, score_sealed: bool) -> dict[str, Any]:
    """Experiment 1 on Qwen2.5-1.5B-Instruct with the same-recipe SNI bank."""
    t0 = time.time()
    _ensure_repo_on_path(REMOTE_REPO_ROOT)
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        QWEN_PARENT_REPO_ID,
        QWEN_SAME_RECIPE,
        stage1c_fit_guard,
    )

    revisions = {
        SNI_DATASET_ID: resolve_hub_revision(SNI_DATASET_ID, repo_type="dataset")
    }
    with stage1c_fit_guard():
        census = census_sni_tasks(
            stream_hf_rows(
                SNI_DATASET_ID,
                None,
                SNI_SPLIT,
                EXP1_MAX_SCAN_ROWS,
                revision=revisions[SNI_DATASET_ID],
                role="fit",
            ),
            n_tasks=EXP1_N_TASKS,
            examples_per_task=EXP1_EXAMPLES_PER_TASK,
            max_rows=EXP1_MAX_SCAN_ROWS,
        )
    res = run_exp1_pipeline(
        run_id=run_id,
        parent_repo_id=QWEN_PARENT_REPO_ID,
        recipe=QWEN_SAME_RECIPE,
        tasks=census["tasks"],
        bank=None,
        score_sealed=score_sealed,
        confirm_over_2b=False,
        revisions=revisions,
    )
    res["sni_rows_scanned"] = census["rows_scanned"]
    return _worker_envelope(t0, res)


@app.function(
    gpu="A100-80GB",
    cpu=(LOL_CPU, LOL_CPU),
    memory=(LOL_MEMORY_MB, LOL_MEMORY_MB),
    timeout=LOL_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    retries=0,
    secrets=[hf_secret],
    volumes={"/vol": stage1c_volume},
)
def run_stage1c_exp1_mistral_lol_remote(
    run_id: str, confirm_over_2b: bool
) -> dict[str, Any]:
    """Adapted public LoL trial on Mistral-7B (requires both approvals)."""
    t0 = time.time()
    _ensure_repo_on_path(REMOTE_REPO_ROOT)
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        MISTRAL_LOL_ADAPTED_RECIPE,
        MISTRAL_LOL_PARENT_REPO_ID,
        stage1c_fit_guard,
    )

    if not confirm_over_2b:
        raise PermissionError("Mistral-7B requires --confirm-max-over-2b-gpu-approved")
    revisions: dict[str, str] = {
        SNI_DATASET_ID: resolve_hub_revision(SNI_DATASET_ID, repo_type="dataset")
    }
    adapters = load_lol_adapters(32, revisions)
    with stage1c_fit_guard():
        sni = collect_sni_tasks_by_number(
            stream_hf_rows(
                SNI_DATASET_ID,
                None,
                SNI_SPLIT,
                EXP1_MAX_SCAN_ROWS,
                revision=revisions[SNI_DATASET_ID],
                role="fit",
            ),
            adapters,
            examples_per_task=EXP1_N_DEV_EXAMPLES + EXP1_N_SUPPORT_EXAMPLES + 4,
            max_rows=EXP1_MAX_SCAN_ROWS,
        )
    tasks = {sni[k]["task_name"]: sni[k] for k in sorted(adapters)}
    bank = {sni[k]["task_name"]: adapters[k] for k in sorted(adapters)}
    res = run_exp1_pipeline(
        run_id=run_id,
        parent_repo_id=MISTRAL_LOL_PARENT_REPO_ID,
        recipe=MISTRAL_LOL_ADAPTED_RECIPE,
        tasks=tasks,
        bank=bank,
        score_sealed=False,
        confirm_over_2b=confirm_over_2b,
        revisions=revisions,
    )
    return _worker_envelope(t0, res)


@app.function(
    gpu="L4",
    cpu=(GPU_CPU, GPU_CPU),
    memory=(GPU_MEMORY_MB, GPU_MEMORY_MB),
    timeout=EXP2_BANK_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    retries=0,
    secrets=[hf_secret],
    volumes={"/vol": stage1c_volume},
)
def run_stage1c_exp2_bank_remote(run_id: str, roster: dict[str, Any]) -> dict[str, Any]:
    """Experiment 2 phase 1: 64 state adapters and the fit-side indices."""
    t0 = time.time()
    _ensure_repo_on_path(REMOTE_REPO_ROOT)
    run_dir = resolve_volume_run_dir(run_id, create=True)
    return _worker_envelope(t0, exp2_bank_phase(run_dir, roster))


@app.function(
    gpu="L4",
    cpu=(GPU_CPU, GPU_CPU),
    memory=(GPU_MEMORY_MB, GPU_MEMORY_MB),
    timeout=EXP2_SHARED_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    retries=0,
    secrets=[hf_secret],
    volumes={"/vol": stage1c_volume, STAGE1B_MOUNT: stage1b_volume.read_only()},
)
def run_stage1c_exp2_shared_remote(
    run_id: str, roster: dict[str, Any]
) -> dict[str, Any]:
    """Experiment 2 phase 2: panels, protected dictionary, fold-free arms."""
    t0 = time.time()
    _ensure_repo_on_path(REMOTE_REPO_ROOT)
    run_dir = resolve_volume_run_dir(run_id, create=False)
    return _worker_envelope(t0, exp2_shared_phase(run_dir, roster))


@app.function(
    gpu="L4",
    cpu=(GPU_CPU, GPU_CPU),
    memory=(GPU_MEMORY_MB, GPU_MEMORY_MB),
    timeout=EXP2_FOLD_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    retries=0,
    secrets=[hf_secret],
    volumes={"/vol": stage1c_volume},
)
def run_stage1c_exp2_fold_remote(
    run_id: str, roster: dict[str, Any], fold_index: int
) -> dict[str, Any]:
    """Experiment 2 phase 3: one locked outer fold (+ pooled IUT when complete)."""
    t0 = time.time()
    _ensure_repo_on_path(REMOTE_REPO_ROOT)
    run_dir = resolve_volume_run_dir(run_id, create=False)
    return _worker_envelope(t0, exp2_fold_phase(run_dir, roster, fold_index))


def _canary_judge_jobs() -> tuple[list[dict[str, Any]], dict[str, float]]:
    from model_zoo.muat_lib.flagship1_stage1c_t2l_generalist import (
        LCB_CANARY_FUNCTION_ITEM,
        LCB_CANARY_PROGRAMS,
        LCB_CANARY_STDIN_ITEM,
        LCB_INTERFACE_FUNCTION,
        LCB_INTERFACE_STDIN,
    )

    jobs = []
    expect = {}
    for mode, item in (
        (LCB_INTERFACE_STDIN, LCB_CANARY_STDIN_ITEM),
        (LCB_INTERFACE_FUNCTION, LCB_CANARY_FUNCTION_ITEM),
    ):
        for label in ("good", "wrong_answer"):
            jid = f"canary|{mode}|{label}"
            jobs.append(
                {"code": LCB_CANARY_PROGRAMS[mode][label], "item": item,
                 "job_id": jid, "kind": "lcb"}
            )
            expect[jid] = 1.0 if label == "good" else 0.0
    for label, body in (("good", "return a + b"), ("wrong", "return a - b")):
        jid = f"canary|assert|{label}"
        jobs.append(
            {
                "code": f"def add(a, b):\n    {body}\n",
                "job_id": jid,
                "kind": "assert",
                "test_code": "assert add(1, 2) == 3\nassert add(-4, 10) == 6\n",
            }
        )
        expect[jid] = 1.0 if label == "good" else 0.0
    return jobs, expect


def _run_cmd(cmd: Sequence[str], cwd: Path) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(cwd)
    proc = subprocess.run(
        list(cmd), cwd=str(cwd), capture_output=True, text=True, env=env, check=False
    )
    return {
        "cmd": " ".join(cmd),
        "returncode": proc.returncode,
        "stderr_tail": proc.stderr[-3000:],
        "stdout_tail": proc.stdout[-6000:],
    }


@app.function(
    gpu=None,
    cpu=(PREFLIGHT_CPU, PREFLIGHT_CPU),
    memory=(PREFLIGHT_MEMORY_MB, PREFLIGHT_MEMORY_MB),
    timeout=PREFLIGHT_TIMEOUT_SEC,
    startup_timeout=STARTUP_TIMEOUT_SEC,
    retries=0,
    secrets=[],
    volumes={},
)
def run_stage1c_cpu_preflight_remote() -> dict[str, Any]:
    """Lint, compile, tests, canaries, AST gate and CPU smokes ($0 GPU)."""
    t0 = time.time()
    root = REMOTE_REPO_ROOT
    _ensure_repo_on_path(root)
    from model_zoo.muat_lib import flagship1_stage1c_t2l_generalist as s1c
    from model_zoo.muat_lib.harness.report_gen import verify_markdown_repo_hygiene

    py_files = [str(root / rel) for rel in STAGE1C_PY_RELPATHS]
    ruff_blocking = _run_cmd(
        [sys.executable, "-m", "ruff", "check", "--no-cache", "--line-length", "88",
         "--select", RUFF_BLOCKING_SELECT, *py_files],
        root,
    )
    if ruff_blocking["returncode"] != 0:
        raise RuntimeError(f"RUFF_BLOCKING_FAILED: {ruff_blocking['stdout_tail']}")
    ruff_advisory = _run_cmd(
        [sys.executable, "-m", "ruff", "check", "--no-cache", "--line-length", "88",
         *py_files],
        root,
    )
    compiled = _run_cmd([sys.executable, "-m", "py_compile", *py_files], root)
    if compiled["returncode"] != 0:
        raise RuntimeError(f"PY_COMPILE_FAILED: {compiled['stderr_tail']}")
    pytest_run = _run_cmd(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         "-W", "error::RuntimeWarning", TEST_RELPATH],
        root,
    )
    m_pass = re.search(r"(\d+) passed", pytest_run["stdout_tail"])
    n_passed = int(m_pass.group(1)) if m_pass else 0
    if pytest_run["returncode"] != 0 or n_passed < MIN_STAGE1C_TESTS:
        raise RuntimeError(
            f"PYTEST_FAILED (passed={n_passed}): {pytest_run['stdout_tail']}"
        )
    prereg = root / PREREG_RELPATH
    md = {
        **verify_markdown_repo_hygiene([prereg]),
        **check_markdown_links([prereg]),
    }
    ast_meta = verify_stage1c_driver_ast(root)
    canaries_local = s1c.verify_livecodebench_dual_interface_canaries(
        s1c.default_sandboxed_executor()
    )
    jobs, expect = _canary_judge_jobs()
    judge = invoke_isolated_judge({"jobs": jobs, "run_lcb_canaries": True})
    got = {k: float(v["score"]) for k, v in judge["results"].items()}
    if got != expect or not (judge.get("lcb_canaries") or {}).get("all_passed"):
        raise RuntimeError(f"JUDGE_CANARY_MISMATCH: {got} vs {expect}")
    exp1 = s1c.run_exp1_synthetic_smoke()
    with tempfile.TemporaryDirectory() as td:
        peft_rt = s1c.run_peft_export_roundtrip_smoke(Path(td))
    algebra = s1c.run_operator_algebra_smoke()
    exp2 = s1c.run_exp2_synthetic_smoke()
    a_gate = exp1["arms"][s1c.ARM_A_GTE_TEXT]["gates"]["identity"]
    payload = {
        "ast_gate": ast_meta,
        "judge_canaries": {
            "environment": judge["environment"],
            "lcb_canaries": judge["lcb_canaries"],
            "scores": got,
        },
        "lcb_canaries_in_container": canaries_local,
        "markdown_hygiene": md,
        "py_compile": {"returncode": compiled["returncode"]},
        "pytest": {"n_passed": n_passed, "returncode": pytest_run["returncode"],
                   "summary_tail": pytest_run["stdout_tail"][-600:]},
        "ruff_advisory": ruff_advisory,
        "ruff_blocking": {"returncode": 0, "select": RUFF_BLOCKING_SELECT},
        "smokes": {
            "exp1_a_gate_passed": bool(a_gate["passed"]),
            "exp1_param_parity": exp1["param_parity"],
            "exp2": exp2,
            "operator_algebra": algebra,
            "peft_roundtrip": peft_rt,
        },
    }
    return _worker_envelope(t0, payload)


# ---------------------------------------------------------------------------
# Central billing guard and local entrypoint
# ---------------------------------------------------------------------------


def _stage1c_guard() -> Any:
    from model_zoo.muat_lib.harness.billing_guard import (
        CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH,
        ProjectBillingGuard,
        resolve_shared_billing_registry_path,
    )

    class Stage1CGuard(ProjectBillingGuard):
        # reserve_batch writes its cap argument into the locked document, so a
        # stale argument is rejected inside the same lock before it can land.
        expected_cap: float | None = None

        def _load_registry_unlocked(self) -> dict[str, Any]:
            if not self.registry_path.is_file():
                raise RuntimeError("Missing central billing registry")
            data = super()._load_registry_unlocked()
            cap = float(data["study_subcaps_usd"][STAGE1C_STUDY_ID])
            project = float(data["global_project_cap_usd"])
            if (
                not math.isfinite(cap)
                or cap <= 0
                or cap > project
                or not 0 < project <= MAX_AUTHORIZED_PROJECT_ENVELOPE_USD
            ):
                raise RuntimeError("Invalid Stage-1C study or project cap")
            if self.expected_cap is not None and abs(cap - self.expected_cap) > 1e-9:
                raise RuntimeError("Central Stage-1C cap changed before reservation")
            return data

        def read_study_cap(self) -> float:
            self.expected_cap = None
            data = self.load_registry()
            self.expected_cap = float(data["study_subcaps_usd"][STAGE1C_STUDY_ID])
            return self.expected_cap

    path = resolve_shared_billing_registry_path()
    if path != CANONICAL_ANCHOR_SHARED_BILLING_REGISTRY_PATH or not path.is_file():
        raise RuntimeError("Stage-1C requires the central locked billing registry")
    return Stage1CGuard(path)


def _finalize_ok(guard: Any, eid: str, secs: Sequence[float], aid: str) -> dict:
    return guard.finalize_batch(
        eid, succeeded=True, worker_elapsed_secs=[float(s) for s in secs], app_id=aid
    )


def _dispatch(
    mode: str,
    *,
    run_id: str,
    score_sealed: bool,
    exp2_phase: str,
    exp2_fold: int,
    roster: dict[str, Any] | None,
    confirm_over_2b: bool,
) -> dict[str, Any]:
    """Call exactly one remote function for the (already gated) mode."""
    if mode == "cpu-preflight":
        return run_stage1c_cpu_preflight_remote.remote()
    if mode == "exp1-qwen1p5b-gpu":
        return run_stage1c_exp1_qwen_remote.remote(run_id, score_sealed)
    if mode == "exp1-mistral7b-lol-gpu":
        return run_stage1c_exp1_mistral_lol_remote.remote(run_id, confirm_over_2b)
    if exp2_phase == "bank":
        return run_stage1c_exp2_bank_remote.remote(run_id, roster)
    if exp2_phase == "shared":
        return run_stage1c_exp2_shared_remote.remote(run_id, roster)
    return run_stage1c_exp2_fold_remote.remote(run_id, roster, exp2_fold)


@app.local_entrypoint()
def main(
    mode: str = "cpu-preflight",
    run_id: str = "",
    score_sealed_downstream: bool = False,
    exp2_phase: str = "",
    exp2_fold: int = -1,
    exp2_roster_json: str = "",
    confirm_astra_stage1c_exp1_approved: bool = False,
    confirm_astra_stage1c_exp2_approved: bool = False,
    confirm_astra_stage1c_lol7b_approved: bool = False,
    confirm_max_over_2b_gpu_approved: bool = False,
) -> None:
    """Reserve, dispatch, finalize and record one Stage-1C mode."""
    _ensure_repo_on_path(REPO_ROOT)
    from model_zoo.muat_lib.harness.billing_guard import BatchReservationSpec

    ast_meta = verify_stage1c_driver_ast(REPO_ROOT)
    local_digests = compute_stage1c_code_digests(REPO_ROOT)
    plan = plan_reservation_stages(mode, exp2_phase or None)
    roster: dict[str, Any] | None = None
    if mode == "exp1-qwen1p5b-gpu" and not confirm_astra_stage1c_exp1_approved:
        raise PermissionError("Refusing GPU: --confirm-astra-stage1c-exp1-approved")
    if mode == "exp2-qwen1p5b-generalist-gpu":
        if not confirm_astra_stage1c_exp2_approved:
            raise PermissionError("Refusing GPU: --confirm-astra-stage1c-exp2-approved")
        if not exp2_roster_json:
            raise RuntimeError("EXP2_ROSTER_REQUIRED: pass --exp2-roster-json PATH")
        roster = json.loads(Path(exp2_roster_json).read_text(encoding="utf-8"))
        if roster.get("schema_version") != "muat_stage1c_exp2_roster_v1":
            raise RuntimeError("EXP2_ROSTER_SCHEMA mismatch")
        if exp2_phase == "fold" and exp2_fold < 0:
            raise ValueError("--exp2-fold is required for --exp2-phase fold")
    if mode == "exp1-mistral7b-lol-gpu" and not (
        confirm_astra_stage1c_lol7b_approved and confirm_max_over_2b_gpu_approved
    ):
        raise PermissionError(
            "Refusing GPU: needs --confirm-astra-stage1c-lol7b-approved and "
            "--confirm-max-over-2b-gpu-approved"
        )
    if mode != "cpu-preflight":
        safe_run_id(run_id)

    guard = _stage1c_guard()
    study_cap = guard.read_study_cap()
    aid = str(getattr(app, "app_id", "") or "")
    fn_name = str(plan["function"])
    spec_main = BatchReservationSpec(
        study_id=STAGE1C_STUDY_ID,
        stage=str(plan["stage"]),
        decorated_timeout_sec=int(plan["timeout"]),
        n_workers=1,
        rate_usd_per_hr=float(plan["rate"]),
    )
    spec_judge = (
        BatchReservationSpec(
            study_id=STAGE1C_STUDY_ID,
            stage=f"{plan['stage']}_isolated_judge",
            decorated_timeout_sec=JUDGE_TIMEOUT_SEC,
            n_workers=int(plan["judge_calls"]),
            rate_usd_per_hr=JUDGE_RATE_USD_PER_HR,
        )
        if int(plan["judge_calls"]) > 0
        else None
    )
    judge_eid = ""
    if spec_judge is not None:
        judge_eid = guard.reserve_batch(
            spec_judge,
            study_subcap_usd=study_cap,
            actual_worker_timeout_sec=int(
                ast_meta["timeouts"]["run_stage1c_isolated_code_judge_stream_remote"]
            ),
            app_id=aid,
        )
    try:
        main_eid = guard.reserve_batch(
            spec_main,
            study_subcap_usd=study_cap,
            actual_worker_timeout_sec=int(ast_meta["timeouts"][fn_name]),
            app_id=aid,
        )
    except Exception:
        if judge_eid:
            _finalize_ok(guard, judge_eid, [], aid)
        raise
    guard.expected_cap = None
    try:
        out = _dispatch(
            mode,
            run_id=run_id,
            score_sealed=score_sealed_downstream,
            exp2_phase=exp2_phase,
            exp2_fold=exp2_fold,
            roster=roster,
            confirm_over_2b=confirm_max_over_2b_gpu_approved,
        )
        fin_aid = str(getattr(app, "app_id", "") or aid)
        fin_main = _finalize_ok(guard, main_eid, [out["elapsed_sec"]], fin_aid)
        fin_judge = (
            _finalize_ok(guard, judge_eid, out["judge_elapsed_secs"], fin_aid)
            if judge_eid
            else None
        )
    except Exception as exc:
        fin_aid = str(getattr(app, "app_id", "") or aid)
        guard.finalize_batch(
            main_eid, succeeded=False, app_id=fin_aid, error_summary=str(exc)
        )
        if judge_eid:
            guard.finalize_batch(
                judge_eid, succeeded=False, app_id=fin_aid, error_summary=str(exc)
            )
        raise
    if out["code_sha256"] != local_digests:
        raise RuntimeError("Local vs remote Stage-1C code SHA-256 mismatch")
    reg = guard.load_registry()
    billing = {
        "app_id": fin_aid,
        "central_billing_registry_path": str(guard.registry_path),
        "cumulative_study_effective_usd": guard.compute_effective_spend(
            reg, study_id=STAGE1C_STUDY_ID
        ),
        "judge_entry": fin_judge,
        "main_entry": fin_main,
        "study_id": STAGE1C_STUDY_ID,
        "study_subcap_usd": study_cap,
    }
    doc = {
        "billing": billing,
        "code_sha256": local_digests,
        "elapsed_sec": out["elapsed_sec"],
        "mode": mode,
        "payload": out["payload"],
        "run_id": run_id,
        "schema_version": "muat_flagship1_stage1c_receipt_v1",
    }
    name = (
        PREFLIGHT_RECEIPT_NAME
        if mode == "cpu-preflight"
        else f"flagship1_stage1c_{plan['stage']}_{safe_run_id(run_id)}"
        + (f"_fold{exp2_fold}" if exp2_phase == "fold" else "")
        + ".json"
    )
    out_dir = REPO_ROOT / RESULTS_DIR_RELPATH
    out_dir.mkdir(parents=True, exist_ok=True)
    txt = _canonical_json(doc)
    if "file:///" in txt or "sidecar://" in txt:
        raise RuntimeError("Forbidden local/sidecar URI in Stage-1C receipt")
    (out_dir / name).write_text(txt, encoding="utf-8")
    print(
        _canonical_json(
            {
                "billing": billing,
                "mode": mode,
                "receipt": f"{RESULTS_DIR_RELPATH}/{name}",
                "receipt_sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
            }
        )
    )
