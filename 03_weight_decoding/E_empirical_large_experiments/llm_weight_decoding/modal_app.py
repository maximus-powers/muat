"""Modal runner for full-weight behavioral decoding of Qwen2.5-1.5B fine-tunes.

Modes:

    modal run experiments/llm_weight_decoding/modal_app.py --mode cpu-preflight
    modal run experiments/llm_weight_decoding/modal_app.py --mode run-gpu \
        --confirm-gpu-run

`cpu-preflight` runs the unit tests, ruff, byte-compilation, census checks,
gate / protected-operator / RegMean smoke tests and the code-judge canaries
on CPU. `run-gpu` runs the full experiment and refuses to start without
`--confirm-gpu-run`.

When a local billing registry is present (the canonical path, then its
relocated copy), every dispatch is reserved against it at its worst-case
cost before it starts and finalised afterwards (a failed batch keeps its
full reservation); without one, local reservation is skipped. Generated
code is executed only by `code_judge`, which has no network, no secrets and
no volumes and streams its verdicts back in 64 KiB slices.
"""

from __future__ import annotations

import ast
import hashlib
import json
import lzma
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import modal

HERE = Path(__file__).resolve().parent
REPO_ROOT = (
    HERE.parents[2]
    if len(HERE.parents) > 2 and (HERE.parents[2] / "model_zoo").exists()
    else Path("/repo")
)
REMOTE_PKG = "/workspace/experiments/llm_weight_decoding"
LOCAL_RUNS = REPO_ROOT / "model_zoo" / "runs" / "llm_weight_decoding"

# Registry key fixed by the shared billing registry for this study.
BILLING_STUDY_ID = "lane3_full_weight_hf_llm"
CANONICAL_REGISTRY = Path(
    "/home/agent/projects/muat/milestones/shared_project_billing_registry.json"
)
RELOCATED_REGISTRY = Path(
    "/home/agent/projects/muat/.local_agent_state/shared_project_billing_registry.json"
)

# Modal list prices (USD per second).
PRICE_CPU_CORE_S = 0.0000131
PRICE_MEM_GIB_S = 0.00000222
PRICE_A100_80GB_S = 0.000694

PREFLIGHT_CPU, PREFLIGHT_MEM_MB, PREFLIGHT_TIMEOUT = 4.0, 8192, 900
GPU_CPU, GPU_MEM_MB, GPU_TIMEOUT = 8.0, 65536, 9000
JUDGE_CPU, JUDGE_MEM_MB, JUDGE_TIMEOUT = 2.0, 4096, 600
JUDGE_MAX_CALLS = 100
WIRE_SLICE = 64 * 1024
WIRE_INLINE_MAX = 2 * 1024 * 1024
MIN_TESTS = 35
_RUN_ID = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")


def rate_per_hour(cpu: float, mem_mb: int, gpu_s: float = 0.0) -> float:
    per_s = cpu * PRICE_CPU_CORE_S + mem_mb / 1024 * PRICE_MEM_GIB_S + gpu_s
    return round(per_s * 3600.0, 6)


base_image = modal.Image.debian_slim(python_version="3.13").uv_pip_install(
    "datasets>=3.1.0",
    "huggingface_hub>=0.26.0",
    "immutabledict>=4.2.0",
    "langdetect>=1.0.9",
    "lm-eval>=0.4.5",
    "nltk>=3.9",
    "numpy>=1.26.4",
    "pytest>=8.2.0",
    "ruff>=0.14.9",
    "safetensors>=0.4.5",
    "torch>=2.5.0",
    "transformers>=4.46.0",
)
image = base_image.add_local_dir(
    str(REPO_ROOT / "03_weight_decoding/weight-decoding/src/weight_decoding"),
    remote_path="/workspace/experiments/weight_decoding",
).add_local_dir(
    str(HERE), remote_path=REMOTE_PKG, ignore=["**/__pycache__", "**/*.pyc", "runs/**"]
)
judge_image = modal.Image.debian_slim(python_version="3.13").add_local_dir(
    str(HERE), remote_path=REMOTE_PKG, ignore=["**/__pycache__", "**/*.pyc"]
)
volume = modal.Volume.from_name("llm-weight-decoding", create_if_missing=True)
app = modal.App("llm-weight-decoding", image=image)


def _import_pkg():
    import sys

    root = str(Path(REMOTE_PKG).parent)
    if root not in sys.path:
        sys.path.insert(0, root)


def resolve_run_dir(run_id: str) -> Path:
    """`/vol/runs/<run_id>`, refusing symlinks inside the mounted volume."""
    if not _RUN_ID.fullmatch(run_id) or ".." in run_id or run_id == ".":
        raise ValueError(f"invalid run id {run_id!r}")
    base = Path("/vol").resolve(strict=True)
    runs = base / "runs"
    runs.mkdir(exist_ok=True)
    if runs.is_symlink() or runs.resolve(strict=True) != runs:
        raise RuntimeError("/vol/runs is redirected")
    run_dir = runs / run_id
    run_dir.mkdir(exist_ok=True)
    if run_dir.is_symlink() or run_dir.resolve(strict=True) != run_dir:
        raise RuntimeError(f"{run_dir} is redirected")
    return Path("/vol") / "runs" / run_id


def pack(doc: Any) -> tuple[bytes, str]:
    raw = json.dumps(doc, separators=(",", ":"), default=str).encode()
    comp = lzma.compress(raw, preset=6)
    return comp, hashlib.sha256(comp).hexdigest()


def unpack(comp: bytes, sha: str) -> Any:
    if hashlib.sha256(comp).hexdigest() != sha:
        raise RuntimeError("wire payload digest mismatch")
    return json.loads(lzma.decompress(comp))


def slices(raw: bytes) -> Iterator[bytes]:
    for i in range(0, len(raw), WIRE_SLICE):
        yield raw[i : i + WIRE_SLICE]


@app.function(
    image=judge_image,
    gpu=None,
    cpu=(JUDGE_CPU, JUDGE_CPU),
    memory=(JUDGE_MEM_MB, JUDGE_MEM_MB),
    timeout=JUDGE_TIMEOUT,
    block_network=True,
    secrets=[],
    volumes={},
)
def code_judge(wire: dict[str, Any]) -> Iterator[bytes]:
    """Isolated grader for generated code; streams JSON verdicts."""
    _import_pkg()
    from llm_weight_decoding.eval_benchmarks import (
        grade_assert,
        grade_livecodebench,
        verify_lcb_canaries,
    )

    t0 = time.time()
    if wire["transport"] == "inline":
        comp = bytes(wire["data"])
    else:
        chunks: list[bytes] = []
        while len(chunks) < wire["n_chunks"]:
            got = wire["queue"].get_many(wire["n_chunks"] - len(chunks), timeout=120)
            if not got:
                raise RuntimeError("queue transport truncated")
            chunks += [bytes(c) for c in got]
        comp = b"".join(chunks)
    jobs = unpack(comp, wire["sha256"])
    verdicts = {"canaries": verify_lcb_canaries(), "results": {}}
    for job in jobs:
        if job["kind"] == "code_lcb":
            ok = grade_livecodebench(job["code"], job["item"])["passed"]
        else:
            ok = grade_assert(job["code"], job["item"]["test_code"],
                              job["item"].get("entry_point"))
        verdicts["results"][job["id"]] = bool(ok)
    verdicts["elapsed_s"] = round(time.time() - t0, 3)
    yield from slices(json.dumps(verdicts).encode())


class JudgeClient:
    """Calls `code_judge` with a hard cap on the number of calls."""

    def __init__(self, max_calls: int = JUDGE_MAX_CALLS) -> None:
        self.max_calls = max_calls
        self.elapsed: list[float] = []

    def __call__(self, jobs: list[dict[str, Any]]) -> dict[str, bool]:
        if len(self.elapsed) >= self.max_calls:
            raise RuntimeError(f"judge call budget of {self.max_calls} exhausted")
        t0 = time.time()
        comp, sha = pack(jobs)
        try:
            if len(comp) <= WIRE_INLINE_MAX:
                wire = {"transport": "inline", "data": comp, "sha256": sha}
                out = b"".join(code_judge.remote_gen(wire))
            else:
                parts = list(slices(comp))
                with modal.Queue.ephemeral() as q:
                    for i in range(0, len(parts), 64):
                        q.put_many(parts[i : i + 64])
                    wire = {"transport": "queue", "queue": q, "n_chunks": len(parts),
                            "sha256": sha}
                    out = b"".join(code_judge.remote_gen(wire))
        finally:
            self.elapsed.append(round(time.time() - t0, 3))
        return json.loads(out)["results"]


@app.function(
    cpu=(PREFLIGHT_CPU, PREFLIGHT_CPU),
    memory=(PREFLIGHT_MEM_MB, PREFLIGHT_MEM_MB),
    timeout=PREFLIGHT_TIMEOUT,
    retries=0,
    secrets=[],
    volumes={},
)
def cpu_preflight() -> dict[str, Any]:
    """Tests, lint, compile, census checks, smoke tests and canaries."""
    import subprocess
    import sys

    _import_pkg()
    t0 = time.time()
    pkg = Path(REMOTE_PKG)
    env_cmds = {
        "pytest": [sys.executable, "-m", "pytest", "-q", "-W", "error::RuntimeWarning",
                   str(pkg / "tests")],
        "ruff": [sys.executable, "-m", "ruff", "check", "--line-length", "88",
                 "--select", "E,F,W", str(pkg)],
        "compileall": [sys.executable, "-m", "compileall", "-q", str(pkg)],
    }
    out: dict[str, Any] = {}
    for name, cmd in env_cmds.items():
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(pkg.parent))
        out[name] = {"returncode": proc.returncode, "tail": proc.stdout[-4000:]
                     + proc.stderr[-2000:]}
    tail = out["pytest"]["tail"]
    passed = re.search(r"(\d+) passed", tail)
    out["pytest"]["n_passed"] = int(passed.group(1)) if passed else 0

    from llm_weight_decoding import smoke
    from llm_weight_decoding.census import verify_census_document
    from llm_weight_decoding.eval_benchmarks import verify_lcb_canaries

    doc = json.loads((pkg / "qwen2p5_1p5b_models.json").read_text())
    out["census"] = verify_census_document(doc)
    out["smoke"] = smoke.run_all()
    out["lcb_canaries"] = verify_lcb_canaries()
    out["elapsed_s"] = round(time.time() - t0, 3)
    out["ok"] = (
        all(out[k]["returncode"] == 0 for k in env_cmds)
        and out["pytest"]["n_passed"] >= MIN_TESTS
        and out["smoke"]["all_ok"]
    )
    return json.loads(json.dumps(out, default=str))


@app.function(
    cpu=(PREFLIGHT_CPU, PREFLIGHT_CPU),
    memory=(PREFLIGHT_MEM_MB, PREFLIGHT_MEM_MB),
    timeout=PREFLIGHT_TIMEOUT,
    retries=0,
    secrets=[],
    volumes={"/vol": volume.read_only()},
)
def analyze_saved_banks(run_id: str, baseline_run_id: str = "") -> dict[str, Any]:
    """CPU-only replay with an immutable volume and no benchmark dispatch."""
    _import_pkg()
    t0 = time.time()
    from llm_weight_decoding.saved_analysis import analyze_saved_banks as analyze

    result = analyze(run_id, baseline_run_id)
    result["elapsed_s"] = round(time.time() - t0, 3)
    return result


@app.function(
    gpu="A100-80GB",
    cpu=(GPU_CPU, GPU_CPU),
    memory=(GPU_MEM_MB, GPU_MEM_MB),
    timeout=GPU_TIMEOUT,
    retries=0,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
    volumes={"/vol": volume},
)
def run_gpu(
    run_id: str,
    exposed_results: list[str],
    stop_before_test: bool = False,
    reuse_work_dir: bool = False,
) -> dict[str, Any]:
    """Full experiment; judge calls are capped and timed for billing."""
    _import_pkg()
    from llm_weight_decoding.runner import RunConfig, run

    t0 = time.time()
    run_dir = resolve_run_dir(run_id)
    if not reuse_work_dir and any(run_dir.iterdir()):
        raise ValueError("run id already in use, choose a fresh id")
    exposed_dir = run_dir / "exposed"
    exposed_dir.mkdir(exist_ok=True)
    paths = []
    for i, text in enumerate(exposed_results):
        p = exposed_dir / f"exposed_{i}.json"
        p.write_text(text, encoding="utf-8")
        paths.append(p)
    judge = JudgeClient()
    cfg = RunConfig(census=Path(REMOTE_PKG) / "qwen2p5_1p5b_models.json",
                    cache_dir=Path("/vol/hf_cache"), work_dir=run_dir,
                    exposed_results=paths, stop_before_test=stop_before_test,
                    reuse_work_dir=reuse_work_dir)
    try:
        report = run(cfg, judge)
    finally:
        volume.commit()
    result = {"report_path": str(run_dir / "report.json"),
            "status": report["evaluation"].get("status"),
            "frozen": report["evaluation"]["frozen"],
            "iut": report["evaluation"]["iut"],
            "elapsed_s": round(time.time() - t0, 3),
            "judge_elapsed_s": judge.elapsed}
    return json.loads(json.dumps(result, default=str))


def audit_driver_source(path: Path = Path(__file__)) -> dict[str, Any]:
    """Static checks on this file before any dispatch."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    banned_calls = {"push_to_hub", "upload_file", "upload_folder", "create_repo",
                    "create_commit"}
    called = {
        n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
    }
    problems = sorted(banned_calls & called)
    funcs: dict[str, dict[str, Any]] = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for dec in node.decorator_list:
            if (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "function"):
                kws = {kw.arg: ast.unparse(kw.value) for kw in dec.keywords}
                funcs[node.name] = kws
                funcs[node.name]["_generator"] = any(
                    isinstance(n, ast.Yield | ast.YieldFrom) for n in ast.walk(node))
    for name, kw in funcs.items():
        if kw["_generator"]:
            if "retries" in kw:
                problems.append(f"{name}: generators must not set retries")
        elif kw.get("retries") != "0":
            problems.append(f"{name}: retries must be 0")
        for res in ("cpu", "memory"):
            val = kw.get(res, "")
            parts = val.strip("()").split(", ")
            if len(parts) != 2 or parts[0] != parts[1]:
                problems.append(f"{name}: {res} must be a (x, x) tuple")
    judge = funcs.get("code_judge", {})
    if not (judge.get("block_network") == "True" and judge.get("secrets") == "[]"
            and judge.get("volumes") == "{}" and judge.get("gpu") == "None"):
        problems.append("code_judge must have no network, secrets, volumes or GPU")
    replay = funcs.get("analyze_saved_banks", {})
    if (replay.get("volumes") != "{'/vol': volume.read_only()}"
            or replay.get("secrets") != "[]" or "gpu" in replay):
        problems.append("saved analysis requires read-only CPU isolation")
    if problems:
        raise RuntimeError(f"driver audit failed: {problems}")
    return {"functions": sorted(funcs), "ok": True}


def _guard():
    """Billing guard over the first registry found, or `(None, 0.0)`.

    The canonical path is checked first, then its relocated copy. Outside
    this workspace (neither exists) local reservation is skipped.
    """
    import sys

    path = next(
        (p for p in (CANONICAL_REGISTRY, RELOCATED_REGISTRY) if p.is_file()), None
    )
    if path is None:
        print("no local billing registry found; skipping local reservation")
        return None, 0.0
    sys.path.insert(0, str(REPO_ROOT))
    from model_zoo.muat_lib.harness.billing_guard import ProjectBillingGuard

    guard = ProjectBillingGuard(path.resolve())
    cap = float(guard.load_registry()["study_subcaps_usd"][BILLING_STUDY_ID])
    return guard, cap


def _reserve(guard, cap: float, stage: str, timeout: int, n: int, rate: float):
    if guard is None:
        return None
    from model_zoo.muat_lib.harness.billing_guard import BatchReservationSpec

    spec = BatchReservationSpec(study_id=BILLING_STUDY_ID, stage=stage,
                                decorated_timeout_sec=timeout, n_workers=n,
                                rate_usd_per_hr=rate)
    return guard.reserve_batch(
        spec,
        study_subcap_usd=cap,
        actual_worker_timeout_sec=timeout,
        app_id=str(getattr(app, "app_id", "") or ""),
    )


def _finalize(guard, entry, **kwargs) -> None:
    if guard is not None and entry is not None:
        guard.finalize_batch(entry, **kwargs)


def _write_local(name: str, doc: dict[str, Any]) -> Path:
    LOCAL_RUNS.mkdir(parents=True, exist_ok=True)
    path = LOCAL_RUNS / name
    path.write_text(json.dumps(doc, indent=2, sort_keys=True, default=str) + "\n")
    return path


@app.local_entrypoint()
def main(mode: str = "cpu-preflight", confirm_gpu_run: bool = False,
         exposed_results: str = "", run_id: str = "",
         stop_before_test: bool = False, reuse_work_dir: bool = False,
         baseline_run_id: str = "") -> None:
    audit = audit_driver_source()
    guard, cap = _guard()
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    if mode == "analyze-saved-banks":
        if not run_id:
            raise SystemExit("analyze-saved-banks needs --run-id")
        entry = _reserve(guard, cap, "analyze_saved_banks", PREFLIGHT_TIMEOUT, 1,
                         rate_per_hour(PREFLIGHT_CPU, PREFLIGHT_MEM_MB))
        try:
            res = analyze_saved_banks.remote(run_id, baseline_run_id)
        except Exception as exc:
            _finalize(guard, entry, succeeded=False, error_summary=repr(exc))
            raise
        _finalize(guard, entry, succeeded=True, worker_elapsed_secs=[res["elapsed_s"]])
        path = _write_local(f"saved_analysis_{run_id}_{stamp}.json", res)
        print(f"saved development analysis -> {path}")
        return
    if mode == "cpu-preflight":
        entry = _reserve(guard, cap, "cpu_preflight", PREFLIGHT_TIMEOUT, 1,
                         rate_per_hour(PREFLIGHT_CPU, PREFLIGHT_MEM_MB))
        try:
            res = cpu_preflight.remote()
        except Exception as exc:
            _finalize(guard, entry, succeeded=False, error_summary=repr(exc))
            raise
        _finalize(guard, entry, succeeded=True, worker_elapsed_secs=[res["elapsed_s"]])
        path = _write_local(f"preflight_{stamp}.json", {"audit": audit, **res})
        print(f"preflight ok={res['ok']} tests={res['pytest']['n_passed']} -> {path}")
        if not res["ok"]:
            raise SystemExit(1)
        return
    if mode != "run-gpu":
        raise SystemExit(f"unknown mode {mode!r}")
    if not confirm_gpu_run:
        raise SystemExit("run-gpu needs --confirm-gpu-run")
    if reuse_work_dir and not run_id:
        raise SystemExit("--reuse-work-dir needs an explicit --run-id")
    exposed = [
        Path(p).read_text(encoding="utf-8") for p in exposed_results.split(",") if p
    ]
    gpu_entry = _reserve(guard, cap, "gpu_run", GPU_TIMEOUT, 1,
                         rate_per_hour(GPU_CPU, GPU_MEM_MB, PRICE_A100_80GB_S))
    judge_entry = (
        None
        if stop_before_test
        else _reserve(
            guard, cap, "code_judge", JUDGE_TIMEOUT, JUDGE_MAX_CALLS,
            rate_per_hour(JUDGE_CPU, JUDGE_MEM_MB),
        )
    )
    try:
        res = run_gpu.remote(
            run_id or f"run_{stamp}", exposed, stop_before_test, reuse_work_dir
        )
    except Exception as exc:
        for entry in (gpu_entry, judge_entry):
            _finalize(guard, entry, succeeded=False, error_summary=repr(exc))
        raise
    _finalize(guard, gpu_entry, succeeded=True, worker_elapsed_secs=[res["elapsed_s"]])
    _finalize(guard, judge_entry, succeeded=True,
              worker_elapsed_secs=res["judge_elapsed_s"])
    path = _write_local(f"gpu_run_{stamp}.json", res)
    iut = res["iut"] or {}
    print(f"status={res['status']} frozen={res['frozen']} "
          f"iut_passed={iut.get('passed')} -> {path}")
