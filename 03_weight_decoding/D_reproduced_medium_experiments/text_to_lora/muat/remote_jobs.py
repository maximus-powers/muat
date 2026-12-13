"""Container-side bodies for the Modal modes.

`modal_runner.py` keeps only Modal wiring (image, resources, billing guard);
each `@app.function` calls exactly one job here after `setup_import_paths()`.
Training and evaluation jobs commit through their on_commit callbacks.
The bank diagnostic returns its report directly from a read-only mount.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .runner_settings import VALID_MODES as VALID_MODES
from .runtime import EXPERIMENT_ROOT, write_json_atomic

RUFF_SELECT = "E9,F,I,B,UP,SIM"
RUFF_TARGET = "py310"
RUFF_THIRD_PARTY = (
    "fishfarm",
    "hyper_llm_modulator",
    "muat",
    "muat_dropin",
    "t2l_tiny",
    "weight_decoding",
)


def _tail(text: str, n: int = 6000) -> str:
    return text if len(text) <= n else text[-n:]


def _run_checked(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> str:
    proc = subprocess.run(
        cmd, cwd=str(cwd), env=env, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{' '.join(cmd[2:5])} failed (rc={proc.returncode}):\n"
            f"{_tail(proc.stdout)}\n{_tail(proc.stderr)}"
        )
    return proc.stdout.strip()


def preflight_job(
    repo_root: Path, verify_ast: Callable[[Path], dict[str, Any]]
) -> dict[str, Any]:
    """Ruff, the full pytest suite (RuntimeWarnings are errors), AST checks."""
    t0 = time.time()
    rel = EXPERIMENT_ROOT.relative_to(repo_root)
    test = "weight-decoding/tests/test_behavioral_probes.py"
    targets = [
        str(rel / "muat"), str(rel / "tests"), test,
        str(rel / "weight_decoding" / "behavioral_probes.py"),
    ]
    env = {**os.environ, "MUAT_REQUIRE_FULL_STACK": "1", "WANDB_MODE": "disabled"}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(EXPERIMENT_ROOT), env.get("PYTHONPATH", "")]
    )
    ruff_out = _run_checked(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--select",
            RUFF_SELECT,
            "--target-version",
            RUFF_TARGET,
            "--config",
            f"lint.isort.known-third-party = {list(RUFF_THIRD_PARTY)!r}",
            *targets,
        ],
        cwd=repo_root,
        env=env,
    )
    pytest_out = _run_checked(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-W",
            "error::RuntimeWarning",
            targets[1], test,
        ],
        cwd=repo_root,
        env=env,
    )
    return {
        "mode": "preflight",
        "ruff_select": RUFF_SELECT,
        "ruff_target": RUFF_TARGET,
        "ruff_stdout": ruff_out,
        "pytest_summary": pytest_out.splitlines()[-1] if pytest_out else "",
        "ast": verify_ast(EXPERIMENT_ROOT / "muat" / "modal_runner.py"),
        "elapsed_sec": round(time.time() - t0, 3),
    }


def _verify_real_released_checkpoint_meta(tmp_root: Path) -> dict[str, Any]:
    """Download the SHA-pinned hypermod.pt and strictly meta-bind on 32L Mistral."""
    import argparse

    import torch
    import yaml
    from huggingface_hub import snapshot_download
    from hyper_llm_modulator.hyper_modulator import create_hypermod
    from peft import PeftConfig, PeftModel, get_peft_config
    from transformers import MistralConfig, MistralForCausalLM

    from .benchmark_eval import stage_official_release_dir
    from .released_checkpoint import (
        RELEASED_MODULE_TO_INT,
        RELEASED_REPO,
        RELEASED_REVISION,
        RELEASED_SUBDIR,
        strict_bind,
        verify_released_digest,
    )

    dl = Path(
        snapshot_download(
            repo_id=RELEASED_REPO,
            revision=RELEASED_REVISION,
            local_dir=str(tmp_root / "released_checkpoint" / "dl"),
            allow_patterns=[f"{RELEASED_SUBDIR}/*"],
        )
    )
    staged = stage_official_release_dir(dl / RELEASED_SUBDIR, tmp_root / "neutral")
    if "checkpoint" in str(staged):
        raise RuntimeError(f"Staging path leaked 'checkpoint': {staged}")
    digest = verify_released_digest(staged / "hypermod.pt")
    args = argparse.Namespace(
        **yaml.safe_load((staged / "args.yaml").read_text(encoding="utf-8"))
    )
    peft_cfg = get_peft_config(
        PeftConfig.from_json_file(str(staged / "adapter_config.json"))
    )
    meta_state = torch.load(
        str(staged / "hypermod.pt"), map_location="meta", weights_only=True
    )
    m_cfg = MistralConfig(
        vocab_size=32000,
        hidden_size=4096,
        intermediate_size=14336,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
    )
    with torch.device("meta"):
        meta_base = MistralForCausalLM(m_cfg)
        meta_peft = PeftModel(meta_base, peft_cfg)
        meta_hypermod = create_hypermod(
            args,
            peft_cfg.peft_type.lower(),
            "meta",
            meta_peft,
            list(range(32)),
            1024,
            from_scratch=False,
        )
    binding = strict_bind(
        meta_hypermod, meta_state, expected=RELEASED_MODULE_TO_INT, assign=True
    )
    return {
        "checkpoint_sha256": digest,
        "staged_path": str(staged),
        "peft_use_rslora": bool(getattr(peft_cfg, "use_rslora", False)),
        "binding": binding,
    }


def _verify_real_sni_default_configs() -> dict[str, Any]:
    """Stream 2 fit-only rows from 2 pinned SNI `'default'` configs (no dev/test)."""
    from .data import load_multi_domain_sources
    from .generalist_data import SNI_DELIMITER, stream_source_rows

    sources = load_multi_domain_sources()["families"]
    by_id = {str(f["family_id"]): f for f in sources}
    checked: dict[str, int] = {}
    for fid in ("knowledge_work_if:ag_news", "coding:leetcode"):
        rows = stream_source_rows(by_id[fid], max_rows=2)
        if len(rows) != 2:
            raise RuntimeError(f"{fid}: expected 2 fit rows, got {len(rows)}")
        for row in rows:
            if not row["stem"] or SNI_DELIMITER in row["stem"]:
                raise RuntimeError(f"{fid}: unstripped SNI stem {row['stem'][:80]!r}")
        checked[fid] = len(rows)
    return checked


def _verify_pinned_gte_config_and_tokenizer() -> dict[str, Any]:
    """Verify pinned GTE `NewModel` config + tokenizer load under transformers 4.46."""
    from transformers import AutoConfig, AutoTokenizer

    from .runtime import (
        GTE_ENCODER_REPO,
        GTE_ENCODER_REVISION,
        GTE_REMOTE_CODE_REVISION,
    )

    cfg = AutoConfig.from_pretrained(
        GTE_ENCODER_REPO,
        revision=GTE_ENCODER_REVISION,
        code_revision=GTE_REMOTE_CODE_REVISION,
        trust_remote_code=True,
    )
    tok = AutoTokenizer.from_pretrained(GTE_ENCODER_REPO, revision=GTE_ENCODER_REVISION)
    if int(cfg.hidden_size) != 1024:
        raise RuntimeError(f"Unexpected GTE hidden_size: {cfg.hidden_size}")
    return {
        "repo": GTE_ENCODER_REPO,
        "revision": GTE_ENCODER_REVISION,
        "code_revision": GTE_REMOTE_CODE_REVISION,
        "model_type": str(cfg.model_type),
        "hidden_size": int(cfg.hidden_size),
        "vocab_size": len(tok),
    }


def vllm_preflight_job() -> dict[str, Any]:
    """Python 3.11 `vllm==0.5.4` stack, upstream loader, and real asset checks."""
    import tempfile

    import outlines  # noqa: F401
    import peft
    import pyairports.airports  # noqa: F401
    import pyarrow
    import transformers
    import vllm

    from .runtime import STUBBED_MODULES, install_optional_import_stubs

    t0 = time.time()
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError(f"Expected Python 3.11, got {sys.version_info[:2]}")
    install_optional_import_stubs()
    if "vllm" in STUBBED_MODULES:
        raise RuntimeError("vllm must not be stubbed in eval_vllm_image.")
    from hyper_llm_modulator.utils import eval_hypermod  # noqa: F401

    env = {**os.environ, "MUAT_REQUIRE_FULL_STACK": "1", "WANDB_MODE": "disabled"}
    pytest_out = _run_checked(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-W",
            "error::RuntimeWarning",
            "tests/test_t2l_reproduction.py",
            "tests/test_t2l_upstream_loader.py",
            "tests/test_sft_medium_swap.py",
            "tests/test_sft_resume.py",
            "tests/test_sft_shards.py",
            "../../weight-decoding/tests/test_behavioral_probes.py",
        ],
        cwd=EXPERIMENT_ROOT,
        env=env,
    )
    with tempfile.TemporaryDirectory(prefix="t2l_py311_check_", dir="/tmp") as tmp:
        meta_check = _verify_real_released_checkpoint_meta(Path(tmp))
    gte_check = _verify_pinned_gte_config_and_tokenizer()
    sni_check = _verify_real_sni_default_configs()
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "versions": {
            "vllm": vllm.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "py311_pytest_summary": pytest_out.splitlines()[-1] if pytest_out else "",
        "released_checkpoint_meta": meta_check,
        "pinned_gte_encoder": gte_check,
        "sni_default_config_fit_smoke": sni_check,
        "elapsed_sec": round(time.time() - t0, 3),
    }


def eval_published_job(
    run_dir: Path,
    cache_root: Path,
    *,
    revision: str | None,
    backend: str,
    benchmarks: str,
    descs_per_benchmark: int,
    eval_limit: int,
    batch_size: int,
    on_commit: Callable[[], None],
) -> dict[str, Any]:
    """Pinned released Mistral-7B T2L checkpoint on Sakana's benchmarks, plus base.

    `backend="vllm"` is the exact upstream path (full splits, every evaluation
    description); `backend="hf_peft"` is the labelled HF/PEFT port.
    """
    from huggingface_hub import snapshot_download

    from .benchmark_eval import parse_benchmarks
    from .released_checkpoint import (
        RELEASED_REPO,
        RELEASED_REVISION,
        RELEASED_SUBDIR,
        verify_released_digest,
    )

    t0 = time.time()
    if backend not in ("vllm", "hf_peft"):
        raise ValueError(f"Unsupported backend {backend!r}.")
    if backend == "vllm" and eval_limit != 0:
        raise ValueError("The official vllm path scores full splits (eval_limit=0).")
    resolved = revision or RELEASED_REVISION
    if resolved != RELEASED_REVISION:
        raise ValueError(f"Revision {resolved} is not the pinned {RELEASED_REVISION}.")
    selected = parse_benchmarks(benchmarks)
    local = Path(
        snapshot_download(
            repo_id=RELEASED_REPO,
            revision=resolved,
            local_dir=str(cache_root / "sakana_released" / str(resolved)),
            allow_patterns=[f"{RELEASED_SUBDIR}/*"],
        )
    )
    ckpt = local / RELEASED_SUBDIR / "hypermod.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Released checkpoint missing: {ckpt}")
    digest = verify_released_digest(ckpt)
    on_commit()
    if backend == "vllm":
        from .benchmark_eval import run_official_vllm_eval

        out = run_official_vllm_eval(ckpt.parent, run_dir, benchmarks=selected)
    else:
        from .benchmark_eval import run_released_checkpoint_eval

        out = run_released_checkpoint_eval(
            ckpt,
            run_dir,
            descs_per_benchmark=descs_per_benchmark,
            eval_limit=eval_limit,
            batch_size=batch_size,
            include_base=True,
            benchmarks=selected,
        )
    summary = {
        "mode": "eval-published",
        "checkpoint": f"{RELEASED_REPO}@{resolved}:{RELEASED_SUBDIR}/hypermod.pt",
        "checkpoint_sha256": digest,
        "eval_limit": eval_limit,
        "descs_per_benchmark": descs_per_benchmark,
        **out,
        "elapsed_sec": round(time.time() - t0, 3),
    }
    write_json_atomic(run_dir / "eval_published_summary.json", summary)
    on_commit()
    return summary


def train_recon_job(
    run_dir: Path,
    cache_root: Path,
    *,
    medium: str,
    loss_mode: str,
    regime: str,
    split_mode: str,
    epochs: int,
    seed: int,
    n_descs: int,
    eval_benchmarks: bool,
    descs_per_benchmark: int,
    eval_limit: int,
    batch_size: int,
    official_repro_receipt: Path | None,
    on_commit: Callable[[], None],
) -> dict[str, Any]:
    """Lots-of-LoRAs reconstruction training, dev gate, gated benchmarks."""
    from .recon_runner import run_train_recon

    t0 = time.time()
    out = run_train_recon(
        run_dir,
        cache_root,
        medium=medium,
        loss_mode=loss_mode,
        regime=regime,
        split_mode=split_mode,
        epochs=epochs,
        seed=seed,
        n_descs=n_descs,
        eval_benchmarks=eval_benchmarks,
        descs_per_benchmark=descs_per_benchmark,
        eval_limit=eval_limit,
        batch_size=batch_size,
        official_repro_receipt=official_repro_receipt,
        on_commit=on_commit,
    )
    summary = {"mode": "train-recon", **out, "elapsed_sec": round(time.time() - t0, 3)}
    write_json_atomic(run_dir / "train_recon_summary.json", summary)
    on_commit()
    return summary


def train_generalist_job(
    run_dir: Path,
    cache_root: Path,
    *,
    seed: int,
    n_packs: int,
    lcb_items: int,
    lcb_revision: str | None,
    runs_root: Path,
    on_commit: Callable[[], None],
) -> dict[str, Any]:
    """Qwen2.5-1.5B multi-domain generalist: dev freeze, then one test pass."""
    from .generalist_entry import run_train_generalist

    t0 = time.time()
    out = run_train_generalist(
        run_dir,
        cache_root,
        seed=seed,
        n_packs=n_packs,
        lcb_items=lcb_items,
        lcb_revision=lcb_revision,
        runs_root=runs_root,
        on_commit=on_commit,
    )
    summary = {
        "mode": "train-generalist",
        **out,
        "elapsed_sec": round(time.time() - t0, 3),
    }
    write_json_atomic(run_dir / "train_generalist_summary.json", summary)
    on_commit()
    return summary


def diagnose_sft_bank_job(root: Path) -> dict[str, Any]:
    """Inspect an existing bank without downloads, commits or scoring dev."""
    import torch

    from .runtime import install_optional_import_stubs, setup_import_paths
    from .sft_bank_diagnostic import diagnose_sft_bank

    setup_import_paths()
    install_optional_import_stubs()
    torch.set_num_threads(4)
    with torch.no_grad():
        return diagnose_sft_bank(root)


def train_sft_job(
    run_dir: Path, cache_root: Path, *, on_commit: Callable, **options: Any
) -> dict[str, Any]:
    """Run SFT training or continuation and persist the family-level decision."""
    from .sft_runner import run_train_sft

    start = time.time()
    if options.pop("sft_version", "0.2.0") == "0.3.0":
        from .sft_shards import run_shards

        result = run_shards(run_dir, cache_root, on_commit=on_commit, **options)
        return {**result, "elapsed_sec": round(time.time() - start, 3)}
    result = run_train_sft(run_dir, cache_root, on_commit=on_commit, **options)
    result["elapsed_sec"] = round(time.time() - start, 3)
    write_json_atomic(run_dir / "train_sft_summary.json", result)
    on_commit()
    return result
