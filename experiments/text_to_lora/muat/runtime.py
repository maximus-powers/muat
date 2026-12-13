"""Runtime glue shared by the GPU runners.

Covers import-path setup for the vendored packages, optional-dependency stubs
(`vllm`, `fasttext`) so Sakana's evaluator modules import without those
wheels, an SDPA attention override for the vendored model loader, a working
directory that mirrors the relative paths the vendored code expects
(`tasks/`, `chat_templates/`, `train_outputs/`), determinism flags, and atomic
JSON receipts.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import os
import random
import sys
import types
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

EXPERIMENT_ROOT = Path(__file__).resolve().parent.parent
STUBBED_MODULES: list[str] = []


def setup_import_paths(root: Path = EXPERIMENT_ROOT) -> list[str]:
    """Put the experiment root, `src/`, and `src/fishfarm` on `sys.path`."""
    added: list[str] = []
    for entry in (root, root / "src", root / "src" / "fishfarm"):
        text = str(entry)
        if text not in sys.path:
            sys.path.insert(0, text)
            added.append(text)
    return added


class _UnavailableBackend:
    """Placeholder that fails loudly if a stubbed backend is ever constructed."""

    backend_name = "unavailable"

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError(
            f"{self.backend_name} is not installed; use the deterministic "
            "HF + PEFT fishfarm backend instead."
        )


def _make_stub_class(name: str) -> type:
    short = name.rsplit(".", 1)[-1]
    return type(short, (_UnavailableBackend,), {"backend_name": name})


def install_optional_import_stubs() -> list[str]:
    """Register stub modules for `vllm` and `fasttext` when they are absent.

    Sakana's `vllm_eval.py` and fishfarm's math task import these at module
    import time. The stubs only satisfy the import; constructing anything from
    them raises, so no evaluation can silently fall back to them.
    """
    installed: list[str] = []
    if "vllm" not in sys.modules and importlib.util.find_spec("vllm") is None:
        vllm_mod = types.ModuleType("vllm")
        lora_mod = types.ModuleType("vllm.lora")
        request_mod = types.ModuleType("vllm.lora.request")
        vllm_mod.LLM = _make_stub_class("vllm.LLM")
        vllm_mod.SamplingParams = _make_stub_class("vllm.SamplingParams")
        request_mod.LoRARequest = _make_stub_class("vllm.lora.request.LoRARequest")
        vllm_mod.lora = lora_mod
        lora_mod.request = request_mod
        sys.modules.update(
            {"vllm": vllm_mod, "vllm.lora": lora_mod, "vllm.lora.request": request_mod}
        )
        installed.extend(["vllm", "vllm.lora", "vllm.lora.request"])
    if "fasttext" not in sys.modules and importlib.util.find_spec("fasttext") is None:
        ft_mod = types.ModuleType("fasttext")
        ft_mod.load_model = _make_stub_class("fasttext.load_model")
        sys.modules["fasttext"] = ft_mod
        installed.append("fasttext")
    STUBBED_MODULES.extend(m for m in installed if m not in STUBBED_MODULES)
    return installed


def prefer_sdpa_attention() -> None:
    """Load vendored models with SDPA attention instead of `flash_attention_2`.

    The vendored `get_model_and_tokenizer` defaults to flash attention, which
    needs a separately compiled wheel. Wrapping the bound names keeps every
    other loader argument unchanged.
    """
    from hyper_llm_modulator import hyper_modulator
    from hyper_llm_modulator import utils as hlm_utils
    from hyper_llm_modulator.utils import model_loading

    original = model_loading.get_model_and_tokenizer
    if getattr(original, "_muat_sdpa", False):
        return

    @functools.wraps(original)
    def _loader(*args: Any, **kwargs: Any) -> Any:
        if len(args) >= 4:
            args = (*args[:3], False, *args[4:])
        else:
            kwargs["use_flash_attn"] = False
        kwargs["model_kwargs"] = {
            **(kwargs.get("model_kwargs") or {}),
            "attn_implementation": "sdpa",
        }
        return original(*args, **kwargs)

    _loader._muat_sdpa = True  # type: ignore[attr-defined]
    hyper_modulator.get_model_and_tokenizer = _loader
    hlm_utils.get_model_and_tokenizer = _loader
    model_loading.get_model_and_tokenizer = _loader


def prepare_work_dir(work_dir: Path, root: Path = EXPERIMENT_ROOT) -> Path:
    """Create a cwd exposing `tasks/` and `chat_templates/` via symlinks."""
    work_dir.mkdir(parents=True, exist_ok=True)
    for name in ("tasks", "chat_templates"):
        link = work_dir / name
        target = root / name
        if link.is_symlink() or link.exists():
            if link.resolve() != target.resolve():
                raise RuntimeError(f"{link} points away from {target}")
            continue
        link.symlink_to(target, target_is_directory=True)
    (work_dir / "train_outputs" / "sft" / "oracle_lora").mkdir(
        parents=True, exist_ok=True
    )
    return work_dir


def set_deterministic(seed: int) -> None:
    """Seed every RNG and request deterministic CUDA kernels."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def init_disabled_wandb() -> Any:
    """Start a disabled wandb run so vendored `wandb.log` calls are no-ops."""
    os.environ["WANDB_MODE"] = "disabled"
    import wandb

    if wandb.run is None:
        return wandb.init(mode="disabled")
    return wandb.run


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> str:
    """Write sorted JSON via rename and return its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(raw, encoding="utf-8")
    os.replace(tmp, path)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Stream a file through SHA-256."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_digest(payload: Any) -> str:
    """Short SHA-256 of a JSON-serializable payload, used for cache keys."""
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def commit_volume(volume: Any) -> None:
    """Commit a Modal volume when one is attached (no-op otherwise)."""
    if volume is not None:
        volume.commit()


def free_cuda() -> None:
    """Collect garbage and release cached CUDA blocks."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:  # pragma: no cover
        pass


def chdir_for(work_dir: Path) -> Callable[[], None]:
    """Change into `work_dir`, returning a callable that restores the old cwd."""
    previous = Path.cwd()
    os.chdir(work_dir)
    return lambda: os.chdir(previous)
