"""Standalone BF16 checkpoint export and bitwise reload verification.

There is exactly one merge rule, used both for in-memory validation and for
the exported file:

    W = (W0.float() + delta.float()).to(torch.bfloat16)

so a dev score and the score of the reloaded file are computed from the same
bits. The exported directory holds one `model.safetensors` with no adapter
tensors and the anchor's config and tokenizer files.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable, Iterable
from pathlib import Path

import torch

from .qwen2_spec import FORBIDDEN_NAME_MARKERS

AUX_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
)


def merge_fp32_to_bf16(w0: torch.Tensor, delta: torch.Tensor | None) -> torch.Tensor:
    """The only merge rule: FP32 add, then a single cast to BF16."""
    if delta is None:
        return w0.to(torch.bfloat16)
    if w0.shape != delta.shape:
        raise ValueError(f"shape mismatch {tuple(w0.shape)} vs {tuple(delta.shape)}")
    acc = w0.to(torch.float32) + delta.to(device=w0.device, dtype=torch.float32)
    return acc.to(torch.bfloat16)


def merged_state(
    anchor_names: Iterable[str],
    anchor: Callable[[str], torch.Tensor],
    delta_for: Callable[[str], torch.Tensor | None],
) -> dict[str, torch.Tensor]:
    """Full BF16 state dict; tensors without a delta keep the anchor value."""
    return {
        name: merge_fp32_to_bf16(anchor(name), delta_for(name)).contiguous()
        for name in anchor_names
    }


def assert_no_adapter_tensors(names: Iterable[str]) -> None:
    bad = [n for n in names if any(m in n for m in FORBIDDEN_NAME_MARKERS)]
    if bad:
        raise ValueError(f"adapter or quantization tensors present: {bad[:5]}")


def state_digest(state: dict[str, torch.Tensor]) -> str:
    """SHA-256 over names, shapes, dtypes and raw bytes in sorted order."""
    h = hashlib.sha256()
    for name in sorted(state):
        t = state[name].contiguous().cpu()
        h.update(f"{name}|{tuple(t.shape)}|{t.dtype}|".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def export_checkpoint(
    state: dict[str, torch.Tensor],
    out_dir: str | Path,
    *,
    anchor_dir: str | Path | None = None,
    metadata: dict[str, str] | None = None,
) -> dict[str, str]:
    """Write `model.safetensors` (+ anchor aux files); return digests."""
    from safetensors.torch import save_file

    assert_no_adapter_tensors(state)
    if any(t.dtype != torch.bfloat16 for t in state.values()):
        raise ValueError("standalone export must be BF16 throughout")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model.safetensors"
    save_file(state, str(path), metadata={"format": "pt", **(metadata or {})})
    if anchor_dir is not None:
        for name in AUX_FILES:
            src = Path(anchor_dir) / name
            if src.is_file():
                shutil.copyfile(src, out / name)
        cfg_path = out / "config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg["torch_dtype"] = "bfloat16"
            cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "file_sha256": file_sha,
        "state_sha256": state_digest(state),
        "path": str(path),
    }


def reload_and_verify(
    out_dir: str | Path, expected_state_sha256: str
) -> dict[str, object]:
    """Reload the exported file and require a bit-identical state."""
    from safetensors.torch import load_file

    path = Path(out_dir) / "model.safetensors"
    if any(p.name.startswith("adapter_") for p in Path(out_dir).iterdir()):
        raise ValueError("adapter files found next to the standalone checkpoint")
    state = load_file(str(path))
    assert_no_adapter_tensors(state)
    got = state_digest(state)
    if got != expected_state_sha256:
        raise ValueError(f"reloaded state digest {got} != {expected_state_sha256}")
    return {
        "state_sha256": got,
        "n_tensors": len(state),
        "dtypes": sorted({str(t.dtype) for t in state.values()}),
    }
