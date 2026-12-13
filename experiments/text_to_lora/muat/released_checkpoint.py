"""Pinned released Text-to-LoRA checkpoint: digest, strict load, head order.

Sakana's released `trained_t2l/mistral_7b_t2l/hypermod.pt` serializes its
per-module `heads.*` (and `mean_recon_target` / `AB_offset`) entries in the
order `v_proj`, `q_proj`, matching `adapter_config.json` under
`PYTHONHASHSEED=0`, while `args.yaml` lists the reverse. The vendored
`HyperModulator` builds `module_to_int` from the PEFT target-module *set*, so
its order depends on string hashing. `bind_module_order` reads the order
from the checkpoint's own key order and binds `module_to_int` to it, and
`install_checkpoint_binding` wraps the vendored loader so the official
`eval_hypermod_checkpoint` path also loads strictly and with the bound order.

The released adapter config keeps `use_rslora=True` (`r=8, lora_alpha=16`).
PEFT scales `B A` by `16 / sqrt(8)`; the upstream `vllm==0.5.4` engine
ignores `use_rslora` and scales by `16 / 8`, so the published numbers were
produced at the smaller scale. The HF/PEFT port emulates that scale.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

RELEASED_REPO = "SakanaAI/text-to-lora"
RELEASED_REVISION = "6e571eda2188b216f027263cd28c99c0fdcf2fa3"
RELEASED_SUBDIR = "trained_t2l/mistral_7b_t2l"
RELEASED_HYPERMOD_SHA256 = (
    "0d9a0862b1dc203b8edfb996b9c8bb8eefee99ddf37f0f7397f4d01a45868c4f"
)
RELEASED_MODULE_TO_INT: dict[str, int] = {"v_proj": 0, "q_proj": 1}
RELEASED_FILES: tuple[str, ...] = ("hypermod.pt", "args.yaml", "adapter_config.json")
VLLM_054_RSLORA_NOTE = (
    "Released adapters use r=8, lora_alpha=16, use_rslora=True. PEFT scales "
    "B@A by 16/sqrt(8)=5.657; vllm==0.5.4 ignores use_rslora and scales by "
    "16/8=2.0 (a 2.828x difference). The official path keeps the adapter "
    "config intact under vllm==0.5.4; the HF/PEFT port emulates 16/8."
)
ORDER_PREFIXES: tuple[str, ...] = (
    "heads.",
    "mean_recon_target.",
    "std_recon_target.",
    "AB_offset.",
)
_MODULE_TOKEN_RE = re.compile(r"(?:^|\.)([A-Za-z0-9_]+_proj)(?:\.|$)")


def sha256_path(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_released_digest(
    path: Path, expected: str = RELEASED_HYPERMOD_SHA256
) -> str:
    """Refuse a checkpoint whose SHA-256 differs from the pinned release."""
    got = sha256_path(path)
    if got != expected:
        raise ValueError(f"{path} has SHA-256 {got}, expected {expected}.")
    return got


def checkpoint_module_order(keys: Iterable[str]) -> list[str]:
    """Module order of `heads.*` (defines `module_to_int`); auxiliary prefixes
    are keyed by module name and must expose the identical module set."""
    orders: dict[str, list[str]] = {}
    for key in keys:
        for prefix in ORDER_PREFIXES:
            if not key.startswith(prefix):
                continue
            match = _MODULE_TOKEN_RE.search(key[len(prefix) - 1 :])
            if match:
                seen = orders.setdefault(prefix, [])
                if match.group(1) not in seen:
                    seen.append(match.group(1))
    if "heads." not in orders:
        raise ValueError("Checkpoint has no heads.* entries to read module order.")
    reference = orders["heads."]
    ref_set = set(reference)
    for prefix, order in orders.items():
        if set(order) != ref_set:
            raise ValueError(
                f"Module set of {prefix}* {sorted(order)} != heads.* {sorted(ref_set)}."
            )
    return reference


def bind_module_order(
    hypermod: Any,
    state_keys: Sequence[str],
    *,
    expected: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Set `hypermod.module_to_int` from the checkpoint's serialized order."""
    order = checkpoint_module_order(state_keys)
    bound = {m: i for i, m in enumerate(order)}
    if expected is not None and dict(expected) != bound:
        raise ValueError(
            f"Checkpoint module order {bound} != expected {dict(expected)}."
        )
    before = dict(getattr(hypermod, "module_to_int", {}) or {})
    if set(before) and set(before) != set(bound):
        raise ValueError(f"Hypermod modules {sorted(before)} != checkpoint {order}.")
    hypermod.module_to_int = bound
    return {
        "module_order": order,
        "module_to_int": bound,
        "module_to_int_before_binding": before,
        "rebound": before != bound,
    }


def strict_bind(
    hypermod: Any,
    state_dict: Mapping[str, Any],
    *,
    expected: Mapping[str, int] | None = RELEASED_MODULE_TO_INT,
    assign: bool = False,
) -> dict[str, Any]:
    """Strict full state-dict load, then bind the module order."""
    if assign:
        hypermod.load_state_dict(dict(state_dict), strict=True, assign=True)
    else:
        hypermod.load_state_dict(dict(state_dict), strict=True)
    return {
        "strict_load": True,
        **bind_module_order(hypermod, list(state_dict.keys()), expected=expected),
    }


def install_checkpoint_binding(
    eval_hypermod_module: Any,
    *,
    benchmarks: Sequence[str] | None,
    receipt: dict[str, Any],
    expected: Mapping[str, int] | None = RELEASED_MODULE_TO_INT,
) -> Callable[[], None]:
    """Wrap the vendored loader used by `eval_hypermod_checkpoint`.

    The wrapper reloads the state dict strictly, binds `module_to_int`, and
    restricts `args.eval_ds_info` to `benchmarks` (all when `None`). Returns
    a function that restores the original loader.
    """
    original = eval_hypermod_module.load_hypermod_checkpoint

    def _load(checkpoint_path: str, device: Any) -> tuple[Any, ...]:
        import torch

        out = original(checkpoint_path, device)
        args, hypermod = out[0], out[1]
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        receipt.update(strict_bind(hypermod, state, expected=expected))
        if benchmarks is not None:
            info = dict(args.eval_ds_info)
            missing = [b for b in benchmarks if b not in info]
            if missing:
                raise ValueError(f"Checkpoint eval_ds_info lacks {missing}.")
            args.eval_ds_info = {k: v for k, v in info.items() if k in benchmarks}
        receipt["eval_benchmarks"] = sorted(
            k for k in args.eval_ds_info if not str(k).startswith("lol_")
        )
        return out

    eval_hypermod_module.load_hypermod_checkpoint = _load

    def _restore() -> None:
        eval_hypermod_module.load_hypermod_checkpoint = original

    return _restore
