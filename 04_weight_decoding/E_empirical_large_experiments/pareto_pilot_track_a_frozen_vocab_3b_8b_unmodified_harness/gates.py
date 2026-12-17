"""Stage-2 ownership and read-only integrity checks."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from score_frozen import (
    ARMS,
    BINDING,
    KEY,
    OUTPUT,
    SIZES,
    canonical,
    digest,
    get,
    identity,
    verify,
    verify_files,
)

LOCK = "reservation.json"


def sealed(root: Path, claims: Any) -> dict[str, int]:
    counts = {
        "claims": claims.len(),
        "locks": int((root / LOCK).exists()),
        "outputs": int((root / OUTPUT).exists()),
    }
    if any(counts.values()):
        raise ValueError("Confirmation already reserved")
    return counts


def owns(
    root: Path,
    claims: Any,
    approvals: Any,
    record: dict[str, Any],
    owner: Callable[[], str],
    call_id: Callable[[], str],
) -> None:
    current = identity(record["binding"], record["authorization"], owner(), call_id())
    if (
        canonical(current) != canonical(record)
        or canonical(claims.get(KEY)) != canonical(current)
        or approvals.get(current["binding"]) != current["authorization"]
        or (root / LOCK).read_bytes() != canonical(current)
    ):
        raise ValueError("Persisted reservation mismatch")


def reserve(
    root: Path,
    vol: Any,
    claims: Any,
    approvals: Any,
    binding: str,
    auth: str,
    owner: Callable[[], str],
    call_id: Callable[[], str],
) -> dict[str, Any]:
    from weight_decoding.gauss_seidel_multisweep_contract import (
        verify_persisted_volume_lock_after_reload,
    )

    record = identity(binding, auth, owner(), call_id())
    if approvals.get(binding) != auth:
        raise ValueError("No independent approval")
    sealed(root, claims)
    if not claims.put(KEY, dict(record), skip_if_exists=True):
        raise ValueError("Lost reservation")
    with (root / LOCK).open("xb") as out:
        out.write(canonical(record))
    vol.commit()
    verify_persisted_volume_lock_after_reload(
        vol, root / LOCK, record, binding, record["owner"]
    )
    owns(root, claims, approvals, record, owner, call_id)
    return record


def verify_weights(study: Path, volume: Path) -> None:
    """Hash every receiver and alternative against the frozen open records."""
    from checkpoints import PATCH
    from checkpoints import verify as checkpoint

    for size in SIZES:
        root = volume / "open" / "transfer" / ("compiled_" + size)
        info = get(study / f"results/validate_{size}.json")["info"]
        if (
            set(info["patches"]) != set(ARMS)
            or info["checkpoint"][PATCH] != info["patches"]["vertex"]
        ):
            raise ValueError("Incomplete arm set")
        checkpoint(root / "checkpoint", info["checkpoint"])
        for name, sha in info["patches"].items():
            if digest(root / (name + ".safetensors")) != sha:
                raise ValueError(name)


def mounted(study: Path, volume: Path, expected: str) -> dict[str, Any]:
    import importlib.metadata

    from transformers import AutoConfig, AutoTokenizer

    from checkpoints import open_shard

    manifest = verify(study, expected)
    binding = get(study / BINDING)
    verify_files(Path("/opt/packages"), binding["packages"])
    if (
        digest(Path("/opt/settings.json")) != manifest["config_sha256"]
        or get(Path("/opt/settings.json")) != manifest["settings"]
        or importlib.metadata.version("lm-eval") != manifest["lm_eval"]["version"]
        or digest(Path("/tmp/lm_eval-0.4.13-py3-none-any.whl"))
        != manifest["lm_eval"]["sha256"]
    ):
        raise ValueError("Runtime changed")
    verify_weights(study, volume)
    for size in SIZES:
        root = volume / "open" / "transfer" / ("compiled_" + size)
        validation = get(study / f"results/validate_{size}.json")
        saved = get(root / "done.json")
        if saved != {
            k: v
            for k, v in validation.items()
            if k not in {"call", "gpu", "gpu_seconds"}
        }:
            raise ValueError("Open results changed")
        info = saved["info"]
        folder = root / "checkpoint"
        config = AutoConfig.from_pretrained(
            str(folder), local_files_only=True, trust_remote_code=False
        )
        tok = AutoTokenizer.from_pretrained(
            str(folder), local_files_only=True, trust_remote_code=False
        )
        if config.model_type != "qwen2" or len(tok) > config.vocab_size:
            raise ValueError("Architecture")
        for name in info["patches"]:
            p = root / (name + ".safetensors")
            with open_shard(p, "pt") as f:
                if sorted(f.keys()) != sorted(info["names"]):
                    raise ValueError("Keys")
                for k in sorted(f.keys()):
                    if f.get_slice(k).get_shape() != [config.hidden_size] * 2:
                        raise ValueError("Projection shape")
    return manifest
