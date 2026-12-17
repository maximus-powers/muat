"""Behavioral transfer on a common two-continuation readout for Qwen2."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor
from torch.nn import functional as F

if TYPE_CHECKING:
    from contextlib import AbstractContextManager
    from typing import Protocol

    class _Shard(Protocol):
        def keys(self) -> list[str]: ...
        def get_tensor(self, name: str) -> Tensor: ...

    class _OpenShard(Protocol):
        def __call__(
            self, path: Path, /, *, framework: str
        ) -> AbstractContextManager[_Shard]: ...


@dataclass
class ProbeReadout:
    hidden: Tensor
    label_rows: Tensor
    label_logp: Tensor
    truth_logp: Tensor


class SingleLayerSafetensorsShardStreamer:
    """Right-padded causal batches. Keep hidden states on CPU between blocks.

    fetch(name, path) supplies one pinned shard. At most one lookahead shard
    is scheduled. The caller receives only requested positions and label rows.
    """

    def __init__(
        self,
        config: Any,
        directory: Path,
        hashes: dict[str, str],
        fetch: Callable[[str, Path], None],
        device: str = "cuda",
        microbatch: int = 8,
    ):
        self.config = config
        self.directory = directory
        self.hashes = hashes
        self.fetch = fetch
        self.device = device
        self.microbatch = microbatch
        if (
            microbatch < 1
            or config.model_type != "qwen2"
            or getattr(config, "use_sliding_window", False)
        ):
            raise ValueError("expected full causal Qwen2 attention")
        config._attn_implementation = "sdpa"

    def _download(self, root: Path, name: str) -> Path:
        if name != Path(name).name or name not in self.hashes:
            raise ValueError("unbound shard")
        path = root / name
        self.fetch(name, path)
        with path.open("rb") as f:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: f.read(8 << 20), b""):
                checksum.update(chunk)
        if checksum.hexdigest() != self.hashes[name]:
            raise ValueError("wrong shard digest")
        return path

    @torch.inference_mode()
    def run(
        self, ids: Tensor, positions: Tensor, labels: Tensor, truth: Tensor
    ) -> ProbeReadout:
        from safetensors import safe_open
        from transformers.models.qwen2.modeling_qwen2 import (
            Qwen2DecoderLayer,
            Qwen2RMSNorm,
            Qwen2RotaryEmbedding,
        )

        open_shard: _OpenShard = safe_open
        cfg = self.config
        if (
            ids.ndim != 2
            or positions.shape != (truth.numel(), 2)
            or labels.shape != (2,)
            or ids.size(1) > 256
        ):
            raise ValueError("invalid probe batch")
        index = self.directory / "model.safetensors.index.json"
        weights = json.loads(index.read_text())["weight_map"] if index.exists() else {}
        shm = Path("/dev/shm")
        with (
            tempfile.TemporaryDirectory(dir=shm if shm.is_dir() else None) as scratch,
            ThreadPoolExecutor(1) as pool,
        ):
            root = Path(scratch)
            pending: dict[str, Future[Path]] = {}

            def schedule(name: str) -> None:
                if name not in pending:
                    pending[name] = pool.submit(self._download, root, name)

            if not weights:
                name = "model.safetensors"
                schedule(name)
                with open_shard(pending[name].result(), framework="pt") as handle:
                    weights = dict.fromkeys(handle.keys(), name)
            embed = "model.embed_tokens.weight"
            head = "lm_head.weight"
            prefixes = (
                [embed]
                + [f"model.layers.{i}." for i in range(cfg.num_hidden_layers)]
                + ["model.norm.weight"]
            )
            if not cfg.tie_word_embeddings:
                prefixes.append(head)
            groups = [
                [k for k in weights if k.startswith(prefix)] for prefix in prefixes
            ]
            names = list(dict.fromkeys(weights[k] for group in groups for k in group))
            last = {weights[k]: i for i, group in enumerate(groups) for k in group}

            def load(i: int) -> dict[str, Tensor]:
                result: dict[str, Tensor] = {}
                for shard in dict.fromkeys(weights[k] for k in groups[i]):
                    schedule(shard)
                    path = pending[shard].result()
                    j = names.index(shard) + 1
                    if j < len(names) and last[names[j]] > i:
                        schedule(names[j])
                    with open_shard(path, framework="pt") as handle:
                        for k in groups[i]:
                            if weights[k] == shard:
                                result[k] = handle.get_tensor(k)
                    if last[shard] == i:
                        path.unlink()
                        del pending[shard]
                return result

            embedding = load(0)[embed]
            x = F.embedding(ids, embedding)
            if cfg.tie_word_embeddings:
                output = embedding.clone()
            del embedding
            pos = torch.arange(ids.size(1), device=self.device).unsqueeze(0)
            rotary = Qwen2RotaryEmbedding(cfg).to(self.device)
            angles = rotary(x[:1].to(self.device), pos)
            for i in range(cfg.num_hidden_layers):
                with torch.device("meta"):
                    block = Qwen2DecoderLayer(cfg, i)
                block.load_state_dict(
                    {
                        k.removeprefix(prefixes[i + 1]): v.to(self.device)
                        for k, v in load(i + 1).items()
                    },
                    assign=True,
                )
                block.eval()
                for offset in range(0, len(x), self.microbatch):
                    part = x[offset : offset + self.microbatch]
                    part.copy_(
                        block(
                            part.to(self.device),
                            position_embeddings=angles,
                            use_cache=False,
                        ).cpu()
                    )
                del block
            norm = Qwen2RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            norm.load_state_dict(
                {"weight": load(cfg.num_hidden_layers + 1)["model.norm.weight"]},
                assign=True,
            )
            h = norm(x[positions[:, 0], positions[:, 1]])
            if not cfg.tie_word_embeddings:
                output = load(len(groups) - 1)[head]
            # Chunk both axes. Accumulate an exact full-vocabulary log partition.
            rows = output[labels].float()
            z = torch.full((len(h),), -torch.inf, device=self.device)
            for start in range(0, len(output), 8192):
                w = output[start : start + 8192].to(self.device).float()
                for offset in range(0, len(h), 256):
                    logits = F.linear(
                        h[offset : offset + 256].to(self.device).float(), w
                    )
                    section = z[offset : offset + 256]
                    section.copy_(torch.logaddexp(section, logits.logsumexp(-1)))
                del w
            z = z.cpu()
            return ProbeReadout(
                h.float(),
                rows,
                F.linear(h.float(), rows) - z[:, None],
                (h.float() * output[truth].float()).sum(1) - z,
            )


@dataclass(frozen=True)
class ScaleMemorizationQuotient:
    """Empirical scale span. No identification of memorization is assumed."""

    basis: Tensor

    @classmethod
    def fit(cls, base: Tensor, rank: int) -> ScaleMemorizationQuotient:
        if base.ndim != 2 or not 0 < rank < len(base) or not torch.isfinite(base).all():
            raise ValueError("invalid base ladder")
        _, s, v = torch.linalg.svd(base - base.mean(0), full_matrices=False)
        cutoff = s[0] * max(base.shape) * torch.finfo(s.dtype).eps
        return cls(v[:rank][s[:rank] > cutoff])

    def residual(self, delta: Tensor) -> Tensor:
        return delta - (delta @ self.basis.T) @ self.basis


@dataclass(frozen=True)
class CoTTrajectoryDecomposition:
    margins: Tensor

    @classmethod
    def from_logp(cls, logp: Tensor) -> CoTTrajectoryDecomposition:
        if (
            logp.ndim != 2
            or logp.shape[1] != 2
            or len(logp) % 4
            or not torch.isfinite(logp).all()
        ):
            raise ValueError("expected four binary checkpoints per trajectory")
        return cls((logp[:, 0] - logp[:, 1]).reshape(-1, 4))

    def bug_reversal(self, correct: Tensor) -> Tensor:
        return torch.mul(
            self.margins[:, 2], torch.sub(1, torch.mul(2, correct.reshape(-1, 4)[:, 2]))
        )


@dataclass(frozen=True)
class SuperpositionConeProjector:
    """Nonnegative combinations of oriented receiver Jacobian directions."""

    rays: Tensor

    @classmethod
    def fit(
        cls, jacobian: Tensor, native: Tensor, rank: int
    ) -> SuperpositionConeProjector:
        if not 0 < rank <= min(jacobian.shape) or native.shape != (len(jacobian),):
            raise ValueError("invalid cone")
        u, s, v = torch.linalg.svd(jacobian, full_matrices=False)
        orient = torch.sign(native @ u[:, :rank])
        active = s[:rank] > s[0] * max(jacobian.shape) * torch.finfo(s.dtype).eps
        return cls((v[:rank] * orient[:, None])[active & (orient != 0)].T)

    def project(self, jacobian: Tensor, delta: Tensor) -> Tensor:
        # Lawson-Hanson NNLS also handles a subset of checkpoints.
        from scipy.optimize import nnls  # type: ignore[import-untyped]

        if not self.rays.size(1):
            return jacobian.new_zeros(jacobian.size(1))
        coef, _ = nnls(
            (jacobian @ self.rays).double().cpu().numpy(), delta.double().cpu().numpy()
        )
        return self.rays @ self.rays.new_tensor(coef)

    @staticmethod
    def constrain(edit: Tensor, prose: Tensor, radius: float) -> Tensor:
        if radius <= 0 or not len(prose):
            raise ValueError("invalid trust region")
        # Empirical second moment includes drift of the mean.
        rms = (prose @ edit.T).square().mean().sqrt()
        return edit * min(1.0, radius / max(float(rms), 1e-12))


def merge_readouts(deltas: Tensor, keep: float, seed: int) -> dict[str, Tensor]:
    """Two homologous task vectors in the receiver's output rows."""
    if deltas.ndim != 3 or len(deltas) != 2 or not 0 < keep <= 1:
        raise ValueError("expected two readout deltas and a positive density")
    flat = deltas.flatten(1)
    indices = flat.abs().topk(max(1, int(keep * flat.shape[1])), dim=1).indices
    trimmed = torch.zeros_like(flat).scatter_(1, indices, flat.gather(1, indices))
    agree = (trimmed.sign() == trimmed.sum(0).sign()) & (trimmed != 0)
    ties = (trimmed * agree).sum(0) / agree.sum(0).clamp_min(1)
    mask = (
        torch.rand(deltas.shape, generator=torch.Generator().manual_seed(seed)).to(
            deltas.device
        )
        < keep
    )
    cosine = float(F.cosine_similarity(flat[0], flat[1], dim=0))
    if cosine <= -1 + 1e-7:
        raise ValueError("antipodal task vectors")
    return {
        "arithmetic": deltas.sum(0),
        "ties": ties.reshape_as(deltas[0]),
        "dare": (deltas * mask).sum(0) / keep,
        "stock": deltas.mean(0) * (2 * cosine / (1 + cosine)),
    }
