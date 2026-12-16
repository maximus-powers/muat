"""Task-conditioning media and frozen projections for Text-to-LoRA.

Supports swapping the `task_embs` handed to Sakana's vendored `HyperModulator`
while keeping the `TaskEncoder` input width fixed at `PINNED_TASK_EMB_DIM = 1024`
so trainable parameter counts are bit-identical across all conditioning media:

- `gte`: default `Alibaba-NLP/gte-large-en-v1.5` 1024-D text embeddings.
- `muat_probes`: frozen backbone active probe-suffix response contrast.
- `muat_probes_concat`: one normalized contrast block per probe suffix.
- `passive_backbone_concat`: schedule-matched passive blocks.
- `passive_backbone`: FLOP-matched passive backbone hidden-state control.
- `shuffled`: deterministic fixed-point-free derangement of task embeddings.
- `constant`: constant training-mean embedding control.
- `origin`: adapter-disabled zero-delta baseline.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - allows pure-stdlib inspection
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

PINNED_TASK_EMB_DIM = 1024
SHARED_CONDITION_MAX_TOKENS = 512
PROBE_SUFFIX_TOKEN_BUDGET = 64
GTE_TEXT_ENCODER_REPO = "Alibaba-NLP/gte-large-en-v1.5"
GTE_TEXT_ENCODER_REVISION = "104333d6af6f97649377c2afbde10a7704870c7b"
GTE_REMOTE_CODE_REVISION = "40ced75c3017eb27626c9d4ea981bde21a2662f4"
MISTRAL_BACKBONE_REPO = "mistralai/Mistral-7B-Instruct-v0.2"

MEDIUM_GTE = "gte"
MEDIUM_PASSIVE_BACKBONE = "passive_backbone"
MEDIUM_MUAT_PROBES = "muat_probes"
MEDIUM_MUAT_PROBES_CONCAT = "muat_probes_concat"
MEDIUM_PASSIVE_BACKBONE_CONCAT = "passive_backbone_concat"
MEDIUM_SHUFFLED = "shuffled"
MEDIUM_CONSTANT = "constant"
MEDIUM_ORIGIN = "origin"

REGIME_DESCRIPTIONS_ONLY = "descriptions_only"
REGIME_SUPPORT_EXAMPLES = "support_examples"
REGIME_ADAPTER_COMPRESSION = "adapter_compression"
VALID_REGIMES: tuple[str, ...] = (
    REGIME_DESCRIPTIONS_ONLY,
    REGIME_SUPPORT_EXAMPLES,
    REGIME_ADAPTER_COMPRESSION,
)

TRAINED_MEDIA: tuple[str, ...] = (
    MEDIUM_GTE,
    MEDIUM_PASSIVE_BACKBONE,
    MEDIUM_MUAT_PROBES,
    MEDIUM_SHUFFLED,
    MEDIUM_CONSTANT,
)
SFT_TRAINED_MEDIA = (
    MEDIUM_GTE,
    MEDIUM_MUAT_PROBES_CONCAT,
    MEDIUM_MUAT_PROBES,
    MEDIUM_PASSIVE_BACKBONE_CONCAT,
    MEDIUM_SHUFFLED,
    MEDIUM_CONSTANT,
)
SFT_V03_TRAINED_MEDIA = (
    MEDIUM_GTE,
    MEDIUM_MUAT_PROBES,
    "muat_probes_lastlayer",
    MEDIUM_PASSIVE_BACKBONE,
    MEDIUM_SHUFFLED,
    MEDIUM_CONSTANT,
)
VALID_MEDIA: tuple[str, ...] = (*TRAINED_MEDIA, MEDIUM_ORIGIN)

DEFAULT_PROBE_SUFFIXES: tuple[str, ...] = (
    "\n\nSummarize the core rule or invariant needed for this task in one line:",
    "\n\nGive the exact output format and edge cases for this task:",
    "\n\nList the decisive reasoning step that distinguishes correct answers:",
    "\n\nState what mistakes an unadapted model makes on this task:",
)
DEFAULT_N_SUFFIX_PASSES = len(DEFAULT_PROBE_SUFFIXES)
NEUTRAL_BASELINE_TEXT = (
    "General text continuation without task-specific instructions or formatting."
)


def deterministic_derangement(n: int, seed: int) -> list[int]:
    """Return a Sattolo cyclic permutation with `perm[i] != i` for all `i`."""
    if n < 2:
        raise ValueError("A derangement requires at least 2 items.")
    perm = list(range(n))
    rng = random.Random(seed)
    for i in range(n - 1, 0, -1):
        j = rng.randrange(i)
        perm[i], perm[j] = perm[j], perm[i]
    if any(perm[i] == i for i in range(n)):
        raise AssertionError("Derangement contained a fixed point.")
    return perm


def build_length_matched_neutral_ids(
    input_ids: Sequence[int],
    neutral_pool_ids: Sequence[int],
) -> list[int]:
    """Tile/slice a neutral token sequence to match `len(input_ids)` exactly."""
    if not neutral_pool_ids:
        raise ValueError("neutral_pool_ids must be non-empty.")
    target_len = len(input_ids)
    if target_len == 0:
        return []
    reps = (target_len + len(neutral_pool_ids) - 1) // len(neutral_pool_ids)
    return (list(neutral_pool_ids) * reps)[:target_len]


def clip_condition_text_shared_span(
    text: str,
    tokenizers: Sequence[Any] = (),
    *,
    max_tokens: int = SHARED_CONDITION_MAX_TOKENS,
    suffix_budget: int = PROBE_SUFFIX_TOKEN_BUDGET,
) -> str:
    """Clip `text` to one identical span fitting every tokenizer within budget.

    Ensures `gte`, `passive_backbone`, and `muat_probes` receive the exact same
    character span (`<= max_tokens - suffix_budget` tokens under every tokenizer)
    so no medium silently sees longer context than another.
    """
    allowed = int(max_tokens) - int(suffix_budget)
    if allowed <= 0:
        raise ValueError("max_tokens must exceed suffix_budget.")
    clipped = text.strip()
    if not clipped:
        raise ValueError("Conditioning text must be non-empty.")

    if not tokenizers:
        words = clipped.split()
        return " ".join(words[:allowed]) if len(words) > allowed else clipped

    for tok in tokenizers:
        ids = tok.encode(clipped, add_special_tokens=False)
        if len(ids) > allowed:
            ids = ids[:allowed]
            clipped = tok.decode(ids, skip_special_tokens=True).strip()
    # Final check across all tokenizers after cross-tokenizer decode.
    for tok in tokenizers:
        ids = tok.encode(clipped, add_special_tokens=False)
        if len(ids) > allowed:
            clipped = tok.decode(ids[:allowed], skip_special_tokens=True).strip()
    if not clipped:
        raise ValueError("Clipped conditioning text became empty.")
    return clipped


def verify_flop_matched_schedule(
    active_token_counts: Sequence[int],
    passive_token_counts: Sequence[int],
) -> dict[str, Any]:
    """Verify exact token-by-token FLOP parity between active and passive arms."""
    if len(active_token_counts) != len(passive_token_counts):
        raise ValueError(
            "Forward-pass count mismatch between active and passive schedules: "
            f"{len(active_token_counts)} vs {len(passive_token_counts)}"
        )
    if list(active_token_counts) != list(passive_token_counts):
        raise ValueError(
            "Token-length schedule mismatch between active and passive arms."
        )
    return {
        "n_passes": len(active_token_counts),
        "total_tokens": sum(int(x) for x in active_token_counts),
        "matched": True,
    }


def _require_torch() -> Any:
    if torch is None or nn is None:
        raise ImportError("PyTorch is required for tensor projection and probing.")
    return torch


_ModuleBase: type = nn.Module if nn is not None else object


class FrozenOrthonormalProjector(_ModuleBase):  # type: ignore[misc]
    """Train-only frozen linear projector mapping raw features to `1024`-D.

    Registers `mean`, `scale`, and `basis` via `register_buffer(...)` so zero
    trainable parameters are added to `HyperModulator` and `.to(device)` moves
    all buffers cleanly alongside model weights.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int = PINNED_TASK_EMB_DIM,
        *,
        mean: Any = None,
        scale: Any = None,
        basis: Any = None,
        seed: int = 0,
    ) -> None:
        t = _require_torch()
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        if mean is None:
            mean = t.zeros(self.in_dim, dtype=t.float32)
        if scale is None:
            scale = t.ones(self.in_dim, dtype=t.float32)
        if basis is None:
            if self.in_dim == self.out_dim:
                basis = t.eye(self.in_dim, dtype=t.float32)
            else:
                gen = t.Generator().manual_seed(seed)
                raw = t.randn(
                    self.in_dim, self.out_dim, generator=gen, dtype=t.float32
                )
                q, _ = t.linalg.qr(raw, mode="reduced")
                if q.shape[1] < self.out_dim:
                    pad = t.zeros(
                        self.in_dim,
                        self.out_dim - q.shape[1],
                        dtype=t.float32,
                    )
                    q = t.cat([q, pad], dim=1)
                basis = q[:, : self.out_dim].contiguous()
        self.register_buffer("mean", mean.detach().to(t.float32).clone())
        self.register_buffer("scale", scale.detach().to(t.float32).clone())
        self.register_buffer("basis", basis.detach().to(t.float32).clone())

    @classmethod
    def fit_train_only(
        cls,
        train_features: Any,
        *,
        out_dim: int = PINNED_TASK_EMB_DIM,
        eps: float = 1e-6,
        seed: int = 0,
    ) -> FrozenOrthonormalProjector:
        """Fit train-only standardization + orthonormal PCA/QR basis."""
        t = _require_torch()
        x = train_features.detach().to(device="cpu", dtype=t.float32)
        if x.ndim != 2 or x.shape[0] < 2:
            raise ValueError("train_features must be 2-D with at least 2 rows.")
        in_dim = int(x.shape[1])
        mean = x.mean(dim=0)
        std = x.std(dim=0, unbiased=False).clamp_min(eps)
        if in_dim == out_dim:
            return cls(
                in_dim,
                out_dim,
                mean=mean,
                scale=std,
                basis=t.eye(in_dim, dtype=t.float32),
            )
        centered = (x - mean) / std
        _, _, vh = t.linalg.svd(centered, full_matrices=False)
        k = min(int(vh.shape[0]), out_dim)
        basis = vh[:k].T.contiguous()
        if k < out_dim:
            gen = t.Generator().manual_seed(seed)
            extra = t.randn(in_dim, out_dim - k, generator=gen, dtype=t.float32)
            extra = extra - basis @ (basis.T @ extra)
            q_extra, _ = t.linalg.qr(extra, mode="reduced")
            need = out_dim - k
            if q_extra.shape[1] < need:
                pad = t.zeros(in_dim, need - q_extra.shape[1], dtype=t.float32)
                q_extra = t.cat([q_extra, pad], dim=1)
            basis = t.cat([basis, q_extra[:, :need]], dim=1)
        return cls(in_dim, out_dim, mean=mean, scale=std, basis=basis)

    def forward(self, features: Any) -> Any:
        """Project `[..., in_dim]` tensor to `[..., out_dim]` safely across devices."""
        orig_device = features.device
        orig_dtype = features.dtype
        x = features.to(device=self.basis.device, dtype=self.basis.dtype)
        normed = (x - self.mean) / self.scale
        projected = normed @ self.basis
        return projected.to(device=orig_device, dtype=orig_dtype)


def _pool_last_token_layers(
    hidden_states: Sequence[Any],
    tap_layers: Sequence[int],
    attention_mask: Any,
) -> Any:
    t = _require_torch()
    last_idx = attention_mask.sum(dim=1).long() - 1
    batch_idx = t.arange(attention_mask.shape[0], device=attention_mask.device)
    taps = [hidden_states[layer][batch_idx, last_idx].float() for layer in tap_layers]
    return t.cat(taps, dim=-1)


def extract_active_probe_contrast_features(
    model: Any,
    tokenizer: Any,
    descriptions: Sequence[str],
    *,
    tap_layers: Sequence[int],
    probe_suffixes: Sequence[str] = DEFAULT_PROBE_SUFFIXES,
    neutral_text: str = NEUTRAL_BASELINE_TEXT,
    max_tokens: int = SHARED_CONDITION_MAX_TOKENS,
    suffix_budget: int = PROBE_SUFFIX_TOKEN_BUDGET,
    device: str = "cpu",
    concatenate: bool = False,
) -> tuple[Any, list[int]]:
    """Extract frozen-backbone active probe-suffix contrast features.

    For each pre-clipped task description and probe suffix, computes the pooled
    multi-layer hidden-state delta relative to a length-matched neutral baseline
    prompt with the identical suffix, then averages or concatenates responses.
    """
    t = _require_torch()
    neutral_ids = tokenizer.encode(neutral_text, add_special_tokens=False)
    if not neutral_ids:
        neutral_ids = [tokenizer.eos_token_id or 1]

    desc_cap = int(max_tokens) - int(suffix_budget)
    features: list[Any] = []
    token_counts: list[int] = []
    with t.no_grad():
        for desc in descriptions:
            desc_ids = tokenizer.encode(
                desc, add_special_tokens=True, truncation=True, max_length=desc_cap
            )
            matched_neutral = build_length_matched_neutral_ids(desc_ids, neutral_ids)
            deltas: list[Any] = []
            for suffix in probe_suffixes:
                suf_ids = tokenizer.encode(suffix, add_special_tokens=False)
                active_ids = (desc_ids + suf_ids)[:max_tokens]
                base_ids = (matched_neutral + suf_ids)[: len(active_ids)]
                token_counts.extend([len(active_ids), len(base_ids)])
                inp = t.tensor([active_ids, base_ids], dtype=t.long, device=device)
                mask = t.ones_like(inp)
                out = model(
                    input_ids=inp,
                    attention_mask=mask,
                    output_hidden_states=True,
                    use_cache=False,
                )
                pooled = _pool_last_token_layers(out.hidden_states, tap_layers, mask)
                deltas.append(pooled[0] - pooled[1])
            rows = t.stack(deltas)
            if concatenate:
                rows = t.nn.functional.normalize(rows, dim=-1)
            features.append(rows.flatten() if concatenate else rows.mean(0))
    return t.stack(features, dim=0), token_counts


def extract_passive_backbone_features(
    model: Any,
    tokenizer: Any,
    descriptions: Sequence[str],
    *,
    tap_layers: Sequence[int],
    n_suffix_passes: int = DEFAULT_N_SUFFIX_PASSES,
    probe_suffixes: Sequence[str] = DEFAULT_PROBE_SUFFIXES,
    max_tokens: int = SHARED_CONDITION_MAX_TOKENS,
    suffix_budget: int = PROBE_SUFFIX_TOKEN_BUDGET,
    device: str = "cpu",
    concatenate: bool = False,
) -> tuple[Any, list[int]]:
    """Extract FLOP-matched passive backbone hidden-state control features.

    Matches the exact token-length schedule of `extract_active_probe_contrast_features`
    using passive task-description passes without contrast suffixes (Sakana Table 4
    backbone-embedding control).
    """
    t = _require_torch()
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id or 0

    desc_cap = int(max_tokens) - int(suffix_budget)
    features: list[Any] = []
    token_counts: list[int] = []
    with t.no_grad():
        for desc in descriptions:
            desc_ids = tokenizer.encode(
                desc, add_special_tokens=True, truncation=True, max_length=desc_cap
            )
            reps: list[Any] = []
            for suffix in probe_suffixes[:n_suffix_passes]:
                suf_ids = tokenizer.encode(suffix, add_special_tokens=False)
                target_len = min(len(desc_ids) + len(suf_ids), max_tokens)
                padded = desc_ids + [pad_id] * max(0, target_len - len(desc_ids))
                padded = padded[:target_len]
                token_counts.extend([len(padded), len(padded)])
                inp = t.tensor([padded, padded], dtype=t.long, device=device)
                mask = t.zeros_like(inp)
                mask[:, : min(len(desc_ids), target_len)] = 1
                out = model(
                    input_ids=inp,
                    attention_mask=mask,
                    output_hidden_states=True,
                    use_cache=False,
                )
                pooled = _pool_last_token_layers(out.hidden_states, tap_layers, mask)
                reps.append(pooled[0])
            rows = t.stack(reps)
            if concatenate:
                rows = t.nn.functional.normalize(rows, dim=-1)
            features.append(rows.flatten() if concatenate else rows.mean(0))
    return t.stack(features, dim=0), token_counts


def build_medium_embeddings(
    medium: str,
    raw_task_embs: Mapping[str, Any],
    *,
    train_tasks: Sequence[str],
    seed: int = 42,
    out_dim: int = PINNED_TASK_EMB_DIM,
) -> tuple[dict[str, Any], FrozenOrthonormalProjector | None]:
    """Transform per-task embeddings into `1024`-D tensors for `recon_trainer`.

    Returns `(task_embs_dict, projector)` where every tensor has shape
    `[n_descs, out_dim]` and the projector is fitted strictly on `train_tasks`.
    """
    t = _require_torch()
    if medium not in (*TRAINED_MEDIA, *SFT_TRAINED_MEDIA):
        raise ValueError(f"Unsupported trained medium {medium!r}")
    if not train_tasks:
        raise ValueError("train_tasks must be non-empty.")

    sample = next(iter(raw_task_embs.values()))
    in_dim = int(sample.shape[-1])
    projector: FrozenOrthonormalProjector | None = None
    if in_dim != out_dim:
        train_mat = t.cat([raw_task_embs[task] for task in train_tasks], dim=0)
        projector = FrozenOrthonormalProjector.fit_train_only(
            train_mat, out_dim=out_dim, seed=seed
        )

    projected: dict[str, Any] = {}
    for task, emb in raw_task_embs.items():
        projected[task] = projector(emb) if projector is not None else emb.clone()

    if medium == MEDIUM_SHUFFLED:
        ordered = sorted(train_tasks)
        perm = deterministic_derangement(len(ordered), seed=seed)
        shuffled = dict(projected)
        for src_idx, dst_idx in enumerate(perm):
            shuffled[ordered[src_idx]] = projected[ordered[dst_idx]].clone()
        return shuffled, projector

    if medium == MEDIUM_CONSTANT:
        train_cat = t.cat([projected[task] for task in train_tasks], dim=0)
        mean_vec = train_cat.mean(dim=0, keepdim=True)
        constant = {
            task: mean_vec.expand_as(emb).clone() for task, emb in projected.items()
        }
        return constant, projector

    return projected, projector
