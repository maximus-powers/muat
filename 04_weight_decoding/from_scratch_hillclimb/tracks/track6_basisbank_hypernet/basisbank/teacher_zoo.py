"""Opaque black-box teacher logit zoo and behavioral fingerprint coordinate extractor.

All teacher endpoints are wrapped inside strict forward-logit closures (`@torch.no_grad()`):
no `.parameters()`, `.state_dict()`, or tensor weights are ever exposed to the hypernetwork.
Behavioral coordinates z_m in R^{d_z} are computed purely from black-box output log-probabilities
on the disjoint behavioral conditioning probe panel P_cond.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class OracleAudit:
    oracle_id: str
    repo_id: str
    query_calls: int = 0
    queried_tokens: int = 0


class BlackBoxLogitOracle:
    """Closure-isolated black-box causal LM logit endpoint (zero weight access)."""

    def __init__(self, oracle_id: str, repo_id: str, device: torch.device) -> None:
        self.audit = OracleAudit(oracle_id=oracle_id, repo_id=repo_id)
        # Load inside local scope so `self` never holds a reference to an nn.Module!
        eval_dtype = torch.float16 if device.type == "cuda" else torch.float32
        _private_model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            torch_dtype=eval_dtype,
            trust_remote_code=False,
        )
        _private_model.to(device)
        _private_model.eval()
        for p in _private_model.parameters():
            p.requires_grad_(False)

        @torch.no_grad()
        def _query_fn(input_ids: torch.Tensor) -> torch.Tensor:
            self.audit.query_calls += 1
            self.audit.queried_tokens += int(input_ids.numel())
            out = _private_model(input_ids=input_ids, use_cache=False)
            return out.logits[..., :49152].detach()

        def _release_fn() -> None:
            nonlocal _private_model
            del _private_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self._query_fn: Callable[[torch.Tensor], torch.Tensor] = _query_fn
        self._release_fn: Callable[[], None] = _release_fn

    def query_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self._query_fn(input_ids)

    def release(self) -> None:
        self._release_fn()


DEFAULT_TEACHER_SPECS: list[tuple[str, str]] = [
    ("z1_prose_base", "HuggingFaceTB/SmolLM2-360M"),
    ("z2_math_instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"),
    ("z3_code_v1_instruct", "HuggingFaceTB/SmolLM-360M-Instruct"),
]


class BlackBoxTeacherZoo:
    """Multi-model black-box teacher logit zoo (>= 3 distinct non-donor checkpoints)."""

    def __init__(
        self,
        device: torch.device,
        specs: list[tuple[str, str]] | None = None,
    ) -> None:
        self.device = device
        chosen_specs = specs or DEFAULT_TEACHER_SPECS
        self.tokenizer = AutoTokenizer.from_pretrained(
            chosen_specs[0][1], trust_remote_code=False
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id or 0

        base_vocab = self.tokenizer.get_vocab()
        self.oracles: dict[str, BlackBoxLogitOracle] = {}
        for oid, repo_id in chosen_specs:
            tok_check = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=False)
            if len(tok_check) != len(base_vocab):
                raise ValueError(
                    f"Tokenizer vocab size mismatch for {repo_id}: {len(tok_check)} != {len(base_vocab)}"
                )
            self.oracles[oid] = BlackBoxLogitOracle(oid, repo_id, device)

    def query(self, oracle_id: str, input_ids: torch.Tensor) -> torch.Tensor:
        return self.oracles[oracle_id].query_logits(input_ids)

    @torch.no_grad()
    def query_ensemble(
        self,
        weights: dict[str, float],
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Log-linear black-box logit combination sum_m w_m * logits_m(x)."""
        acc: torch.Tensor | None = None
        for oid, w in weights.items():
            if abs(w) < 1e-6:
                continue
            lg = self.oracles[oid].query_logits(input_ids).to(torch.float32)
            acc = (lg * w) if acc is None else (acc + lg * w)
        assert acc is not None
        return acc.to(torch.float16 if self.device.type == "cuda" else torch.float32)

    @torch.no_grad()
    def extract_behavioral_coordinates(
        self,
        p_cond_prompts: list[str],
        coord_dim: int = 32,
        proj_seed: int = 77123,
    ) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        """Derive behavioral coordinates z_m in R^{coord_dim} purely from P_cond output logits."""
        raw_vecs: dict[str, torch.Tensor] = {}
        sig_hashes: dict[str, str] = {}

        # Fixed Johnson-Lindenstrauss projection over top-2048 centered log-probs + entropy summaries
        vocab_slice = min(2048, len(self.tokenizer))
        gen = torch.Generator(device="cpu").manual_seed(proj_seed)
        jl_mat = torch.randn((vocab_slice, 16), generator=gen, dtype=torch.float32) / (
            float(vocab_slice) ** 0.5
        )

        for oid, oracle in self.oracles.items():
            feats: list[torch.Tensor] = []
            for prompt in p_cond_prompts:
                ids = self.tokenizer.encode(prompt, add_special_tokens=False)[:96]
                inp = torch.tensor(ids, dtype=torch.long, device=self.device).unsqueeze(0)
                logits = oracle.query_logits(inp)[0, -1, :].to(torch.float32).cpu()
                logp = F.log_softmax(logits, dim=-1)
                probs = logp.exp()
                entropy = -(probs * logp).sum().unsqueeze(0)
                top5 = torch.topk(probs, k=5).values
                stats = torch.cat(
                    [
                        entropy / 10.0,
                        top5[0:1],
                        top5.sum().unsqueeze(0),
                        logits.std().unsqueeze(0) / 5.0,
                    ],
                    dim=0,
                )
                centered = logp[:vocab_slice] - logp[:vocab_slice].mean()
                sketch = centered @ jl_mat
                feats.append(torch.cat([stats, sketch], dim=0))

            full_f = torch.cat(feats, dim=0)  # [len(P_cond) * feat_per_prompt]
            raw_vecs[oid] = full_f
            h = hashlib.sha256(full_f.contiguous().numpy().tobytes()).hexdigest()
            sig_hashes[oid] = h

        # Project centered behavioral signatures + canonical orthogonal basis into R^{coord_dim}
        oids = sorted(raw_vecs.keys())
        stacked = torch.stack([raw_vecs[k] for k in oids], dim=0)  # [M, D_f]
        centered_mat = stacked - stacked.mean(dim=0, keepdim=True)
        proj_w = torch.randn(
            (centered_mat.shape[1], coord_dim), generator=gen, dtype=torch.float32
        )
        q_proj, _ = torch.linalg.qr(proj_w, mode="reduced")
        coords_raw = centered_mat @ q_proj  # [M, coord_dim]

        # Whiten/orthonormalize across the M distinct behavioral profiles so z_1, z_2, z_3
        # span an exact unit-norm behavioral simplex in R^{coord_dim}
        q_m, r_m = torch.linalg.qr(coords_raw.T, mode="reduced")
        signs = torch.where(torch.diag(r_m) >= 0.0, 1.0, -1.0)
        ortho_coords = (q_m * signs.unsqueeze(0)).T  # [M, coord_dim], unit-norm & orthogonal

        coords = {oid: ortho_coords[idx].contiguous() for idx, oid in enumerate(oids)}
        return coords, sig_hashes

    def audit_summary(self) -> list[dict[str, object]]:
        return [
            {
                "oracle_id": o.audit.oracle_id,
                "repo_id": o.audit.repo_id,
                "query_calls": o.audit.query_calls,
                "queried_tokens": o.audit.queried_tokens,
                "weights_accessed": False,
            }
            for o in self.oracles.values()
        ]

    def release_all(self) -> None:
        for o in list(self.oracles.values()):
            o.release()
        self.oracles.clear()


def chunked_functional_kl_and_ce_loss(
    student_hidden: torch.Tensor,
    lm_head_fn: Callable[[torch.Tensor], torch.Tensor],
    teacher_logits: torch.Tensor,
    input_ids: torch.Tensor,
    temperature: float = 1.5,
    kl_weight: float = 0.85,
    chunk_tokens: int = 1024,
) -> tuple[torch.Tensor, float, float]:
    """Memory-bounded exact full-vocabulary functional KL + next-token CE on T4."""
    s_hid = student_hidden[:, :-1, :].reshape(-1, student_hidden.shape[-1])
    t_pred = teacher_logits[:, :-1, :].reshape(-1, teacher_logits.shape[-1])
    targets = input_ids[:, 1:].reshape(-1)
    n_tok = int(targets.numel())

    total_loss = torch.zeros((), device=student_hidden.device, dtype=torch.float32)
    kl_val_acc = 0.0
    ce_val_acc = 0.0
    tau2 = float(temperature * temperature)

    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        frac = float(end - start) / float(n_tok)

        s_logits = lm_head_fn(s_hid[start:end]).to(torch.float32)
        t_logits = t_pred[start:end].to(torch.float32)

        s_logp_tau = F.log_softmax(s_logits / temperature, dim=-1)
        with torch.no_grad():
            t_logp_tau = F.log_softmax(t_logits / temperature, dim=-1)

        kl_part = F.kl_div(s_logp_tau, t_logp_tau, log_target=True, reduction="batchmean") * tau2
        ce_part = F.cross_entropy(s_logits, targets[start:end], reduction="mean")

        step_loss = kl_weight * kl_part + (1.0 - kl_weight) * ce_part
        total_loss = total_loss + frac * step_loss
        kl_val_acc += frac * float(kl_part.detach().item())
        ce_val_acc += frac * float(ce_part.detach().item())

    return total_loss, kl_val_acc, ce_val_acc


def partitioned_topk_functional_kl_and_ce_loss(
    student_hidden: torch.Tensor,
    lm_head_fn: Callable[[torch.Tensor], torch.Tensor],
    teacher_top_logp_f16: torch.Tensor,
    teacher_top_idx_i16: torch.Tensor,
    input_ids: torch.Tensor,
    kl_weight: float = 0.80,
    chunk_tokens: int = 2048,
) -> tuple[torch.Tensor, float, float]:
    """T4 FP16-Tensor-Core accelerated exact (K+1)-bucket partitioned tau=1.0 KL + CE.

    Runs lm_head_fast in FP16 Tensor Cores (`65 TFLOPS` on T4), computes a single FP32
    full-vocabulary `log_softmax` so all 49,152 rows of `U_vocab` receive exact partition
    gradients, and evaluates exact `(K+1)`-bucket KL (top-K probabilities + tail mass)
    plus ground-truth next-token NLL without a second `log_softmax` or 49k-tail noise.
    """
    _bsz, seq_len, d_model = student_hidden.shape
    pred_len = seq_len - 1
    s_hid = student_hidden[:, :pred_len, :].reshape(-1, d_model)
    k_top = teacher_top_logp_f16.shape[-1]
    t_lp_flat = teacher_top_logp_f16[:, :pred_len, :].reshape(-1, k_top)
    t_id_flat = teacher_top_idx_i16[:, :pred_len, :].reshape(-1, k_top)
    targets = input_ids[:, 1 : pred_len + 1].reshape(-1)
    n_tok = int(targets.numel())

    total_loss = torch.zeros((), device=student_hidden.device, dtype=torch.float32)
    kl_val_acc = 0.0
    ce_val_acc = 0.0

    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        frac = float(end - start) / float(n_tok)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            s_logits_fp16 = lm_head_fn(s_hid[start:end])
        s_logp = F.log_softmax(s_logits_fp16.to(torch.float32), dim=-1)

        with torch.no_grad():
            t_idx = t_id_flat[start:end].to(torch.int64) + 32768
            t_logp = t_lp_flat[start:end].to(torch.float32)
            t_probs = t_logp.exp()
            t_tail = (1.0 - t_probs.sum(dim=-1)).clamp(min=1e-6)
            t_tail_log = t_tail.log()

        s_top_logp = torch.gather(s_logp, -1, t_idx)
        s_tail = (1.0 - s_top_logp.exp().sum(dim=-1)).clamp(min=1e-6)

        kl_top = (t_probs * (t_logp - s_top_logp)).sum(dim=-1)
        kl_tail = t_tail * (t_tail_log - s_tail.log())
        kl_part = (kl_top + kl_tail).mean()

        ce_part = -s_logp.gather(-1, targets[start:end].unsqueeze(-1)).squeeze(-1).mean()
        step_loss = kl_weight * kl_part + (1.0 - kl_weight) * ce_part
        total_loss = total_loss + frac * step_loss
        kl_val_acc += frac * float(kl_part.detach().item())
        ce_val_acc += frac * float(ce_part.detach().item())

    return total_loss, kl_val_acc, ce_val_acc

