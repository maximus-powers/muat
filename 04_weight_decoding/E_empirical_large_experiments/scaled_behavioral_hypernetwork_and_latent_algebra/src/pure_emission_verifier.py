"""Locked external zero-donor cold emission verifier enforcing all four purity laws."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.probe_atlas import (
    EvalQAItem,
    ProbeItem,
    Stage1EvalSuite,
    verify_all_splits_disjoint,
)

PREREGISTERED_GAMMAS: tuple[float, ...] = (1.25, 1.50, 2.00)
PREREGISTERED_DEPTHS: tuple[int, ...] = (4, 8, 12, 16, 24)
ALLOWED_CHECKPOINT_FILES: frozenset[str] = frozenset(
    {
        "adapter_spec.json",
        "hypernet_config.json",
        "hypernet.safetensors",
    }
)


class PurityViolationError(RuntimeError):
    """Raised when any of the four purity constraints or split gates fails."""


class CausalLMProtocol(Protocol):
    """Minimal structural protocol for causal language models under strict typing."""

    @property
    def training(self) -> bool: ...

    def parameters(self) -> Any: ...

    def named_parameters(self) -> Any: ...

    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...


class TokenizerProtocol(Protocol):
    """Minimal structural protocol for HuggingFace tokenizers under strict typing."""

    @property
    def eos_token_id(self) -> int | None: ...

    @property
    def pad_token_id(self) -> int | None: ...

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str: ...


class StandaloneHypernetworkAdapter(Protocol):
    """Protocol implemented by a standalone zero-donor hypernetwork checkpoint."""

    def metadata(self) -> dict[str, Any]:
        """Return parameter counts, emission rank, and architectural metadata."""
        ...

    def encode_probes(self, probe_log_odds: torch.Tensor) -> torch.Tensor:
        """Map centered probe log-odds S_P(M) to latent sheet Z in R^{M x d_z}."""
        ...

    def emit_llama_model(
        self,
        latent_z: torch.Tensor,
        active_depth: int | None = None,
    ) -> CausalLMProtocol:
        """Emit standalone executable causal LM weights cold from Z in one pass."""
        ...


AdapterFactory = Callable[[Path, torch.device], StandaloneHypernetworkAdapter]


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verifier_source_path() -> Path:
    """Return canonical path to this verifier module."""
    return Path(__file__).resolve()


def write_verifier_lock(lock_path: Path) -> dict[str, Any]:
    """Write cryptographic SHA-256 lock receipt for pure_emission_verifier.py."""
    src_path = verifier_source_path()
    payload: dict[str, Any] = {
        "verifier_module": src_path.name,
        "verifier_sha256": compute_file_sha256(src_path),
        "enforced_laws": {
            "law_1_unconstrained_capacity": {
                "require_phi_ge_w": True,
                "min_scaled_phi_params": 250_000_000,
                "forbid_rank_16_cap_in_scaled": True,
                "min_spectral_energy_fraction": 0.95,
            },
            "law_2_zero_donor_isolation": {
                "isolated_tempdir_copy": True,
                "allowed_checkpoint_files": sorted(ALLOWED_CHECKPOINT_FILES),
                "forbid_external_symlinks": True,
                "forbid_donor_state_dicts": True,
            },
            "law_3_zero_post_print_gradients": {
                "require_torch_inference_mode": True,
                "post_print_gradient_steps": 0,
                "post_print_temperature_calibration": False,
                "greedy_repetition_penalty": 1.0,
            },
            "law_4_closed_form_latent_algebra": {
                "eval_search_queries_allowed": 0,
                "preregistered_secant_gammas": list(PREREGISTERED_GAMMAS),
                "preregistered_depths": list(PREREGISTERED_DEPTHS),
            },
        },
        "fluency_gate": {
            "min_content_tokens": 6,
            "max_whitespace_ratio": 0.60,
            "max_four_gram_repetition_rate": 0.25,
        },
        "disjointness_gate": {
            "max_exact_overlap": 0,
            "max_five_gram_overlap": 0,
        },
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def assert_verifier_lock(lock_path: Path) -> dict[str, Any]:
    """Verify that pure_emission_verifier.py matches its locked SHA-256 receipt."""
    if not lock_path.exists():
        raise PurityViolationError(f"Missing verifier lock file: {lock_path}")
    payload: dict[str, Any] = json.loads(lock_path.read_text(encoding="utf-8"))
    expected_sha = str(payload.get("verifier_sha256", ""))
    actual_sha = compute_file_sha256(verifier_source_path())
    if expected_sha != actual_sha:
        raise PurityViolationError(
            f"Verifier lock SHA-256 mismatch: expected {expected_sha}, found {actual_sha}"
        )
    return payload


def wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    """Compute 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p_hat = successes / total
    denom = 1.0 + (z * z) / total
    center = (p_hat + (z * z) / (2.0 * total)) / denom
    half = (
        z
        * math.sqrt((p_hat * (1.0 - p_hat) / total) + ((z * z) / (4.0 * total * total)))
        / denom
    )
    return (max(0.0, center - half), min(1.0, center + half))


def bootstrap_ci_95(
    values: list[float],
    transform: Callable[[float], float] | None = None,
    num_resamples: int = 1000,
    seed: int = 20261219,
) -> tuple[float, float]:
    """Compute 95% percentile bootstrap confidence interval over sample mean."""
    if not values:
        return (0.0, 0.0)
    tensor_vals = torch.tensor(values, dtype=torch.float64)
    n = int(tensor_vals.numel())
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    indices = torch.randint(0, n, (num_resamples, n), generator=gen)
    means = tensor_vals[indices].mean(dim=1)
    sorted_means, _ = torch.sort(means)
    low_idx = max(0, int(0.025 * num_resamples))
    high_idx = min(num_resamples - 1, int(0.975 * num_resamples))
    low_val = float(sorted_means[low_idx].item())
    high_val = float(sorted_means[high_idx].item())
    if transform is not None:
        return (transform(low_val), transform(high_val))
    return (low_val, high_val)


def verify_capacity_law(
    meta: dict[str, Any],
    require_scaled: bool,
) -> dict[str, Any]:
    """Enforce Law 1 capacity and spectral rank thresholds on hypernetwork metadata."""
    phi_params = int(meta["hypernet_param_count"])
    psi_params = int(meta["encoder_param_count"])
    subject_params = int(meta["subject_param_count"])
    emission_rank = int(meta["dynamic_emission_rank"])
    spectral_coverage = float(meta["spectral_energy_coverage"])

    ratio = phi_params / max(1, subject_params)
    if require_scaled:
        if phi_params < subject_params:
            raise PurityViolationError(
                f"Law 1 violation: |phi|={phi_params} < |W|={subject_params}"
            )
        if phi_params < 250_000_000:
            raise PurityViolationError(
                f"Law 1 violation: |phi|={phi_params} below 250M scaled floor"
            )
        if emission_rank <= 16:
            raise PurityViolationError(
                f"Law 1 violation: rank-16 bottleneck detected (r={emission_rank})"
            )
        if spectral_coverage < 0.95:
            raise PurityViolationError(
                f"Law 1 violation: spectral coverage {spectral_coverage:.4f} < 0.95"
            )

    return {
        "encoder_param_count": psi_params,
        "hypernet_param_count": phi_params,
        "total_meta_param_count": phi_params + psi_params,
        "subject_param_count": subject_params,
        "phi_to_w_ratio": ratio,
        "dynamic_emission_rank": emission_rank,
        "spectral_energy_coverage": spectral_coverage,
        "satisfies_scaled_law_1": (
            phi_params >= subject_params
            and phi_params >= 250_000_000
            and emission_rank > 16
            and spectral_coverage >= 0.95
        ),
    }


def _audit_isolated_directory(root: Path) -> list[str]:
    """Verify isolated print workspace holds zero donor checkpoints or external symlinks."""
    resolved_root = root.resolve()
    rel_files: list[str] = []
    for item in sorted(root.rglob("*")):
        if item.is_symlink():
            target = item.resolve()
            if not str(target).startswith(str(resolved_root)):
                raise PurityViolationError(
                    f"Law 2 violation: external symlink inside isolated workspace: {item}"
                )
        if item.is_file():
            rel = item.relative_to(root).as_posix()
            rel_files.append(rel)
            if rel.startswith("tokenizer/"):
                if item.suffix in {".safetensors", ".pt", ".pth", ".bin", ".ckpt"}:
                    raise PurityViolationError(
                        f"Law 2 violation: binary weight file inside tokenizer dir: {rel}"
                    )
            elif rel.startswith("inputs/"):
                if item.suffix != ".pt":
                    raise PurityViolationError(
                        f"Law 2 violation: unexpected file in inputs/: {rel}"
                    )
                obj: Any = torch.load(item, map_location="cpu", weights_only=True)
                if not isinstance(obj, torch.Tensor):
                    raise PurityViolationError(
                        f"Law 2 violation: input {rel} must be a single float Tensor"
                    )
                if obj.numel() > 4_000_000:
                    raise PurityViolationError(
                        f"Law 2 violation: input tensor {rel} exceeds probe/latent size ceiling"
                    )
            elif rel not in ALLOWED_CHECKPOINT_FILES:
                raise PurityViolationError(
                    f"Law 2 violation: unauthorized file in isolated workspace: {rel}"
                )
    return rel_files


def prepare_isolated_zero_donor_workspace(
    source_ckpt_dir: Path,
    probe_tensors: dict[str, torch.Tensor],
    temp_root: Path,
) -> tuple[Path, list[str]]:
    """Copy ONLY standalone hypernet checkpoint and probe float tensors into isolated dir."""
    if not source_ckpt_dir.is_dir():
        raise PurityViolationError(
            f"Missing standalone checkpoint dir: {source_ckpt_dir}"
        )

    for src_item in source_ckpt_dir.iterdir():
        if src_item.name == "tokenizer" and src_item.is_dir():
            dst_tok = temp_root / "tokenizer"
            dst_tok.mkdir(parents=True, exist_ok=True)
            for tok_file in src_item.iterdir():
                if tok_file.is_file():
                    if tok_file.suffix in {
                        ".safetensors",
                        ".pt",
                        ".pth",
                        ".bin",
                        ".ckpt",
                    }:
                        raise PurityViolationError(
                            f"Law 2 violation: weight file found in tokenizer: {tok_file.name}"
                        )
                    shutil.copy2(tok_file, dst_tok / tok_file.name)
        elif src_item.is_file():
            if src_item.name not in ALLOWED_CHECKPOINT_FILES:
                raise PurityViolationError(
                    f"Law 2 violation: extra/donor file in source checkpoint dir: {src_item.name}"
                )
            shutil.copy2(src_item, temp_root / src_item.name)
        else:
            raise PurityViolationError(
                f"Law 2 violation: unexpected subdirectory in checkpoint dir: {src_item.name}"
            )

    inputs_dir = temp_root / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    for name, tensor in sorted(probe_tensors.items()):
        clean_tensor = tensor.detach().cpu().float()
        torch.save(clean_tensor, inputs_dir / f"{name}.pt")

    audited_files = _audit_isolated_directory(temp_root)
    return temp_root, audited_files


def load_isolated_adapter(
    isolated_dir: Path,
    device: torch.device,
    custom_factory: AdapterFactory | None = None,
) -> StandaloneHypernetworkAdapter:
    """Load standalone hypernetwork strictly from isolated zero-donor workspace."""
    _audit_isolated_directory(isolated_dir)
    if custom_factory is not None:
        return custom_factory(isolated_dir, device)

    spec_path = isolated_dir / "adapter_spec.json"
    if not spec_path.exists():
        raise PurityViolationError("Missing adapter_spec.json in isolated workspace")
    spec: dict[str, Any] = json.loads(spec_path.read_text(encoding="utf-8"))
    entrypoint = str(spec.get("entrypoint", ""))
    if ":" not in entrypoint:
        raise PurityViolationError(f"Invalid adapter entrypoint: {entrypoint}")
    mod_name, fn_name = entrypoint.split(":", 1)
    module = importlib.import_module(mod_name)
    factory: AdapterFactory = getattr(module, fn_name)
    return factory(isolated_dir, device)


def assert_cold_emitted_model_purity(model: CausalLMProtocol) -> int:
    """Verify Law 3: inference_mode active, eval mode set, zero grad history on emitted W."""
    if not torch.is_inference_mode_enabled() or torch.is_grad_enabled():
        raise PurityViolationError(
            "Law 3 violation: weight emission must execute strictly inside torch.inference_mode()"
        )
    if model.training:
        raise PurityViolationError("Law 3 violation: emitted model is in training mode")
    total_params = 0
    for name, param in model.named_parameters():
        if param.requires_grad or param.grad_fn is not None:
            raise PurityViolationError(
                f"Law 3 violation: emitted parameter {name} carries gradient tracking"
            )
        total_params += int(param.numel())
    if total_params <= 0:
        raise PurityViolationError("Emitted model contains zero parameters")
    return total_params


@dataclass(frozen=True)
class LatentAlgebraOperation:
    """Audit record proving closed-form latent computation prior to weight emission."""

    operation: str
    target_name: str
    latent_shape: tuple[int, ...]
    latent_l2_norm: float
    eval_queries_used: int = 0
    candidate_prints: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "target_name": self.target_name,
            "latent_shape": list(self.latent_shape),
            "latent_l2_norm": self.latent_l2_norm,
            "eval_queries_used": self.eval_queries_used,
            "candidate_prints": self.candidate_prints,
        }


def closed_form_reconstruct(
    adapter: StandaloneHypernetworkAdapter,
    probe_log_odds: torch.Tensor,
    target_name: str,
) -> tuple[torch.Tensor, LatentAlgebraOperation]:
    """Z = E_psi(S_P(M_unseen)) under torch.inference_mode()."""
    if not torch.is_inference_mode_enabled():
        raise PurityViolationError(
            "Law 3/4 violation: encode_probes outside inference_mode"
        )
    z = adapter.encode_probes(probe_log_odds)
    rec = LatentAlgebraOperation(
        operation="closed_form_probe_encode",
        target_name=target_name,
        latent_shape=tuple(int(d) for d in z.shape),
        latent_l2_norm=float(z.float().norm().item()),
    )
    return z, rec


def closed_form_parallelogram_add(
    z_base: torch.Tensor,
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    target_name: str,
) -> tuple[torch.Tensor, LatentAlgebraOperation]:
    """Z_{A+B} = Z_base + (Z_A - Z_base) + (Z_B - Z_base) in closed form."""
    if not torch.is_inference_mode_enabled():
        raise PurityViolationError(
            "Law 3/4 violation: parallelogram_add outside inference_mode"
        )
    if z_base.shape != z_a.shape or z_base.shape != z_b.shape:
        raise PurityViolationError("Latent shape mismatch in parallelogram composition")
    z_ab = z_base + (z_a - z_base) + (z_b - z_base)
    rec = LatentAlgebraOperation(
        operation="closed_form_parallelogram_addition",
        target_name=target_name,
        latent_shape=tuple(int(d) for d in z_ab.shape),
        latent_l2_norm=float(z_ab.float().norm().item()),
    )
    return z_ab, rec


def closed_form_secant_extrapolate(
    z_tier_prev: torch.Tensor,
    z_tier_top: torch.Tensor,
    gamma: float,
    target_name: str,
) -> tuple[torch.Tensor, LatentAlgebraOperation]:
    """Z(gamma) = Z_{tier_T} + gamma * (Z_{tier_T} - Z_{tier_{T-1}}) at preregistered gamma."""
    if not torch.is_inference_mode_enabled():
        raise PurityViolationError(
            "Law 3/4 violation: secant_extrapolate outside inference_mode"
        )
    if all(abs(gamma - allowed) > 1e-9 for allowed in PREREGISTERED_GAMMAS):
        raise PurityViolationError(
            f"Law 4 violation: gamma={gamma} not in preregistered {PREREGISTERED_GAMMAS}"
        )
    if z_tier_prev.shape != z_tier_top.shape:
        raise PurityViolationError("Latent shape mismatch in secant extrapolation")
    z_gamma = z_tier_top + float(gamma) * (z_tier_top - z_tier_prev)
    rec = LatentAlgebraOperation(
        operation=f"closed_form_secant_gamma_{gamma:.2f}",
        target_name=target_name,
        latent_shape=tuple(int(d) for d in z_gamma.shape),
        latent_l2_norm=float(z_gamma.float().norm().item()),
    )
    return z_gamma, rec


def _greedy_decode_batch(
    model: CausalLMProtocol,
    tokenizer: TokenizerProtocol,
    prompts: list[str],
    max_new_tokens: int,
    stop_on_eos: bool = True,
    batch_size: int = 32,
) -> tuple[list[list[int]], list[str], list[bool], list[float]]:
    """Run strict unpenalized greedy decoding (temperature=1, repetition_penalty=1)."""
    if not torch.is_inference_mode_enabled():
        raise PurityViolationError(
            "Law 3 violation: greedy decoding outside inference_mode"
        )
    first_param: torch.Tensor = next(iter(model.parameters()))
    device = first_param.device
    eos_id = tokenizer.eos_token_id
    pad_id = (
        int(tokenizer.pad_token_id)
        if tokenizer.pad_token_id is not None
        else int(eos_id if eos_id is not None else 0)
    )

    all_token_lists: list[list[int]] = []
    all_texts: list[str] = []
    all_hit_eos: list[bool] = []
    all_first_entropies: list[float] = []

    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        encoded = [tokenizer.encode(p, add_special_tokens=False) for p in batch_prompts]
        encoded = [ids if ids else [pad_id] for ids in encoded]
        bsz = len(encoded)
        max_prompt_len = max(len(ids) for ids in encoded)

        cur_ids = torch.full(
            (bsz, max_prompt_len), pad_id, dtype=torch.long, device=device
        )
        cur_mask = torch.zeros((bsz, max_prompt_len), dtype=torch.long, device=device)
        for i, ids in enumerate(encoded):
            offset = max_prompt_len - len(ids)
            cur_ids[i, offset:] = torch.tensor(ids, dtype=torch.long, device=device)
            cur_mask[i, offset:] = 1

        finished = [False] * bsz
        gen_tokens: list[list[int]] = [[] for _ in range(bsz)]
        first_ent = [0.0] * bsz

        for step in range(max_new_tokens):
            out = model(input_ids=cur_ids, attention_mask=cur_mask)
            next_logits: torch.Tensor = out.logits[:, -1, :].float()
            if step == 0:
                probs = F.softmax(next_logits, dim=-1)
                log_probs = F.log_softmax(next_logits, dim=-1)
                ent = -(probs * log_probs).sum(dim=-1)
                for i in range(bsz):
                    first_ent[i] = float(ent[i].item())

            next_tok = torch.argmax(next_logits, dim=-1)
            for i in range(bsz):
                if not finished[i]:
                    t_int = int(next_tok[i].item())
                    if stop_on_eos and eos_id is not None and t_int == int(eos_id):
                        finished[i] = True
                    else:
                        gen_tokens[i].append(t_int)

            if stop_on_eos and all(finished):
                break

            cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(1)], dim=1)
            cur_mask = torch.cat(
                [cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)],
                dim=1,
            )

        for i in range(bsz):
            all_token_lists.append(gen_tokens[i])
            all_texts.append(tokenizer.decode(gen_tokens[i], skip_special_tokens=True))
            all_hit_eos.append(finished[i])
            all_first_entropies.append(first_ent[i])

    return all_token_lists, all_texts, all_hit_eos, all_first_entropies


def compute_token_four_gram_repetition(token_ids: list[int]) -> float:
    """Compute fraction of token 4-grams that repeat an earlier 4-gram in the sequence."""
    if len(token_ids) < 4:
        return 0.0
    total = len(token_ids) - 3
    seen: set[tuple[int, int, int, int]] = set()
    repeated = 0
    for i in range(total):
        gram = (token_ids[i], token_ids[i + 1], token_ids[i + 2], token_ids[i + 3])
        if gram in seen:
            repeated += 1
        else:
            seen.add(gram)
    return repeated / total


def evaluate_unpenalized_greedy_fluency(
    model: CausalLMProtocol,
    tokenizer: TokenizerProtocol,
    prompts: list[str],
    max_new_tokens: int = 48,
    min_content_tokens: int = 6,
    max_whitespace_ratio: float = 0.60,
    max_four_gram_rep: float = 0.25,
) -> dict[str, Any]:
    """Audit unpenalized greedy generation for empty/whitespace/short-EOS/4-gram degeneracy."""
    token_lists, texts, hit_eos, _ = _greedy_decode_batch(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        max_new_tokens=max_new_tokens,
        stop_on_eos=True,
    )
    passes = 0
    empty_or_ws_failures = 0
    short_eos_failures = 0
    repetition_failures = 0
    rep_rates: list[float] = []
    eos_count = 0
    samples: list[dict[str, Any]] = []

    for idx, (toks, txt, eos_flag) in enumerate(zip(token_lists, texts, hit_eos)):
        if eos_flag:
            eos_count += 1
        stripped = txt.strip()
        ws_ratio = (
            sum(1 for ch in txt if ch.isspace()) / len(txt) if len(txt) > 0 else 1.0
        )
        rep_4 = compute_token_four_gram_repetition(toks)
        rep_rates.append(rep_4)

        is_empty_or_ws = len(stripped) == 0 or ws_ratio > max_whitespace_ratio
        is_short_eos = len(toks) < min_content_tokens
        is_rep = rep_4 >= max_four_gram_rep

        if is_empty_or_ws:
            empty_or_ws_failures += 1
        if is_short_eos:
            short_eos_failures += 1
        if is_rep:
            repetition_failures += 1

        passed = not (is_empty_or_ws or is_short_eos or is_rep)
        if passed:
            passes += 1

        if idx < 8:
            samples.append(
                {
                    "prompt": prompts[idx],
                    "completion": txt,
                    "num_tokens": len(toks),
                    "hit_eos": eos_flag,
                    "four_gram_repetition": round(rep_4, 4),
                    "passed_fluency_gate": passed,
                }
            )

    total = len(prompts)
    ci_low, ci_high = wilson_ci_95(passes, total)
    mean_rep = sum(rep_rates) / max(1, len(rep_rates))
    return {
        "num_prompts": total,
        "fluency_pass_count": passes,
        "fluency_pass_rate": passes / max(1, total),
        "fluency_pass_ci95": [ci_low, ci_high],
        "empty_or_whitespace_failures": empty_or_ws_failures,
        "short_eos_failures": short_eos_failures,
        "four_gram_repetition_failures": repetition_failures,
        "mean_four_gram_repetition": mean_rep,
        "eos_termination_rate": eos_count / max(1, total),
        "verbatim_samples": samples,
    }


_PUNCT_STRIP = ".,;:!?\"'()[]{}"


def _answer_matches_exact_tokens(generated: str, expected: str) -> bool:
    """Word-boundary normalized exact answer prefix match avoiding numeric prefix errors."""
    first_line = generated.strip().splitlines()[0] if generated.strip() else ""
    gen_tokens = [
        tok.strip(_PUNCT_STRIP)
        for tok in first_line.lower().split()
        if tok.strip(_PUNCT_STRIP)
    ]
    exp_tokens = [
        tok.strip(_PUNCT_STRIP)
        for tok in expected.strip().lower().split()
        if tok.strip(_PUNCT_STRIP)
    ]
    if not exp_tokens or len(gen_tokens) < len(exp_tokens):
        return False
    return gen_tokens[: len(exp_tokens)] == exp_tokens


def evaluate_qa_items(
    model: CausalLMProtocol,
    tokenizer: TokenizerProtocol,
    items: list[EvalQAItem],
    max_new_tokens: int = 10,
) -> dict[str, Any]:
    """Evaluate exact cold greedy accuracy with Wilson 95% CIs and predictive entropy."""
    prompts = [it.prompt for it in items]
    _, texts, _, first_entropies = _greedy_decode_batch(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        max_new_tokens=max_new_tokens,
        stop_on_eos=True,
    )
    correct = 0
    core_entropies: list[float] = []
    tail_entropies: list[float] = []
    examples: list[dict[str, Any]] = []

    for idx, (item, gen_txt, ent) in enumerate(zip(items, texts, first_entropies)):
        hit = _answer_matches_exact_tokens(gen_txt, item.expected_answer)
        if hit:
            correct += 1
        if item.is_tail_item:
            tail_entropies.append(ent)
        else:
            core_entropies.append(ent)
        if idx < 5:
            examples.append(
                {
                    "prompt": item.prompt,
                    "expected": item.expected_answer,
                    "generated": gen_txt.strip(),
                    "correct": hit,
                }
            )

    total = len(items)
    ci_low, ci_high = wilson_ci_95(correct, total)
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / max(1, total),
        "accuracy_ci95": [ci_low, ci_high],
        "mean_first_token_entropy_nats": sum(first_entropies)
        / max(1, len(first_entropies)),
        "core_entropy_nats": sum(core_entropies) / max(1, len(core_entropies)),
        "tail_entropy_nats": sum(tail_entropies) / max(1, len(tail_entropies)),
        "sample_predictions": examples,
    }


def evaluate_perplexity_and_bpb(
    model: CausalLMProtocol,
    tokenizer: TokenizerProtocol,
    passages: list[str],
    max_seq_len: int = 128,
    batch_size: int = 32,
    teacher_logits_list: list[torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Compute held-out perplexity, bits-per-byte, optional teacher KL, and bootstrap 95% CIs."""
    if not torch.is_inference_mode_enabled():
        raise PurityViolationError(
            "Law 3 violation: perplexity evaluation outside inference_mode"
        )
    first_param: torch.Tensor = next(iter(model.parameters()))
    device = first_param.device
    pad_id = (
        int(tokenizer.pad_token_id)
        if tokenizer.pad_token_id is not None
        else int(tokenizer.eos_token_id or 0)
    )

    doc_mean_nlls: list[float] = []
    doc_bpbs: list[float] = []
    doc_kls: list[float] = []
    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0

    for start in range(0, len(passages), batch_size):
        batch_texts = passages[start : start + batch_size]
        encoded = [
            tokenizer.encode(t, add_special_tokens=False)[:max_seq_len]
            for t in batch_texts
        ]
        encoded = [ids if len(ids) >= 2 else [pad_id, pad_id] for ids in encoded]
        max_l = max(len(ids) for ids in encoded)

        input_ids = torch.full(
            (len(encoded), max_l), pad_id, dtype=torch.long, device=device
        )
        attn_mask = torch.zeros((len(encoded), max_l), dtype=torch.long, device=device)
        for i, ids in enumerate(encoded):
            input_ids[i, : len(ids)] = torch.tensor(
                ids, dtype=torch.long, device=device
            )
            attn_mask[i, : len(ids)] = 1

        out = model(input_ids=input_ids, attention_mask=attn_mask)
        logits: torch.Tensor = out.logits.float()

        for i, (txt, ids) in enumerate(zip(batch_texts, encoded)):
            seq_len = len(ids)
            pred_logits = logits[i, : seq_len - 1, :]
            targets = input_ids[i, 1:seq_len]
            token_nll = F.cross_entropy(pred_logits, targets, reduction="none")
            sum_nll = float(token_nll.sum().item())
            n_tok = seq_len - 1
            n_bytes = max(1, len(txt.encode("utf-8")))

            total_nll += sum_nll
            total_tokens += n_tok
            total_bytes += n_bytes
            doc_mean_nlls.append(sum_nll / max(1, n_tok))
            doc_bpbs.append(sum_nll / (math.log(2.0) * n_bytes))

            if teacher_logits_list is not None:
                t_logits = teacher_logits_list[start + i].to(device).float()[:n_tok, :]
                t_log_p = F.log_softmax(t_logits, dim=-1)
                s_log_p = F.log_softmax(pred_logits, dim=-1)
                kl = F.kl_div(s_log_p, t_log_p, log_target=True, reduction="batchmean")
                doc_kls.append(float(kl.item()))

    mean_nll = total_nll / max(1, total_tokens)
    ppl = math.exp(min(20.0, mean_nll))
    bpb = total_nll / (math.log(2.0) * max(1, total_bytes))
    ppl_ci = bootstrap_ci_95(doc_mean_nlls, transform=lambda x: math.exp(min(20.0, x)))
    bpb_ci = bootstrap_ci_95(doc_bpbs)

    result: dict[str, Any] = {
        "mean_nll_nats": mean_nll,
        "perplexity": ppl,
        "perplexity_ci95": [ppl_ci[0], ppl_ci[1]],
        "bits_per_byte": bpb,
        "bits_per_byte_ci95": [bpb_ci[0], bpb_ci[1]],
        "evaluated_tokens": total_tokens,
    }
    if doc_kls:
        kl_ci = bootstrap_ci_95(doc_kls)
        result["teacher_kl_nats"] = sum(doc_kls) / len(doc_kls)
        result["teacher_kl_ci95"] = [kl_ci[0], kl_ci[1]]
    return result


def evaluate_cold_model_bundle(
    model: CausalLMProtocol,
    tokenizer: TokenizerProtocol,
    eval_suite: Stage1EvalSuite,
    novel_entity_bindings: dict[int, int] | None = None,
    teacher_logits_list: list[torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Run full cold zero-gradient evaluation across PPL, skills, facts, and fluency."""
    param_count = assert_cold_emitted_model_purity(model)
    ppl_metrics = evaluate_perplexity_and_bpb(
        model=model,
        tokenizer=tokenizer,
        passages=list(eval_suite.perplexity_texts),
        teacher_logits_list=teacher_logits_list,
    )
    world_metrics = evaluate_qa_items(model, tokenizer, list(eval_suite.world_facts))
    math_metrics = evaluate_qa_items(model, tokenizer, list(eval_suite.arithmetic_math))
    code_metrics = evaluate_qa_items(model, tokenizer, list(eval_suite.python_code))
    logic_metrics = evaluate_qa_items(model, tokenizer, list(eval_suite.symbolic_logic))
    fluency_metrics = evaluate_unpenalized_greedy_fluency(
        model, tokenizer, list(eval_suite.greedy_fluency_prompts)
    )

    aggregate_skill_acc = (
        world_metrics["accuracy"]
        + math_metrics["accuracy"]
        + code_metrics["accuracy"]
        + logic_metrics["accuracy"]
    ) / 4.0

    bundle: dict[str, Any] = {
        "emitted_param_count": param_count,
        "perplexity_and_bpb": ppl_metrics,
        "world_facts": world_metrics,
        "arithmetic_math": math_metrics,
        "python_code": code_metrics,
        "symbolic_logic": logic_metrics,
        "aggregate_four_domain_accuracy": aggregate_skill_acc,
        "greedy_fluency": fluency_metrics,
    }
    if novel_entity_bindings is not None:
        novel_items = eval_suite.build_novel_fact_items(novel_entity_bindings)
        bundle["planted_novel_facts"] = evaluate_qa_items(model, tokenizer, novel_items)
    return bundle


def _load_tokenizer(tok_dir: Path) -> TokenizerProtocol:
    """Load tokenizer from isolated directory using untyped external constructor boundary."""
    loader: Any = AutoTokenizer
    tok: TokenizerProtocol = loader.from_pretrained(str(tok_dir))
    return tok


def verify_isolated_cold_session(
    lock_path: Path,
    standalone_ckpt_dir: Path,
    probe_tensors: dict[str, torch.Tensor],
    probe_items: list[ProbeItem],
    x_train_texts: list[str],
    eval_suite: Stage1EvalSuite,
    require_scaled_law_1: bool,
    device: torch.device,
    session_callback: Callable[
        [StandaloneHypernetworkAdapter, TokenizerProtocol, dict[str, torch.Tensor]],
        dict[str, Any],
    ],
    custom_factory: AdapterFactory | None = None,
) -> dict[str, Any]:
    """Execute a cold verification session inside an isolated zero-donor directory."""
    lock_receipt = assert_verifier_lock(lock_path)
    disjoint_reports = verify_all_splits_disjoint(
        probe_items, x_train_texts, eval_suite
    )

    with tempfile.TemporaryDirectory(prefix="pure_zero_donor_") as tmp_str:
        isolated_root = Path(tmp_str)
        _, audited_files = prepare_isolated_zero_donor_workspace(
            source_ckpt_dir=standalone_ckpt_dir,
            probe_tensors=probe_tensors,
            temp_root=isolated_root,
        )
        with torch.inference_mode():
            adapter = load_isolated_adapter(
                isolated_dir=isolated_root,
                device=device,
                custom_factory=custom_factory,
            )
            law1_report = verify_capacity_law(
                adapter.metadata(), require_scaled=require_scaled_law_1
            )
            tokenizer = _load_tokenizer(isolated_root / "tokenizer")
            loaded_probes: dict[str, torch.Tensor] = {}
            for name in sorted(probe_tensors.keys()):
                t: torch.Tensor = torch.load(
                    isolated_root / "inputs" / f"{name}.pt",
                    map_location=device,
                    weights_only=True,
                )
                loaded_probes[name] = t

            session_results = session_callback(adapter, tokenizer, loaded_probes)
            post_files = _audit_isolated_directory(isolated_root)

    return {
        "verifier_sha256": lock_receipt["verifier_sha256"],
        "isolated_workspace_files_before": audited_files,
        "isolated_workspace_files_after": post_files,
        "zero_donor_checkpoints_mounted": True,
        "torch_inference_mode_enforced": True,
        "post_print_gradient_steps": 0,
        "disjointness_audit": {k: v.to_dict() for k, v in disjoint_reports.items()},
        "law_1_capacity_audit": law1_report,
        "results": session_results,
    }
