"""Pre-benchmark dev gate for reconstruction-trained hypernetworks.

For every trained medium and every held-out dev task this computes:
- the cross-cosine matrix `M_ij = cos(dW_hat(c_i), dW_j)`, the
  output-output matrix `cos(dW_hat_i, dW_hat_j)`, and the gate that needs a
  significant full-bijection group permutation test, a matched effect of at
  least 0.02, non-collapsed outputs, and action errors below both references,
- the normalized action error `||dW_hat - dW||^2 / ||dW||^2` next to the
  `origin` (zero update, error 1) and `train_mean` (mean training update)
  references,
- the answer-only teacher KL: student `base + dW_hat`, teacher `base + dW`, on
  held-out SNI rows, with the adapter-disabled base as a reference row.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .eval import (
    compute_answer_only_kl_and_nll,
    compute_cross_cosine_matrix,
    encode_pair_preserving_response,
    evaluate_anti_collapse_gate,
)

FactorMap = dict[str, tuple[Any, Any, float]]


def lora_factors(
    lora_sd: Mapping[str, Any],
    target_modules: Sequence[str],
    n_layers: int,
    *,
    scale: float,
    device: Any,
) -> FactorMap:
    """Convert a LoRA state dict to `{f"{layer}.{module}": (A, B, scale)}`."""
    from hyper_llm_modulator.utils import lora_state_dict_to_tensor_dict

    tensors = lora_state_dict_to_tensor_dict(
        dict(lora_sd), list(target_modules), list(range(n_layers)), device
    )
    out: FactorMap = {}
    for module in target_modules:
        a_all = tensors["A"][module].float()
        b_all = tensors["B"][module].float()
        for layer in range(n_layers):
            out[f"{layer}.{module}"] = (a_all[layer], b_all[layer], float(scale))
    return out


def train_mean_updates(
    train_data: Mapping[str, Mapping[str, Any]],
    target_modules: Sequence[str],
    *,
    scale: float,
) -> dict[str, Any]:
    """Dense mean training update per module: `[n_layers, out, in]`."""
    import torch

    tasks = sorted(train_data)
    if not tasks:
        raise ValueError("train_data must be non-empty.")
    out: dict[str, Any] = {}
    for module in target_modules:
        first = train_data[tasks[0]]
        a0 = first["lora_A"][module]
        b0 = first["lora_B"][module]
        acc = torch.zeros(
            (a0.shape[0], b0.shape[1], a0.shape[2]),
            dtype=torch.float32,
            device=a0.device,
        )
        for task in tasks:
            b = train_data[task]["lora_B"][module].float()
            a = train_data[task]["lora_A"][module].float()
            acc.baddbmm_(b, a)
        out[module] = acc * (float(scale) / len(tasks))
    return out


def normalized_action_errors(
    pred: FactorMap,
    target: FactorMap,
    train_mean: Mapping[str, Any],
) -> dict[str, float]:
    """Frobenius action error of prediction and of the two reference updates."""
    num_pred = 0.0
    num_mean = 0.0
    den = 0.0
    for key, (ta, tb, tscale) in target.items():
        layer_s, module = key.split(".", 1)
        pa, pb, pscale = pred[key]
        dw = tscale * (tb @ ta)
        dw_hat = pscale * (pb @ pa)
        mean_dw = train_mean[module][int(layer_s)]
        den += float(dw.pow(2).sum().item())
        num_pred += float((dw_hat - dw).pow(2).sum().item())
        num_mean += float((mean_dw - dw).pow(2).sum().item())
    if den <= 0.0:
        raise ValueError("Target adapter has zero norm.")
    return {
        "pred": num_pred / den,
        "origin": 1.0,
        "train_mean": num_mean / den,
    }


def _sequence_logits(model: Any, ids: Any) -> Any:
    import torch

    with torch.no_grad():
        return model(input_ids=ids, use_cache=False).logits.float()


def answer_only_dev_kl(
    peft_model: Any,
    tokenizer: Any,
    examples: Sequence[Mapping[str, str]],
    *,
    teacher_sd: Mapping[str, Any],
    student_sds: Mapping[str, Mapping[str, Any]],
    max_seq_len: int = 1024,
) -> dict[str, dict[str, float]]:
    """Answer-only KL/NLL of each student adapter (and `origin`) to the teacher."""
    import torch
    from peft import set_peft_model_state_dict

    from .lol_cache import render_user_prompt

    device = next(peft_model.parameters()).device
    encoded = []
    for ex in examples:
        pair = encode_pair_preserving_response(
            render_user_prompt(tokenizer, ex["prompt"]),
            " " + ex["answer"],
            tokenizer,
            max_seq_len=max_seq_len,
        )
        ids = torch.tensor([pair["input_ids"]], device=device)
        labels = torch.tensor([pair["labels"]], device=device)
        encoded.append((ids, labels))

    set_peft_model_state_dict(peft_model, dict(teacher_sd))
    teacher = [_sequence_logits(peft_model, ids) for ids, _ in encoded]

    def _score(logits_list: Sequence[Any]) -> dict[str, float]:
        kls, nlls, n_tok = [], [], 0
        triples = zip(encoded, logits_list, teacher, strict=True)
        for (_, labels), s_log, t_log in triples:
            res = compute_answer_only_kl_and_nll(s_log, t_log, labels)
            kls.append(res["kl"] * res["n_supervised_tokens"])
            nlls.append(res["nll"] * res["n_supervised_tokens"])
            n_tok += res["n_supervised_tokens"]
        return {
            "kl": math.fsum(kls) / n_tok,
            "nll": math.fsum(nlls) / n_tok,
            "n_tokens": float(n_tok),
        }

    out: dict[str, dict[str, float]] = {}
    with peft_model.disable_adapter():
        origin_logits = [_sequence_logits(peft_model, ids) for ids, _ in encoded]
        out["origin"] = _score(origin_logits)
    for name, sd in student_sds.items():
        set_peft_model_state_dict(peft_model, dict(sd))
        out[name] = _score([_sequence_logits(peft_model, ids) for ids, _ in encoded])
    return out


def run_dev_gate(
    *,
    dev_ids: Sequence[str],
    source_groups: Mapping[str, str],
    pred_factors: Mapping[str, Mapping[str, FactorMap]],
    target_factors: Mapping[str, FactorMap],
    train_mean: Mapping[str, Any],
    dev_kl: Mapping[str, Mapping[str, Mapping[str, float]]] | None,
    alpha: float = 0.01,
    seed: int = 0,
) -> dict[str, Any]:
    """Assemble per-medium gate receipts (M_ij gate, action errors, dev KL)."""
    groups = [source_groups[t] for t in dev_ids]
    targets = [target_factors[t] for t in dev_ids]
    receipts: dict[str, Any] = {}
    for medium, by_task in pred_factors.items():
        preds = [by_task[t] for t in dev_ids]
        matrix = compute_cross_cosine_matrix(preds, targets)
        output_matrix = compute_cross_cosine_matrix(preds, preds)
        errors = {
            t: normalized_action_errors(by_task[t], target_factors[t], train_mean)
            for t in dev_ids
        }
        mean_err = {
            k: math.fsum(e[k] for e in errors.values()) / len(errors)
            for k in ("pred", "origin", "train_mean")
        }
        gate = evaluate_anti_collapse_gate(
            matrix,
            output_cosine_matrix=output_matrix,
            action_error_mean=mean_err,
            source_groups=groups,
            alpha=alpha,
            seed=seed,
        )
        entry: dict[str, Any] = {
            "gate": gate,
            "gate_passed": gate["passed"],
            "cross_cosine_matrix": matrix,
            "output_cosine_matrix": output_matrix,
            "action_error_per_task": errors,
            "action_error_mean": mean_err,
            "beats_train_mean": mean_err["pred"] < mean_err["train_mean"],
            "beats_origin": mean_err["pred"] < mean_err["origin"],
        }
        if dev_kl is not None:
            per_task = {t: dict(dev_kl[t][medium]) for t in dev_ids}
            origin = {t: dict(dev_kl[t]["origin"]) for t in dev_ids}
            entry["dev_kl_per_task"] = per_task
            entry["dev_kl_mean"] = math.fsum(v["kl"] for v in per_task.values()) / len(
                per_task
            )
            entry["origin_kl_mean"] = math.fsum(
                v["kl"] for v in origin.values()
            ) / len(origin)
        receipts[medium] = entry
    return {
        "dev_task_ids": list(dev_ids),
        "source_groups": groups,
        "alpha": alpha,
        "media": receipts,
    }
