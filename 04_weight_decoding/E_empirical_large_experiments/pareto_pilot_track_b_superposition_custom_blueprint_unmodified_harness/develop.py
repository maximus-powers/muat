"""Compile local, native Qwen checkpoints. No benchmark data enters fitting."""

from __future__ import annotations

import gc
import hashlib
import itertools
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import torch
from behavioral_algebra.vertex_champion_and_mink_gate import (
    ClusterVertexChampionField,
    mink_canary_quarantine_gate,
)
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer
from weight_decoding.gauss_seidel_multisweep_contract import (
    run_gauss_seidel_s1_sweeps,
    select_best_of_k_on_disjoint_p_select,
)
from weight_decoding.superposition_custom_blueprint_compiler import (
    blueprint,
    correction,
    load,
    merge,
)


def forward(m: Any, tokenizer: Any, texts: list[str]) -> Tensor:
    batch = tokenizer(texts, padding=True, return_tensors="pt").to("cuda")
    return cast(
        Tensor, m(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    )


def readings(m: Any, tok: Any, probes: list[str]) -> list[float]:
    batch = tok(probes, padding=True, return_tensors="pt").to("cuda")
    states = m.model(**batch, output_hidden_states=True, use_cache=False).hidden_states
    return [load((b - a)[:, -1]) for a, b in itertools.pairwise(states)]


def screen(m: Any, tok: Any) -> dict[str, Any]:
    def trace(text: str) -> list[float]:
        ids = tok(text, return_tensors="pt").input_ids.cuda()
        logits = m(ids, use_cache=False).logits[0, :-1].float().log_softmax(-1)
        return cast(list[float], logits.gather(1, ids[0, 1:, None]).flatten().tolist())

    verdict = mink_canary_quarantine_gate(
        trace("def span(a, b):\n    return a + b"),
        trace("def span(x, y):\n    return x + y"),
    )
    return {"gap": verdict.gap, "quarantine": verdict.quarantine}


def expected(text: str) -> str:
    if text.startswith(">>>"):
        return "'"
    return str(int(text.split()[1]) * int(text.split()[3]))[0]


def completion_scores(model: Any, tok: Any, fit: list[str]) -> Tensor:
    scores = []
    for text in fit:
        answer = (
            repr(hex(int(text.split("(")[1].split(")")[0])))
            if text.startswith(">>>")
            else str(int(text.split()[1]) * int(text.split()[3]))
        )
        prefix = tok.encode(text, add_special_tokens=False)
        suffix = tok.encode(answer, add_special_tokens=False)
        ids = torch.tensor([prefix + suffix], device="cuda")
        logits = (
            model(ids, use_cache=False, logits_to_keep=len(suffix) + 1)
            .logits[0, :-1]
            .float()
        )
        scores.append(
            logits.log_softmax(-1).gather(1, ids[0, -len(suffix) :, None]).mean()
        )
    return torch.stack(scores)


def optimize(
    m: Any,
    tok: Any,
    panels: dict[str, list[str]],
    donors: list[Any],
    rates: list[float],
    receipt: dict[str, Any],
    sequence: bool,
) -> Any:
    fit, select = panels["P_fit"], panels["P_select"]
    labels = torch.tensor(
        [tok.encode(expected(p), add_special_tokens=False)[0] for p in fit],
        device="cuda",
    )
    outputs = torch.stack([forward(d, tok, fit) for d in donors], dim=1)
    scores = (
        outputs.log_softmax(-1)
        .gather(2, labels[:, None, None].expand(-1, len(donors), 1))
        .squeeze(-1)
    )
    if sequence:
        scores = torch.stack([completion_scores(d, tok, fit) for d in donors], 1)
    field = ClusterVertexChampionField.fit(fit, scores, list(range(len(fit))), k=2)
    receipt["bounds"] = field.lower_bounds.tolist()
    receipt["champions"] = field.champions.tolist()
    target = field.target(fit, outputs)
    anchor = forward(m, tok, fit)
    ids = torch.unique(
        torch.cat(
            [
                target.topk(5).indices.flatten(),
                anchor.topk(5).indices.flatten(),
                labels,
                labels.new_tensor([tok.eos_token_id]),
            ]
        )
    )
    delta = (target - anchor)[:, ids]
    head = m.lm_head.weight[ids].float()
    inverse = torch.linalg.pinv(head.T)
    eos = m.lm_head.weight[tok.eos_token_id].float()
    validation = torch.stack([forward(d, tok, select) for d in donors], 1)
    wanted = field.target(select, validation).softmax(-1)
    for donor in donors:
        donor.cpu()
    stats: list[float] = []
    peaks: list[int] = []

    def rollout(rate: float) -> Any:
        candidate = deepcopy(m)
        cache: dict[int, Tensor] = {}
        handles = []

        def hook(index: int) -> Any:
            def collect(module: Any, args: tuple[Tensor, ...]) -> None:
                cache[index] = args[0][:, -1].float().clone()

            return collect

        for i, layer in enumerate(candidate.model.layers):
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(hook(i)))
        batch = tok(fit + panels["G_cov"], padding=True, return_tensors="pt").to("cuda")

        def predict(model: Any) -> Tensor:
            return cast(
                Tensor,
                model(**batch, use_cache=False, logits_to_keep=1)
                .logits[: len(fit), -1]
                .float()[:, ids],
            )

        def update(model: Any, index: int, residual: Tensor) -> Any:
            x = cache[index]
            cols = x[: len(fit)].square().sum(0).topk(384).indices
            design = x[:, cols]
            response = residual @ inverse
            step = correction(design[: len(fit)], design[len(fit) :], response, eos)
            w = model.model.layers[index].mlp.down_proj.weight
            w[:, cols] = (w[:, cols].float() + rate * step).to(w)
            return model

        started_step = False
        baseline = torch.cuda.memory_allocated()

        def estimate(model: Any, index: int) -> int:
            nonlocal baseline, started_step
            if started_step:
                peaks.append(max(0, torch.cuda.max_memory_allocated() - baseline))
            started_step = True
            baseline = torch.cuda.memory_allocated()
            return 1_900_000_000

        torch.cuda.reset_peak_memory_stats()
        try:
            result = run_gauss_seidel_s1_sweeps(
                candidate,
                delta,
                num_blocks=len(handles),
                predict=predict,
                update_block=update,
                active_block_bytes=estimate,
            )
            peaks.append(torch.cuda.max_memory_allocated() - baseline)
            return result
        finally:
            for handle in handles:
                handle.remove()

    def quality(model: Any, prompts: tuple[str, ...]) -> float:
        value = float(
            (wanted * forward(model, tok, list(prompts)).log_softmax(-1)).sum(-1).mean()
        )
        stats.append(value)
        model.cpu()
        return value

    def factory(rate: float) -> Any:
        return lambda: rollout(rate)

    best = select_best_of_k_on_disjoint_p_select(
        fit, select, m, delta, [factory(r) for r in rates], quality
    )
    receipt.update(
        selection=stats,
        rate=rates[stats.index(max(stats))],
        active_peak_bytes=max(peaks),
    )
    return best.cuda()


def checksums(root: Path) -> dict[str, str]:
    result = {}
    for file in root.iterdir():
        if file.is_file() and file.name != "checksums.json":
            with file.open("rb") as stream:
                result[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


@torch.inference_mode()
def compile_arm(
    arm: str, cfg: dict[str, Any], panels: dict[str, list[str]]
) -> dict[str, Any]:
    root = Path("/cache/sources")
    torch.manual_seed(cfg["seed"])

    def model(key: str) -> Any:
        return AutoModelForCausalLM.from_pretrained(
            str(root / key),
            trust_remote_code=False,
            dtype=torch.bfloat16,
            device_map="cuda",
        ).eval()

    def tokenizer(key: str) -> Any:
        return AutoTokenizer.from_pretrained(
            str(root / key), trust_remote_code=False, padding_side="left"
        )

    tok = tokenizer("1.5B")
    m = model("1.5B")
    loads = readings(m, tok, panels["P_fit"])
    receipt: dict[str, Any] = {"loads": loads}
    if arm == "measure":
        receipt["larger_loads"] = readings(
            model("3B"), tokenizer("3B"), panels["P_fit"]
        )
        return receipt
    if arm in {"convex", "stock", "ties", "dare", "compiled", "sequence"}:
        keys = ["Coder-1.5B", "Math-1.5B"]
        donor_models = [model(key) for key in keys]
        verdicts = [screen(d, tok) for d in donor_models]
        receipt["canaries"] = verdicts
        if any(v["quarantine"] for v in verdicts):
            raise ValueError(("Donor quarantine", verdicts))
    if arm in {"convex", "stock", "ties", "dare"}:
        left, right = [dict(d.named_parameters()) for d in donor_models]
        for name, w in m.named_parameters():
            w.copy_(merge(w, left[name], right[name], arm))
    else:
        m = blueprint(m, loads, cfg["extra_channels"], cfg["extra_layers"], arm)
        if arm in {"compiled", "sequence"}:
            m = optimize(
                m, tok, panels, donor_models, cfg["rates"], receipt, arm == "sequence"
            )
    dst = Path("/cache/candidates") / arm
    m.save_pretrained(dst, safe_serialization=True)
    tok.save_pretrained(dst)
    receipt["files"] = checksums(dst)
    del m
    gc.collect()
    return receipt
