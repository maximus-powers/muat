"""Compile dense donor responses into native receiver parameters before evaluation."""

from typing import TYPE_CHECKING, Any

import torch
from behavioral_fingerprinting.tikhonov_rosetta import (
    LowRankTikhonovRosettaChart,
    format_probe_for_tokenizer,
)
from torch import Tensor

if TYPE_CHECKING:
    from cross_family_llm_synthesis.upstream import load
else:
    from upstream import load

PINS = {
    "large": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "small": (
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        "a10cc1512eabd3dde888204e902eca88bddb4951",
    ),
    "compact": (
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    ),
    "ssm": ("state-spaces/mamba-370m-hf", "b519127f5bfaaa1c27dd938dad051ec360972b23"),
}


def capture(
    model: Any, tok: Any, texts: list[str], ids: list[int], chat: bool
) -> tuple[Tensor, Tensor]:
    features = []
    scores = []
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if chat and not tok.chat_template:
        raise RuntimeError("Missing native template")
    for i in range(0, len(texts), 8):
        batch = texts[i : i + 8]
        if chat:
            batch = [format_probe_for_tokenizer(tok, s) for s in batch]
        enc = tok(batch, add_special_tokens=False, padding=True, return_tensors="pt")
        out = model(
            input_ids=enc.input_ids.cuda(),
            attention_mask=enc.attention_mask.cuda(),
            use_cache=False,
            output_hidden_states=True,
        )
        features.append(out.hidden_states[-1][:, -1].cpu().double())
        scores.append(out.logits[:, -1, ids].cpu().double())
    z = torch.cat(scores)
    return torch.cat(features), z - z.mean(1, keepdim=True)


def ridge(x: Tensor, y: Tensor) -> Tensor:
    gram = x @ x.T
    gram.diagonal().add_(0.02 * gram.diagonal().mean() + 1e-8)
    solution: Tensor = x.T @ torch.linalg.solve(gram, y)
    return solution


def alphabet(tokenizers: list[Any]) -> list[list[int]]:
    maps = []
    for tok in tokenizers:
        strings = tok.batch_decode([[i] for i in range(24000)])
        maps.append(
            {
                s: i
                for i, s in enumerate(strings)
                if s.isascii() and s.strip() and s.isprintable()
            }
        )
    shared = sorted(
        set.intersection(*(set(m) for m in maps)),
        key=lambda s: (max(m[s] for m in maps), s),
    )[:2048]
    if len(shared) < 512:
        raise ValueError("Too few shared strings")
    return [[m[s] for s in shared] for m in maps]


@torch.no_grad()
def compile_transfer(
    arm: str, model: Any, tok: Any, banks: dict[str, list[str]]
) -> dict[str, Any]:
    if TYPE_CHECKING:
        from cross_family_llm_synthesis.intervention import DONORS, target
    else:
        from intervention import DONORS, target

    fit = banks["P_fit"]
    n = len(fit)
    end = n + len(banks["P_select"])
    texts = fit + banks["P_select"] + banks["G_cov"]
    donors = [load(*PINS[key]) for key in DONORS]
    indices = alphabet([tok] + [t for _, t in donors])
    if TYPE_CHECKING:
        from cross_family_llm_synthesis.intervention import MULTILAYER
    else:
        from intervention import MULTILAYER

    sites = (
        [layer.mlp.down_proj for layer in model.model.layers[-2:]] if MULTILAYER else []
    )
    inputs: list[list[Tensor]] = [[] for _ in sites]

    def tap(rows: list[Tensor]) -> Any:
        def observe(module: Any, args: tuple[Tensor, ...]) -> None:
            rows.append(args[0][:, -1].cpu().double())

        return observe

    hooks = [
        site.register_forward_pre_hook(tap(rows))
        for site, rows in zip(sites, inputs, strict=True)
    ]
    try:
        x, z = capture(model, tok, texts, indices[0], True)
    finally:
        for hook in hooks:
            hook.remove()
    donor_scores = []
    for key, (net, tokenizer), ids in zip(DONORS, donors, indices[1:], strict=True):
        _, logits = capture(net, tokenizer, texts[:end], ids, key != "ssm")
        donor_scores.append(logits)
    y = donor_scores[0]
    chart = LowRankTikhonovRosettaChart.fit(
        z[:n].numpy(), y[:n].numpy(), rank=8, tau=0.1
    )
    alignment = chart.similarity(z[n:end].numpy(), y[n:end].numpy())
    report: dict[str, Any] = {
        "donors": {key: PINS[key] for key in DONORS},
        "shared_strings": len(indices[0]),
        "select_cosine": float(alignment.diagonal().mean()),
    }
    if MULTILAYER:
        if TYPE_CHECKING:
            from coupled_multilayer_gsvd_decoding import intervention
        else:
            import intervention

        delta = intervention.couple(
            sites, [torch.cat(rows) for rows in inputs], x, z, y, indices[0], model, n
        )
        report["sites"] = len(sites) + 1
    else:
        delta = target(x, z, donor_scores, fit, report)
    if not torch.isfinite(delta).all() or delta.shape != (x.shape[1], z.shape[1]):
        raise RuntimeError("Invalid readout")
    # Untie the output so the compiled edit cannot change the input embedding.
    model.config.tie_word_embeddings = False
    head = model.get_output_embeddings()
    head.weight = torch.nn.Parameter(head.weight.detach().clone(), requires_grad=False)
    ids = indices[0]
    before = head.weight[ids].clone()
    head.weight[ids] = (before.float() + delta.T.cuda().float()).to(before.dtype)
    changed = int((before != head.weight[ids]).sum())
    if not changed:
        raise RuntimeError("Update vanished in BF16")
    return dict(report, changed=changed, arm=arm)
