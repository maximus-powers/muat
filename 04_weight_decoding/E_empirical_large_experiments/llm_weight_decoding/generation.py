"""Model I/O for the experiment container: encoding, generation, scoring.

Generated code is never executed here; it is handed to an injected `judge`
callable that runs in an isolated sandbox.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from .eval_benchmarks import PANEL_BY_NAME, extract_code, score_completion
from .operators import INPUT_GROUP, CovarianceAccumulator
from .panel_data import chat_messages
from .probes import IGNORE, Example, build_example, collate
from .tokens import chat_token_ids, text_token_ids

Judge = Callable[[list[dict[str, Any]]], dict[str, bool]]


def load_model(path: str | Path, device: str = "cuda"):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(str(path), torch_dtype=torch.bfloat16)
    return model.to(device).eval()


def load_tokenizer(path: str | Path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(path))
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def _template(tok, messages: list[dict[str, str]]) -> list[int]:
    return chat_token_ids(tok, messages)


def encode_pair(tok, prompt: str, response: str, max_len: int) -> Example:
    """Chat-format a `(prompt, response)` pair; labels cover the response."""
    prompt_ids = _template(tok, [{"role": "user", "content": prompt}])
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    response_ids = text_token_ids(tok, response) + [end_id]
    return build_example(prompt_ids, response_ids[: max_len // 2], max_len)


def make_batches(
    tok, pairs: Sequence[Mapping[str, str]], *, max_len: int = 1024, batch_size: int = 8
) -> list[dict[str, torch.Tensor]]:
    """Collated prompt-answer batches; every batch must supervise tokens."""
    examples = [encode_pair(tok, p["prompt"], p["response"], max_len) for p in pairs]
    pad = tok.pad_token_id
    out = [
        collate(examples[i : i + batch_size], pad)
        for i in range(0, len(examples), batch_size)
    ]
    for b in out:
        if int((b["labels"] != IGNORE).sum()) <= 0:
            raise ValueError("a prompt-answer batch has no supervised tokens")
    return out


@torch.no_grad()
def generate(
    model, tok, messages: Sequence[list[dict[str, str]]], *, max_new_tokens: int,
    batch_size: int = 16,
) -> list[tuple[str, bool]]:
    """Greedy completions and whether each hit the token cap without EOS."""
    device = next(model.parameters()).device
    stop_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    out: list[tuple[str, bool]] = []
    for i in range(0, len(messages), batch_size):
        ids = [_template(tok, m) for m in messages[i : i + batch_size]]
        width = max(len(x) for x in ids)
        inp = torch.full((len(ids), width), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros_like(inp)
        for r, x in enumerate(ids):
            inp[r, width - len(x) :] = torch.tensor(x)
            attn[r, width - len(x) :] = 1
        gen = model.generate(
            input_ids=inp.to(device), attention_mask=attn.to(device), do_sample=False,
            max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
            eos_token_id=sorted(i for i in stop_ids if i is not None),
        )[:, width:]
        for row in gen.tolist():
            stopped = [k for k, t in enumerate(row) if t in stop_ids]
            body = row[: stopped[0]] if stopped else row
            hit_cap = not stopped and len(row) >= max_new_tokens
            out.append((tok.decode(body, skip_special_tokens=True), hit_cap))
    return out


def score_panel(
    model_dir: str | Path,
    items: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    judge: Judge,
    ifeval_check: Callable[[Mapping[str, Any], str], bool],
    tokenizer_dir: str | Path | None = None,
    batch_size: int = 48,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Per-item scores (keyed by `item_id`) and per-item report rows."""
    model = load_model(model_dir)
    tok = load_tokenizer(tokenizer_dir or model_dir)
    rows: list[dict[str, Any]] = []
    jobs: list[dict[str, Any]] = []
    for name in sorted(items):
        spec = PANEL_BY_NAME[name]
        msgs = [chat_messages(spec, it) for it in items[name]]
        outs = generate(model, tok, msgs, max_new_tokens=spec.max_new_tokens,
                        batch_size=batch_size)
        for it, (text, hit) in zip(items[name], outs, strict=True):
            row = {"benchmark": name, "item_id": it["item_id"], "cap_hit": hit}
            if spec.kind in ("code_lcb", "code_assert"):
                code = extract_code(text)
                row.update(extracted=code is not None, score=0.0)
                if code is not None:
                    jobs.append({"id": it["item_id"], "kind": spec.kind, "code": code,
                                 "item": dict(it)})
            else:
                row.update(score_completion(spec, it, text, hit_cap=hit,
                                            ifeval_checker=ifeval_check))
            rows.append(row)
    del model
    torch.cuda.empty_cache()
    verdicts = judge(jobs) if jobs else {}
    for row in rows:
        if row["item_id"] in verdicts:
            row["score"] = float(verdicts[row["item_id"]])
    return {r["item_id"]: float(r["score"]) for r in rows}, rows


def accumulate_covariances(
    model, batches: Sequence[dict[str, torch.Tensor]], layers: Sequence[int]
) -> dict[tuple[int, str], CovarianceAccumulator]:
    """Input second moments of every linear role group in `layers`."""
    device = next(model.parameters()).device
    blocks = model.model.layers
    accs: dict[tuple[int, str], CovarianceAccumulator] = {}
    hooks = []
    state: dict[str, torch.Tensor] = {}
    for layer in layers:
        mods = {
            "q": blocks[layer].self_attn.q_proj,
            "o": blocks[layer].self_attn.o_proj,
            "gate": blocks[layer].mlp.gate_proj,
            "down": blocks[layer].mlp.down_proj,
        }
        for role, mod in mods.items():
            group = INPUT_GROUP[role]
            accs[(layer, group)] = CovarianceAccumulator(mod.in_features, device)

            def hook(_m, args, key=(layer, group)):
                accs[key].update(args[0], state["mask"])

            hooks.append(mod.register_forward_pre_hook(hook))
    try:
        with torch.no_grad():
            for batch in batches:
                state["mask"] = batch["attention_mask"].to(device)
                model(input_ids=batch["input_ids"].to(device),
                      attention_mask=state["mask"])
    finally:
        for h in hooks:
            h.remove()
    return accs
