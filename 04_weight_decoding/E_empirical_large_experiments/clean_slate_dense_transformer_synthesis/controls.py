"""Zero-update behavioral controls and free-running diagnostics."""

import json
from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark import SPLITS, prose, tasks, tokens
from generator import compile_model, create, polish, trunk
from natural import FOREIGN, REVISION, hashes, panel, solved
from teachers import STATE, forward, make, observe, restore
from validation import losses, targets

PENALTY = 10000000.0
Record = dict[str, Any]


@torch.no_grad()
def prior(m: Any, g: Any) -> None:
    buf = g.prior.flatten()
    pos = 0
    for v in trunk(m).values():
        v.copy_(buf[pos : pos + v.numel()].view_as(v))
        pos += v.numel()


@torch.no_grad()
def rollout(m: Any, tk: Any, items: tuple[list[str], list[str], list[str]]) -> Record:
    prompts, answers, passages = items
    seq = tokens(tk, passages).cuda()
    valid = seq[:, :-1].ne(0)
    logits = forward(m, seq[:, :-1], 0)
    ce = F.cross_entropy(logits.transpose(1, 2), seq[:, 1:], reduction="none")
    nll = ((ce * valid).sum(1) / valid.sum(1)).tolist()
    del logits
    x = tokens(tk, prompts + [" ".join(p.split()[:16]) for p in passages]).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m.generate(
            x,
            attention_mask=x.ne(0).long(),
            do_sample=False,
            pad_token_id=0,
            min_new_tokens=24,
            max_new_tokens=24,
            use_cache=True,
        )
    continuation = out[:, x.size(1) :]
    if continuation.shape != (32, 24):
        raise ValueError("rollout length")
    decoded = tk.batch_decode(continuation, skip_special_tokens=True)
    exact = [solved(i // 8, decoded[i], a) for i, a in enumerate(answers)]
    unique = [
        len({tuple(t[i : i + 3]) for i in range(22)}) / 22
        for t in continuation[-8:].tolist()
    ]
    return {
        "exact": exact,
        "prose_nll": nll,
        "distinct_trigrams": unique,
        "generated_tokens": continuation.cpu().tolist(),
    }


@torch.no_grad()
def transfer(
    m: Any,
    g: Any,
    tk: Any,
    ids: Tensor,
    data: dict[str, Tensor],
    x: Tensor,
    questions: list[str],
) -> Record:
    tokenizer = AutoTokenizer.from_pretrained(
        FOREIGN, revision=REVISION, trust_remote_code=False
    )  # type: ignore[no-untyped-call]
    factory: Any = AutoModelForCausalLM
    teacher = (
        factory.from_pretrained(
            FOREIGN,
            revision=REVISION,
            trust_remote_code=False,
            use_safetensors=True,
            weights_only=True,
        )
        .cuda()
        .eval()
    )
    if teacher.config.model_type != "gpt_neox":
        raise ValueError("architecture")

    def query(lines: list[str]) -> Tensor:
        for t, choices in ((tokenizer, [17, 18]), (tk, [32, 33])):
            prefix = t(lines, add_special_tokens=False)["input_ids"]
            for c, idx in zip("01", choices, strict=True):
                if t([s + c for s in lines], add_special_tokens=False)["input_ids"] != [
                    p + [idx] for p in prefix
                ]:
                    raise ValueError("continuation alignment")
        inputs = tokens(tokenizer, lines)
        return torch.cat(
            [
                forward(teacher, inputs[i : i + 32].cuda())[:, 0, [17, 18]].cpu()
                for i in range(0, len(inputs), 32)
            ]
        )

    z = query([q.prompt for q in tasks("probe")])[ids]
    q = query([r.prompt for r in tasks("polish_fit")])
    reference = query(questions)
    out = {}
    for name, features, target in (
        ("foreign", z, q),
        ("mean", data["probe_raw"].mean(1)[ids], data["polish_fit_raw"].mean(1)),
    ):
        compile_model(m, g, features)
        out[name + "_pure"] = losses(reference, observe(m, x)).tolist()
        polish(m, tk, target, penalty=PENALTY)
        out[name + "_polished"] = losses(reference, observe(m, x)).tolist()
        if name == "mean":
            compile_model(m, g, features)
            polish(m, tk, q, penalty=PENALTY)
            out["mean_true_polish"] = losses(reference, observe(m, x)).tolist()
    return out


def check_inputs(
    tk: Any, items: tuple[list[str], list[str], list[str]], confirmed: bool
) -> list[str]:
    from pathlib import Path

    lines = items[0] + items[2] + [" ".join(p.split()[:16]) for p in items[2]]
    result = hashes(tk, lines)
    known: set[str] = set()
    if confirmed:
        known.update(json.loads(Path("results/controls.json").read_text())["hashes"])
    for split in SPLITS[: 8 if confirmed else 7]:
        if split != "general_fluency":
            rows = tasks(split, confirmed)
            known.update(
                hashes(
                    tk,
                    [
                        s
                        for r in rows
                        for s in (r.prompt, r.first, *r.follows, " " + r.prompt)
                        if s
                    ],
                )
            )
        if split in ("validation", "general_fluency", "heldout"):
            known.update(hashes(tk, prose(split)))
    if len(set(result)) != len(lines) or known.intersection(result):
        raise ValueError("natural prompt overlap")
    return result


@torch.no_grad()
def controls(
    tk: Any, cfg: Any, we: Tensor, key: str, confirmed: bool = False
) -> Record:
    items = panel(confirmed)
    m = make(cfg, we, 555).eval()
    out: Record = {"hashes": check_inputs(tk, items, confirmed), "rollouts": {}}
    if key in ("A", "B", "C", "D"):
        if key == "D" and not confirmed:
            raise PermissionError
        for d in range(5):
            restore(m, 135, key, d)
            out["rollouts"][key + str(d)] = rollout(m, tk, items)
            print(key, d, flush=True)
    elif key == "graph":
        rows = tasks("heldout" if confirmed else "validation", confirmed)
        questions = [q.prompt for q in rows]
        x = tokens(tk, questions)
        data = load_file(str(STATE / "cache_135.safetensors"))
        ids = data["active"]
        g = create(m, 2, False)
        g.load_state_dict(load_file(str(STATE / "graph_135_2_48_active.safetensors")))
        z, q, y = targets(m, 135, tk, x, "D" if confirmed else "C")
        raw = []
        shared = []
        shuffled = []
        full = []
        for i in range(5):
            compile_model(m, g, z[i, ids])
            raw.append(observe(m, x))
            polish(m, tk, q[i], penalty=PENALTY)
            full.append(observe(m, x))
            prior(m, g)
            polish(m, tk, q[i], penalty=PENALTY)
            shared.append(observe(m, x))
            compile_model(m, g, z[i - 1, ids])
            polish(m, tk, q[i], penalty=PENALTY)
            shuffled.append(observe(m, x))
        compile_model(m, g, z.mean(0)[ids])
        pure = torch.stack(raw)
        out["ladder"] = {
            name: losses(y, value).mean(0).tolist()
            for name, value in {
                "pure": pure,
                "pure_mean": observe(m, x),
                "pure_shuffle": pure.roll(1, 0),
                "full": torch.stack(full),
                "prior_true": torch.stack(shared),
                "shuffled_true": torch.stack(shuffled),
            }.items()
        }
        compile_model(m, g, data["probe_star"][ids])
        out["rollouts"]["pure"] = rollout(m, tk, items)
        polish(m, tk, data["polish_fit_star"], penalty=PENALTY)
        out["rollouts"]["full"] = rollout(m, tk, items)
        prior(m, g)
        polish(m, tk, data["polish_fit_star"], penalty=PENALTY)
        out["rollouts"]["prior"] = rollout(m, tk, items)
        print("compiled arms complete", flush=True)
        out["foreign"] = transfer(m, g, tk, ids, data, x, questions)
    else:
        raise ValueError(key)
    if not confirmed:
        (STATE / f"control_{key}.json").write_text(
            json.dumps(out, sort_keys=True, allow_nan=False)
        )
    return out


def combine(parts: list[Record]) -> Record:
    out = parts[0]
    for part in parts[1:]:
        if part["hashes"] != out["hashes"]:
            raise ValueError("natural panel mismatch")
        out["rollouts"].update(part["rollouts"])
    return out
