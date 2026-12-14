"""Conditional label likelihoods, protected LoRA composition and label-space distillation."""

import copy
import json
import time

import torch
from peft import PeftModel
from safetensors.torch import save_file
from torch.nn import functional as F

from fingerprints import OUT
from stage import ROOT

TASKS = {
    "lol_379": ["World", "Sports", "Business", "Sci/Tech"],
    "lol_400": ["Paraphrase", "Not paraphrase"],
}


def task_rows():
    return json.loads((ROOT / "tasks.json").read_text())


def candidates(model, tok, rows, adapter_names=None):
    seq = []
    lens = []
    owners = []
    for idx, row in enumerate(rows):
        prompt = tok.encode(row["prompt"], add_special_tokens=True)[-320:]
        for label in TASKS[row["task"]]:
            ans = tok.encode(" " + label, add_special_tokens=False)
            seq.append(prompt + ans)
            lens.append(len(ans))
            owners.append(idx)
    scores = []
    features = []
    for start in range(0, len(seq), 16):
        end = start + 16
        batch = seq[start:end]
        width = max(map(len, batch))
        ids = torch.tensor(
            [[tok.pad_token_id] * (width - len(s)) + s for s in batch],
            device=model.device,
        )
        mask = (
            torch.arange(width, device=model.device)[None, :]
            >= width - torch.tensor(list(map(len, batch)), device=model.device)[:, None]
        )
        extra = (
            {"adapter_names": [adapter_names[k] for k in owners[start:end]]}
            if adapter_names
            else {}
        )
        hidden = []
        hook = (
            model.get_base_model().model.norm
            if isinstance(model, PeftModel)
            else model.model.norm
        )
        handle = hook.register_forward_hook(
            lambda m, a, y, captured=hidden: captured.append(y.detach())
        )
        try:
            count = max(lens[start:end]) + 1
            result = model(
                input_ids=ids,
                attention_mask=mask.long(),
                use_cache=False,
                logits_to_keep=count,
                **extra,
            )
        finally:
            handle.remove()
        logits = result.logits[:, -count:-1].float()
        vals = logits.log_softmax(-1).gather(2, ids[:, 1 - count :, None]).squeeze(-1)
        lengths = torch.tensor(lens[start:end], device=model.device)
        scores.append(
            (
                vals
                * (
                    torch.arange(count - 1, 0, -1, device=model.device)[None, :]
                    <= lengths[:, None]
                )
            ).sum(1)
        )
        features.append(hidden[0][torch.arange(len(batch)), -lengths - 1].float())
    flat = torch.cat(scores)
    h = torch.cat(features)
    result = []
    offset = 0
    for row in rows:
        n = len(TASKS[row["task"]])
        result.append((flat[offset : offset + n], h[offset]))
        offset += n
    return result


def score(model, tok, rows):
    result = candidates(model, tok, rows)
    return torch.stack([x[0] for x in result]), torch.stack([x[1] for x in result])


def hot_swap(model, tok, rows):
    names = ["__base__", "sourceA", "sourceB", "sourceA"]
    refs = []
    for name, row in zip(names, rows):
        if name == "__base__":
            with model.disable_adapter():
                ref = score(model, tok, [row])[0][0]
        else:
            model.set_adapter(name)
            ref = score(model, tok, [row])[0][0]
        refs.append(ref)
    mixed = candidates(model, tok, rows, names)
    discrepancy = 0.0
    for (scores, _), ref, row in zip(mixed, refs, rows):
        sizes = ref.new_tensor([len((" " + c).encode()) for c in TASKS[row["task"]]])
        discrepancy = max(discrepancy, float(((scores - ref).abs() / sizes).max()))
    timings = []
    trials = []
    for name in names[1:]:
        torch.cuda.synchronize()
        start = time.perf_counter()
        model.set_adapter(name)
        torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
        trials.append(score(model, tok, [rows[1]])[0])
    return {
        "mixed_nats_per_byte": discrepancy,
        "swap_seconds": timings,
        "carryover": float((trials[2] - trials[0]).abs().max()),
        "source_effect": float((trials[1] - trials[0]).abs().max()),
    }


def collect(model, tok, texts):
    data = {}
    handles = []
    for name, layer in model.named_modules():
        if hasattr(layer, "lora_A") and name.endswith("q_proj"):
            data[name] = []
            handles.append(
                layer.register_forward_pre_hook(
                    lambda mod, args, k=name: data[k].append(
                        args[0][:, -1].float().clone()
                    )
                )
            )
    try:
        with model.disable_adapter():
            for i in range(0, len(texts), 8):
                inp = tok(
                    texts[i : i + 8],
                    padding=True,
                    truncation=True,
                    max_length=320,
                    return_tensors="pt",
                ).to(model.device)
                model(**inp, use_cache=False, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    return {k: torch.cat(v) for k, v in data.items()}


def project(matrix, protection):
    return matrix - (matrix @ torch.linalg.pinv(protection, rtol=1e-5)) @ protection


def compose(model, features):
    config = copy.deepcopy(model.peft_config["sourceA"])
    config.r *= 2
    config.lora_alpha *= 2
    for name in ("average", "protected"):
        model.add_adapter(name, copy.deepcopy(config))
    for path, m in model.named_modules():
        if not hasattr(m, "lora_A"):
            continue
        rows = features[path.rsplit(".", 1)[0] + ".q_proj"]
        shared = rows[128:]
        a = [m.lora_A[s].weight.float() for s in ("sourceA", "sourceB")]
        b = [m.lora_B[s].weight.float() for s in ("sourceA", "sourceB")]
        m.lora_A["average"].weight.copy_(torch.cat(a))
        m.lora_B["average"].weight.copy_(torch.cat(b, 1) * 0.5)
        # Q, K and V consume the same normalized layer input.
        m.lora_A["protected"].weight.copy_(
            torch.cat(
                [
                    project(a[0], torch.cat([rows[64:128], shared])),
                    project(a[1], torch.cat([rows[:64], shared])),
                ]
            )
        )
        m.lora_B["protected"].weight.copy_(torch.cat(b, 1))
    model.peft_config[
        "protected"
    ].base_model_name_or_path = "mistralai/Mistral-7B-Instruct-v0.2"
    model.save_pretrained(
        OUT / "merge",
        selected_adapters=["protected"],
        safe_serialization=True,
        save_embedding_layers=False,
    )


def gold_nll(scores, rows):
    y = torch.tensor(
        [TASKS[r["task"]].index(r["gold"]) for r in rows], device=scores.device
    )
    return float(F.cross_entropy(scores, y))


def run_lora(model, tok, protected, measure):
    torch.cuda.synchronize()
    start = time.perf_counter()
    model = PeftModel.from_pretrained(
        model,
        str(ROOT / "lol_379"),
        adapter_name="sourceA",
        is_trainable=False,
        autocast_adapter_dtype=False,
    )
    torch.cuda.synchronize()
    first = time.perf_counter()
    model.load_adapter(
        str(ROOT / "lol_400"), adapter_name="sourceB", autocast_adapter_dtype=False
    )
    torch.cuda.synchronize()
    cold = {"lol_379": first - start, "lol_400": time.perf_counter() - first}
    model.eval()
    rows = task_rows()
    check = hot_swap(model, tok, [rows[0], rows[1], rows[192], rows[1]])
    print("swaps", check, flush=True)
    train = [r["prompt"] for r in rows if r["split"] == "train"]
    features = collect(model, tok, train + protected)
    compose(model, features)
    model.eval()
    scores = {}
    teacher = {}
    for task, name in zip(TASKS, ["sourceA", "sourceB"]):
        items = [r for r in rows if r["task"] == task]
        model.set_adapter(name)
        measure(task, model, tok, cold[task])
        source = score(model, tok, items)[0]
        teacher[task] = source.cpu().contiguous()
        tests = items[64:]
        with model.disable_adapter():
            base = score(model, tok, tests)[0]
        outs = {"base": base, "source": source[64:]}
        for adapter in ["average", "protected"]:
            model.set_adapter(adapter)
            outs[adapter] = score(model, tok, tests)[0]
        losses = {k: gold_nll(v, tests) for k, v in outs.items()}
        gain = losses["base"] - losses["source"]
        retained = (losses["base"] - losses["protected"]) / gain if gain > 0 else None
        examples = [
            dict(
                prompt=r["prompt"].split("Input:")[-1][:240],
                gold=r["gold"],
                **{k: TASKS[task][int(v[j].argmax())] for k, v in outs.items()},
            )
            for j, r in enumerate(tests)
        ]
        scores[task] = {
            "losses": losses,
            "gain": gain,
            "retained": retained,
            "pass_gate": gain > 0 and retained >= 0.5,
            "examples": examples,
        }
        print(task, losses, flush=True)
    save_file(teacher, ROOT / "teacher.safetensors")
    check["pass_gate"] = (
        check["mixed_nats_per_byte"] <= 0.01
        and check["carryover"] == 0
        and check["source_effect"] > 0
    )
    return {"swap": check, "tasks": scores}


def transfer(model, tok, protect):
    from safetensors.torch import load_file

    teacher = load_file(ROOT / "teacher.safetensors", device=str(model.device))
    results = {}
    saved = {}
    for task in TASKS:
        rows = [r for r in task_rows() if r["task"] == task]
        base, h = score(model, tok, rows)
        t = teacher[task]
        # Fit a conditional residual in candidate logit space with row-space protection.
        x = F.normalize(project(h, protect))
        residual = (t - base)[:64]
        matrix = x[:64] @ x[:64].T + 0.1 * torch.eye(64, device=x.device)

        def fit(y, x=x, matrix=matrix):
            return x[:64].T @ torch.linalg.solve(matrix, y)

        w = fit(residual)
        saved[task] = w.contiguous()
        shuffled = fit(residual.roll(1, 0))
        outputs = {
            "base": base[64:],
            "protected": (base + x @ w)[64:],
            "shuffled": (base + x @ shuffled)[64:],
        }
        prob = t[64:].softmax(-1)
        kl = {
            k: float(F.kl_div(v.log_softmax(-1), prob, reduction="batchmean"))
            for k, v in outputs.items()
        }
        nll = {k: gold_nll(v, rows[64:]) for k, v in outputs.items()}
        results[task] = {
            "kl": kl,
            "nll": nll,
            "pass_gate": kl["protected"] <= 0.9 * kl["base"]
            and nll["protected"] < min(nll["base"], nll["shuffled"]),
            "examples": [
                dict(
                    prompt=r["prompt"].split("Input:")[-1][:240],
                    gold=r["gold"],
                    **{k: TASKS[task][int(v[j].argmax())] for k, v in outputs.items()},
                )
                for j, r in enumerate(rows[64:])
            ],
        }
    saved["protection"] = protect.contiguous()
    save_file(saved, OUT / "transfer.safetensors")
    return results
