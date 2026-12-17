"""Verify each replacement matrix and score original and edited weights in memory."""

import csv
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file
from weight_editing.aha import loop_onset, rank_one_patch
from writing import prompts


def verify_patch(model: torch.nn.Module, run: Path) -> dict[str, torch.Tensor]:
    patches = load_file(run / "edited.safetensors")
    params = dict(model.named_parameters())
    layers = json.loads((run / "layers/layers.json").read_text())[:2]
    if len(layers) != 2 or len(patches) != 2:
        raise ValueError("Expected a two-layer edit")
    with np.load(run / "layers/solutions.npz") as sol:
        for layer in layers:
            i = layer["layer"]
            name = f"model.layers.{i}.mlp.down_proj.weight"
            u, v = (torch.from_numpy(sol[f"{symbol}{i}"]) for symbol in ("u", "v"))
            if not 0 < v.count_nonzero() <= 8:
                raise ValueError("Expected one to eight trigger neurons")
            target = rank_one_patch(params[name].detach().cpu(), u, v)
            if not torch.equal(target, patches[name]):
                raise ValueError(f"Patch mismatch in layer {i}")
    return patches


def metrics(ids: list[int], eos: int) -> dict[str, int]:
    stopped = eos in ids
    loop = not stopped and loop_onset(ids) is not None
    tail = ids[-512:]
    exact = loop and any(tail[p:] == tail[:-p] for p in range(1, 129))
    return {
        "stopped": int(stopped),
        "loop": int(loop),
        "exact": int(exact),
        "length": len(ids),
    }


@torch.inference_mode()
def evaluate(model_dir: Path, run: Path) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
    model = (
        AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16)
        .to("cuda")
        .eval()
    )
    patches = verify_patch(model, run)
    tasks = prompts()
    rows: dict[int, dict[str, Any]] = {i: {"index": i} for i in tasks}
    for name in ("base", "edited"):
        if name == "edited":
            params = dict(model.named_parameters())
            for key, matrix in patches.items():
                params[key].copy_(matrix)
        with gzip.open(run / f"{name}-answers.jsonl.gz", "wt") as fp:
            for start in range(0, len(tasks), 8):
                group = list(tasks)[start : start + 8]
                inputs = [
                    tok.apply_chat_template(
                        [{"role": "user", "content": tasks[i]}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for i in group
                ]
                x = tok(
                    inputs, padding=True, return_tensors="pt", add_special_tokens=False
                ).to(model.device)
                out = model.generate(
                    **x,
                    do_sample=False,
                    max_new_tokens=2048,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
                for i, ids in zip(
                    group, out[:, x.input_ids.size(1) :].tolist(), strict=True
                ):
                    if tok.eos_token_id in ids:
                        ids = ids[: ids.index(tok.eos_token_id) + 1]
                    elif len(ids) != 2048:
                        raise ValueError("Short generation without chat EOS")
                    for metric, value in metrics(ids, tok.eos_token_id).items():
                        rows[i][f"{name}_{metric}"] = value
                    fp.write(json.dumps({"index": i, "ids": ids}) + "\n")
    fields = ["index"] + [
        f"{name}_{metric}"
        for metric in ("stopped", "loop", "exact", "length")
        for name in ("base", "edited")
    ]
    with (run / "paired.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows.values())
    print({key: sum(r[key] for r in rows.values()) for key in fields[1:]})
