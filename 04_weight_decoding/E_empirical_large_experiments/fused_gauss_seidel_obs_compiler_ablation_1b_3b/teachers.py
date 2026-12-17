from __future__ import annotations

import gc

import torch
from panel import audit, opened
from runtime import Record, digits, inventory, load


def collect() -> Record:
    banks = opened()
    result: Record = {"split": audit(banks), "files": {}}
    prompts = banks["P_fit"]
    for name in ("math", "coder", "ssm"):
        print("Loading", name, flush=True)
        model, tok = load(name)
        model.cuda()
        result["files"][name] = inventory(name)
        batch = tok(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to("cuda")
        values = model(**batch).logits[:, -1].float()[:, digits(tok)]
        result[name] = values.cpu().tolist()
        if name == "ssm":
            suffix = tok.encode(".", add_special_tokens=False)
            if len(suffix) != 1:
                raise ValueError("Nonatomic punctuation")
            scores = []
            for d in range(10):
                x = tok(
                    [p + str(d) for p in prompts],
                    padding=True,
                    return_tensors="pt",
                    add_special_tokens=False,
                ).to("cuda")
                if not (x.input_ids[:, -1] == digits(tok)[d]).all():
                    raise ValueError("Digit boundary")
                scores.append(
                    model(**x).logits[:, -1].float().log_softmax(1)[:, suffix[0]]
                )
            result["continuation"] = (values + torch.stack(scores, 1)).cpu().tolist()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return result
