"""Native Transformers admission and paired selection trajectory diagnostics."""

import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from transformers import AutoTokenizer, Qwen2MoeForCausalLM

from assets import CACHE, checkpoint
from capture import batch
from circuits import COMPUTE, summarize
from integrity import inventory, read, require_native
from pools import encode
from routing import Router


def check(path: Path) -> dict[str, Any]:
    info = read(path / "inventory.json")
    require_native(checkpoint(info["plan"]["receiver"]), path)
    actual = inventory(path)
    del actual["inventory.json"]
    if actual != info["files"]:
        raise ValueError("Checkpoint digest mismatch")
    return info


@torch.inference_mode()
def measure(name: str) -> None:
    path = CACHE / "matrix" / name
    info = check(path)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    model = (
        Qwen2MoeForCausalLM.from_pretrained(path, dtype=torch.bfloat16).eval().cuda()
    )
    inputs, idx, _ = batch(tok, "select")
    examples = {k: v.cuda() for k, v in inputs.items()}
    # Require a successful native forward before attaching any observations.
    native = model(**examples, use_cache=False, logits_to_keep=1).logits
    if not torch.isfinite(native).all():
        raise ValueError("Invalid native logits")
    plan = info["plan"]
    history: list[list[int]] = []
    report: dict[str, Any] = {}
    prompts = json.loads((CACHE / "development.json").read_bytes())["cal_chat"]
    chat = tok(
        [
            tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for text in prompts
        ],
        return_tensors="pt",
        padding=True,
    )
    marked = (torch.arange(len(idx))[:, None], idx)
    for compute in COMPUTE:
        router = Router(plan["policy"], compute, history)
        routes: list[Tensor] = []
        counts: list[Tensor] = []

        def make_hook(
            j: int,
            router: Router = router,
            routes: list[Tensor] = routes,
            counts: list[Tensor] = counts,
        ) -> Any:
            def record(module: Any, args: Any, output: Tensor) -> Tensor:
                logits = router.apply(j, output)
                probs = logits.float().softmax(-1)
                routes.append(probs.argmax(1).clamp_max(logits.size(1) - 8).cpu())
                counts.append((probs.topk(8).indices < logits.size(1) - 8).sum(1).cpu())
                return logits

            return record

        handles = [
            model.model.layers[i].mlp.gate.register_forward_hook(make_hook(j))
            for j, i in enumerate(info["depths"])
        ]
        model.model(**examples, use_cache=False)

        def selected(t: Tensor) -> Tensor:
            return t.view(inputs["input_ids"].shape)[marked].flatten()

        summary = summarize(
            list(map(selected, routes)),
            list(map(selected, counts)),
            plan["width"],
            model.config.hidden_size,
        )
        routes.clear()
        counts.clear()
        model.model(**chat.to("cuda"), use_cache=False)
        valid = chat.attention_mask.cpu().flatten().bool()
        dialogue = [k[valid].bincount(minlength=9).tolist() for k in counts]
        summary["dialogue_hist"] = dialogue
        if compute == "sink":
            history = dialogue
        summary["dialogue_active_flops"] = (
            6
            * plan["width"]
            * model.config.hidden_size
            * sum(sum(i * v for i, v in enumerate(row)) / sum(row) for row in dialogue)
        )
        report[compute] = summary
        for handle in handles:
            handle.remove()
    root = CACHE / "selection"
    root.mkdir(exist_ok=True)
    (root / f"{name}.json").write_bytes(encode(report))
    print(name, report["sink"]["mi_nats"], report["sink"]["churn"])


if __name__ == "__main__":
    measure(sys.argv[1])
