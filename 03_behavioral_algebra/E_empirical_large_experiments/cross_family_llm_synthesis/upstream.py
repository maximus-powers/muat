"""Export and measure a frozen model using the unmodified harness CLI."""

import json
import time
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cross_family_llm_synthesis.screen import RECEIVER, digest
else:
    from screen import RECEIVER, digest

STOCK = "Qwen/Qwen2.5-0.5B-Instruct"
HARNESS = "0.4.13"
# Published five-shot accuracy less two binomial standard errors on 64 items.
REFERENCE = 0.268
FLOOR = REFERENCE - 2 * (REFERENCE * (1 - REFERENCE) / 64) ** 0.5
Record = dict[str, Any]


def inventory(root: Path) -> dict[str, str]:
    result = {}
    for file in sorted(root.rglob("*")):
        if file.is_file():
            h = sha256()
            with file.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 << 20), b""):
                    h.update(chunk)
            result[str(file.relative_to(root))] = h.hexdigest()
    return result


def load(repo: str, rev: str) -> tuple[Any, Any]:
    import re

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not re.fullmatch("[0-9a-f]{40}", rev):
        raise ValueError("Unpinned revision")
    model = (
        AutoModelForCausalLM.from_pretrained(
            repo,
            revision=rev,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            use_safetensors=True,
        )
        .to("cuda")
        .eval()
    )
    tok = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=False)  # type: ignore[no-untyped-call]
    return model, tok


def evaluate(path: Path, screen: Record, held: bool) -> Record:
    from huggingface_hub import HfApi
    from weight_decoding.realistic_harness_contract import lm_eval  # type: ignore[import-untyped]

    task = "arc_challenge" if held else "gsm8k"
    repo = "allenai/ai2_arc" if held else "openai/gsm8k"
    if (
        HfApi().dataset_info(repo).sha != screen["arc" if held else "gsm"]
        or version("lm_eval") != HARNESS
    ):
        raise RuntimeError("Dataset or harness changed")
    indices = sorted(map(int, screen["reserved"])) if held else list(range(64))
    plan = lm_eval(
        path,
        task,
        is_chat_or_instruct=True,
        num_fewshot=0 if held else 5,
        max_gen_toks=1536,
    )
    out = Path("/tmp/harness") / path.name / task
    out.mkdir(parents=True, exist_ok=False)
    invocation = replace(
        plan,
        cli_argv=plan.cli_argv
        + (
            "--batch_size",
            "32",
            "--samples",
            json.dumps({task: indices}),
            "--log_samples",
            "--output_path",
            str(out),
        ),
    )
    log = Path("/tmp/harness.log") if not held else Path("/tmp") / (path.name + ".log")
    try:
        receipt = invocation.run(log)
    except Exception:
        print(log.read_text()[-3500:], flush=True)
        raise
    (raw,) = out.rglob("results_*.json")
    (samples,) = out.rglob("samples_*.jsonl")
    questions = [
        digest(json.loads(line)["doc"]["question"])
        for line in samples.read_text().splitlines()
        if json.loads(line)["filter"] == ("none" if held else "flexible-extract")
    ]
    expected = [screen["reserved"][str(i)] for i in indices] if held else screen["dev"]
    if sorted(questions) != sorted(expected):
        raise ValueError("Unexpected scored items")
    result = json.loads(raw.read_bytes())
    metric = "acc,none" if held else "exact_match,flexible-extract"
    return {
        "receipt": asdict(receipt),
        "raw": raw.read_text(),
        "json_sha256": sha256(raw.read_bytes()).hexdigest(),
        "questions": questions,
        "metric": metric,
        "score": result["results"][task][metric],
    }


def natural(path: Path, prompts: list[str]) -> Record:
    import torch
    from behavioral_algebra.pareto import evaluate_natural_stop_rollouts
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = (
        AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code=False, dtype=torch.bfloat16
        )
        .to("cuda")
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
        path, trust_remote_code=False, padding_side="left"
    )
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        for p in prompts
    ]
    batch = tokenizer(
        texts, add_special_tokens=False, padding=True, return_tensors="pt"
    ).to("cuda")
    eos = tokenizer.eos_token_id
    with torch.inference_mode():
        tokens = model.generate(
            **batch,
            do_sample=False,
            max_new_tokens=1536,
            eos_token_id=eos,
            pad_token_id=tokenizer.pad_token_id,
        )
    rows = tokens[:, batch.input_ids.shape[1] :].tolist()
    rows = [row[: row.index(eos) + 1] if eos in row else row for row in rows]
    return {
        "metrics": asdict(evaluate_natural_stop_rollouts(rows, eos_token_id=eos)),
        "eos": eos,
        "rows": rows,
    }


def develop(arm: str, screen: Record, root: Path, volume: Any) -> Record:
    import gc

    import torch
    from weight_decoding.realistic_harness_contract import (
        assert_published_stock_sanity_floor,
    )

    start = time.monotonic()
    torch.manual_seed(1729)
    torch.set_num_threads(4)
    path = root / arm
    model, tok = load(STOCK, RECEIVER)
    diagnostics: Record = {}
    if arm != "stock":
        if TYPE_CHECKING:
            from cross_family_llm_synthesis.compile_transfer import compile_transfer
        else:
            from compile_transfer import compile_transfer

        diagnostics = compile_transfer(arm, model, tok, screen["banks"])
    path.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(path, safe_serialization=True)
    tok.save_pretrained(path)
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    hashes = inventory(path)
    volume.commit()
    volume.reload()
    if inventory(path) != hashes:
        raise ValueError("Checkpoint changed across reload")
    print("exported", arm, flush=True)
    result = evaluate(path, screen, False)
    print("upstream", arm, result["score"], flush=True)
    if arm == "stock":
        assert_published_stock_sanity_floor(
            {"gsm8k": result["score"]}, {"gsm8k": FLOOR}
        )
    result["natural"] = natural(path, screen["banks"]["G_cal"])
    result.update(
        arm=arm,
        files=hashes,
        diagnostics=diagnostics,
        elapsed_s=time.monotonic() - start,
    )
    return result
