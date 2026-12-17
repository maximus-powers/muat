"""Export and measure a frozen model using the unmodified harness CLI."""

import json
import time
from dataclasses import asdict, replace
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from cross_family_llm_synthesis.screen import RECEIVER, digest
else:
    from screen import RECEIVER, digest

STOCK = "Qwen/Qwen2.5-0.5B-Instruct"
HARNESS = "0.4.13"
# Prespecified development gate for five-shot GSM8K.
FLOOR = 0.268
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


def sample_outcomes(
    samples: Path, expected: list[str], held: bool, score: float
) -> list[int]:
    """Read only upstream metrics and order them by the frozen question hashes."""
    rows = [json.loads(line) for line in samples.read_text().splitlines()]
    field, label = ("acc", "none") if held else ("exact_match", "flexible-extract")
    pairs = [
        (digest(row["doc"]["question"]), row[field])
        for row in rows
        if row["filter"] == label
    ]
    questions = [q for q, _ in pairs]
    if sorted(questions) != sorted(expected):
        raise ValueError("Unexpected scored items")
    values = dict(pairs)
    if len(values) != len(expected) or any(v not in (0, 1) for v in values.values()):
        raise ValueError("Invalid upstream outcomes")
    outcomes = [int(values[q]) for q in expected]
    if sum(outcomes) / len(expected) != score:
        raise ValueError("Sample mean mismatch")
    return outcomes


def evaluate(path: Path, screen: Record, held: bool) -> Record:
    from huggingface_hub import HfApi
    from weight_decoding.realistic_harness_contract import (  # type: ignore[import-untyped]
        lm_eval,
    )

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
    started = datetime.now(UTC).isoformat()
    out = Path("/tmp/harness") / uuid4().hex / path.name / task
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
    log = out.with_suffix(".log")
    try:
        receipt = invocation.run(log)
    except Exception:
        print(log.read_text()[-3500:], flush=True)
        raise
    (raw,) = out.rglob("results_*.json")
    (samples,) = out.rglob("samples_*.jsonl")
    expected = [screen["reserved"][str(i)] for i in indices] if held else screen["dev"]
    result = json.loads(raw.read_bytes())
    metric = "acc,none" if held else "exact_match,flexible-extract"
    outcomes = sample_outcomes(samples, expected, held, result["results"][task][metric])
    return {
        "outcomes": outcomes,
        "started_at_utc": started,
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "receipt": asdict(receipt),
        "raw": raw.read_text(),
        "json_sha256": sha256(raw.read_bytes()).hexdigest(),
        "questions": expected,
        "metric": metric,
        "score": result["results"][task][metric],
    }


def refresh_open(
    root: Path, checkpoints: dict[str, dict[str, str]], screen: Record
) -> dict[str, Record]:
    """Measure one saved stock export followed by saved edits on the open panel."""
    from weight_decoding.realistic_harness_contract import (
        assert_published_stock_sanity_floor,
    )

    (stock,) = [name for name in checkpoints if Path(name).name == "stock"]
    results: dict[str, Record] = {}
    for name in [stock, *(key for key in checkpoints if key != stock)]:
        path = root / name
        if inventory(path) != checkpoints[name]:
            raise ValueError("Checkpoint mismatch")
        row = evaluate(path, screen, False)
        if name == stock:
            assert_published_stock_sanity_floor(
                {"gsm8k": row["score"]}, {"gsm8k": FLOOR}
            )
        elif results[stock]["evaluated_at_utc"] >= row["started_at_utc"]:
            raise ValueError("Stock must precede edit")
        results[name] = row
        row["stock_evaluated_at_utc"] = results[stock]["evaluated_at_utc"]
    return results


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


def develop(
    arm: str, screen: Record, root: Path, volume: Any, stock: Record | None = None
) -> Record:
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
    if arm != "stock":
        if stock is None or stock["arm"] != "stock":
            raise ValueError("Missing stock measurement")
        assert_published_stock_sanity_floor({"gsm8k": stock["score"]}, {"gsm8k": FLOOR})
    result = evaluate(path, screen, False)
    result["stock_evaluated_at_utc"] = (
        result["evaluated_at_utc"] if stock is None else stock["evaluated_at_utc"]
    )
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
