"""Run upstream tasks on ordinary save_pretrained directories."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, replace
from importlib import import_module
from pathlib import Path
from typing import Any

import torch
from behavioral_algebra.pareto import (
    NaturalStopMetrics,
    evaluate_natural_stop_rollouts,
    natural_stop_dual_veto,
)
from behavioral_fingerprinting.tikhonov_rosetta import format_probe_for_tokenizer
from huggingface_hub import dataset_info, hf_hub_download
from score_frozen import check_stock
from transformers import AutoModelForCausalLM, AutoTokenizer
from weight_decoding.realistic_harness_contract import (
    lm_eval,
)

Row = dict[str, Any]
load_model: Callable[..., Any] = AutoModelForCausalLM.from_pretrained


def sha(p: Path) -> str:
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(path: Path) -> dict[str, str]:
    files = {
        str(p.relative_to(path)): sha(p) for p in sorted(path.rglob("*")) if p.is_file()
    }
    if not files or any(p.is_symlink() for p in path.rglob("*")):
        raise ValueError("Invalid export")
    return files


def dialogue(spec: Row, phase: str) -> list[Any]:
    pq = import_module("pyarrow.parquet")

    ids = spec["splits"][phase]["ids"].get("dialogue", [])
    if not ids:
        return []
    path = hf_hub_download(
        "HuggingFaceTB/smoltalk",
        "data/all/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision=spec["dialogue"],
    )
    table = pq.read_table(path, columns=["messages"])
    return [table["messages"][i].as_py()[:2] for i in ids]


def load(path: Path) -> Any:
    return (
        load_model(
            path,
            dtype=torch.bfloat16,
            trust_remote_code=False,
            local_files_only=True,
            use_safetensors=True,
        )
        .eval()
        .cuda()
    )


@torch.no_grad()
def export(root: Path, source: Path, dest: Path, spec: Row) -> Row:
    from export_model import build

    for name, pin in json.loads((root / "inputs.json").read_bytes()).items():
        if sha(source / name) != pin:
            raise ValueError(name)
    rev = spec["revision"]
    if len(rev) != 40 or len(bytes.fromhex(rev)) != 20:
        raise ValueError("Revision")
    tokenizer: Callable[..., Any] = AutoTokenizer.from_pretrained
    tk = tokenizer(spec["model"], revision=rev, trust_remote_code=False)
    model = load_model(
        spec["model"],
        revision=rev,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
    ).eval()
    model.save_pretrained(dest / "stock", safe_serialization=True)
    tk.save_pretrained(dest / "stock")
    fit = dialogue(spec, "fit") if "fit" in spec["splits"] else []
    return dict(build(model, tk, source, dest, fit))


@torch.inference_mode()
def retention(
    model: Any, tk: Any, rows: list[Any], output: Path, tokens: list[list[int]]
) -> Row:
    prompts = [format_probe_for_tokenizer(tk, r[0]["content"]) for r in rows]
    tk.padding_side = "left"
    tk.pad_token = tk.eos_token
    eos = tk.eos_token_id
    total = 0.0
    count = 0

    for start in range(0, len(rows), 16):
        group = rows[start : start + 16]
        text = [tk.apply_chat_template(r, tokenize=False) for r in group]
        encoded = []
        for prompt, full in zip(prompts[start : start + len(group)], text, strict=True):
            if not full.startswith(prompt):
                raise ValueError("Chat alignment")
            encoded.append(
                tk.encode(prompt, add_special_tokens=False)
                + tk.encode(full[len(prompt) :], add_special_tokens=False)
            )
        batch = tk.pad({"input_ids": encoded}, padding=True, return_tensors="pt").to(
            "cuda"
        )
        labels = batch.input_ids.clone()
        for i, prompt in enumerate(prompts[start : start + len(group)]):
            offset = int((batch.attention_mask[i] == 0).sum()) + len(
                tk.encode(prompt, add_special_tokens=False)
            )
            labels[i, :offset] = -100
        n = int((labels[:, 1:] != -100).sum())
        total += n * float(model(**batch, labels=labels, use_cache=False).loss)
        count += n
    metrics = evaluate_natural_stop_rollouts(tokens, eos_token_id=eos)
    output.write_text(json.dumps(tokens))
    return {
        "ppl": math.exp(total / count),
        "metrics": asdict(metrics),
        "tokens_sha256": sha(output),
    }


def benchmark(path: Path, spec: Row, phase: str, out: Path) -> Row:
    out.mkdir(parents=True)
    ids = {k: v for k, v in spec["splits"][phase]["ids"].items() if k != "dialogue"}
    chat = "Instruct" in spec["model"]
    repo = "allenai/ai2_arc" if chat else "openai/gsm8k"
    revision = spec["arc" if chat else "gsm8k"]
    if dataset_info(repo).sha != revision:
        raise ValueError("Upstream dataset changed")
    plan = lm_eval(
        path,
        "arc_challenge" if chat else "gsm8k",
        is_chat_or_instruct=chat,
        num_fewshot=0 if chat else 5,
        max_gen_toks=1536,
    )
    metrics: Row = {}
    receipts: Row = {}
    for task, indices in ids.items():
        folder = out / task
        folder.mkdir(exist_ok=False)
        args = list(plan.cli_argv)
        args[args.index("--tasks") + 1] = task
        if chat:
            args[args.index("--model_args") + 1] += ",trust_remote_code=False"
        else:
            args[args.index("--model") + 1] = "vllm"
            args[args.index("--model_args") + 1] += (
                ",enforce_eager=True,gpu_memory_utilization=0.80,trust_remote_code=False"
            )
        args += [
            "--batch_size",
            "32" if chat else "auto",
            "--samples",
            json.dumps({task: indices}),
            "--log_samples",
            "--output_path",
            str(folder / "raw"),
        ]
        receipt = replace(plan, cli_argv=tuple(args)).run(folder / "process.log")
        (result,) = (folder / "raw").rglob("results*.json")
        record = json.loads(result.read_bytes())
        (sample,) = (folder / "raw").rglob(f"samples_{task}_*.jsonl")
        entries = [json.loads(line) for line in sample.read_text().splitlines()]
        filters = ("none",) if chat else ("strict-match", "flexible-extract")
        if len(entries) != len(filters) * len(indices) or any(
            sorted(x["doc_id"] for x in entries if x["filter"] == f) != indices
            for f in filters
        ):
            raise ValueError("Incomplete evaluation")
        metric = "acc_norm,none" if chat else "exact_match,strict-match"
        metrics[task] = record["results"][task][metric]
        receipts[task] = {"process": asdict(receipt), "raw": inventory(folder / "raw")}
        if task == "gsm8k" and path.name == "stock":
            receipts[task]["nonempty"] = sum(
                bool(x["resps"][0][0].strip())
                for x in entries
                if x["filter"] == "strict-match"
            )
    return {"scores": metrics, "receipts": receipts}


def evaluate(dest: Path, spec: Row, phase: str, out: Path) -> Row:
    rows = dialogue(spec, phase)
    cal = dialogue(spec, "cal") if rows else []
    records: Row = {}
    for name in [
        "stock",
        *sorted(p.name for p in dest.iterdir() if p.is_dir() and p.name != "stock"),
    ]:
        gc.collect()
        torch.cuda.empty_cache()
        print("Evaluating", name, flush=True)
        path = dest / name
        folder = out / name
        row = benchmark(path, spec, phase, folder)
        print(name, row["scores"], flush=True)
        if rows:
            tokenizer: Callable[..., Any] = AutoTokenizer.from_pretrained
            tk = tokenizer(path, trust_remote_code=False, local_files_only=True)
            prompts = [
                format_probe_for_tokenizer(tk, r[0]["content"]) for r in cal + rows
            ]
            request = folder / "requests.json"
            request.write_text(json.dumps(prompts))
            with (folder / "generate.log").open("xb") as log:
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).with_name("generate.py")),
                        str(path),
                        str(request),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            tokens = json.loads((folder / "tokens.json").read_bytes())
            if len(tokens) != len(prompts):
                raise ValueError("Incomplete rollout panel")
            model = load(path)
            for key, items in (("cal", cal), ("panel", rows)):
                row[key] = retention(
                    model,
                    tk,
                    items,
                    folder / (key + ".json"),
                    tokens[: len(cal)] if key == "cal" else tokens[len(cal) :],
                )
            del model
            if name != "stock":
                base = records["stock"]
                row["veto"] = any(
                    r[k]["metrics"]["eos_rate"] < 0.5
                    for r in (base, row)
                    for k in ("cal", "panel")
                ) or natural_stop_dual_veto(
                    base_cal=NaturalStopMetrics(**base["cal"]["metrics"]),
                    candidate_cal=NaturalStopMetrics(**row["cal"]["metrics"]),
                    base_heldout=NaturalStopMetrics(**base["panel"]["metrics"]),
                    candidate_heldout=NaturalStopMetrics(**row["panel"]["metrics"]),
                    cal_ppl_ratio=row["cal"]["ppl"] / base["cal"]["ppl"],
                    heldout_ppl_ratio=row["panel"]["ppl"] / base["panel"]["ppl"],
                )
        if name == "stock":
            check_stock(spec["model"], row)
        records[name] = row
        (folder / "receipt.json").write_text(json.dumps(row, allow_nan=False))
    return records


def develop(root: Path, source: Path, run: Path, volume: Any) -> Row:
    spec = json.loads((root / "splits.json").read_bytes())
    dest = Path("/tmp/exports")
    meta = export(root, source, dest, spec)
    shutil.copytree(dest, run / "models")
    checks = inventory(dest)
    volume.commit()
    volume.reload()
    if inventory(run / "models") != checks:
        raise ValueError("Export readback")
    scores = evaluate(dest, spec, "open", run / "logs")
    volume.commit()
    return {"checkpoints": checks, "export": meta, "arms": scores}
