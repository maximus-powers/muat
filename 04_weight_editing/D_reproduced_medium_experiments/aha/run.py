"""Run AHA's calibration, matched pairs, sparse edit and paired evaluation on Qwen2.5."""

import argparse
import gzip
import hashlib
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

from prepare import REVISION, verify
from weight_editing.aha import retry_stats, rewind_margin

STAGES = ("practice", "pairs", "fit", "score")


def practice(model: Path, run: Path) -> None:
    from aha import evals
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model)
    fit = evals.split_ids("fit_gen")
    settings = dict(evals.SAMPLING, max_tokens=2048)
    llm = LLM(
        model=str(model),
        dtype="bfloat16",
        max_model_len=5632,
        seed=0,
        gpu_memory_utilization=0.87,
        max_num_seqs=384,
    )
    groups = {
        name: [p for p in evals.load_problems(name) if p["id"] in fit]
        for name in ("gsm8k_train", "math_train")
    }
    if [len(ps) for ps in groups.values()] != [256, 256]:
        raise ValueError("Expected the original 512 practice problems")
    questions = [
        evals.chat_prompt(tok, p["problem"]) for ps in groups.values() for p in ps
    ]
    outputs = iter(llm.generate(questions, SamplingParams(**settings)))
    for name, problems in groups.items():
        with gzip.open(run / f"{name}_samples.jsonl.gz", "wt") as file:
            for problem in problems:
                answer = next(outputs).outputs[0]
                if answer.finish_reason not in ("length", "stop"):
                    raise RuntimeError(answer.finish_reason)
                row = {
                    "id": problem["id"],
                    "text": answer.text,
                    "cut": answer.finish_reason == "length",
                    "token_ids": list(answer.token_ids),
                }
                file.write(json.dumps(row) + "\n")


def practice_hashes(run: Path) -> dict[str, str]:
    return {
        p: hashlib.sha256((run / p).read_bytes()).hexdigest()
        for p in ("gsm8k_train_samples.jsonl.gz", "math_train_samples.jsonl.gz")
    }


def reuse_practice(source: Path, run: Path, config: dict[str, Any]) -> None:
    """Allow only a change in margin when reusing the unedited traces."""
    import shutil

    manifest = json.loads((source / "manifest.json").read_text())
    hashes = manifest.pop("practice_sha256")
    if manifest != {**config, "margin": manifest["margin"]}:
        raise ValueError("Cannot share practice traces across models or runtimes")
    actual = practice_hashes(source)
    if hashes != actual:
        raise ValueError("Practice traces have changed")
    for filename in actual:
        shutil.copyfile(source / filename, run / filename)
    if hashes != practice_hashes(run):
        raise ValueError("Practice trace copy failed")


def pairs(model: Path, run: Path, margin: int) -> None:
    from aha import direction

    folder = run / "pairs"
    direction.make_pairs(model, run, folder, margin=margin)
    records = json.loads((folder / "continuations.json").read_text())
    stops = loops = matched = 0
    for row in records:
        runs = [r["ids"] for r in row["conts"]]
        stats = retry_stats(runs, budget=3072)
        if stats.attempts != 8 or stats.loops != sum(c["loops"] for c in row["conts"]):
            raise ValueError("Unexpected retry count or disagreement with AHA")
        stops += stats.stops
        loops += stats.loops
        matched += stats.matched
    summary = {
        "prefixes": len(records),
        "attempts": len(records) * 8,
        "loops": loops,
        "stopped_short_of_cap": stops,
        "matched": matched,
    }
    (run / "retry-summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


def fit(model: Path, run: Path) -> None:
    from unittest.mock import patch

    import torch
    from aha import direction, edit

    folder = run / "pairs"
    direction.build_direction(model, folder)

    # Qwen2.5 has a text backbone and no language_model component in its keys.
    def down_proj(layer: int) -> str:
        return f"model.layers.{layer}.mlp.down_proj.weight"

    edit.collect_activations(model, run, run / "activations")
    torch.manual_seed(0)
    with patch.object(edit, "down_proj", down_proj):
        edit.search_layers(model, folder, run / "activations", run / "layers")
        ranking = json.loads((run / "layers/layers.json").read_text())
        if len(ranking) < 2:
            raise ValueError("Fewer than two eligible AHA layers")
        selected = sorted(row["layer"] for row in ranking[:2])
        edit.write_edit(model, run / "layers", selected, run / "edited.safetensors")


def identity(model: Path, margin: int) -> dict[str, Any]:
    files = list(model.glob("model*.safetensors"))
    if (
        len(files) != 1
        or json.loads((model / "config.json").read_text())["model_type"] != "qwen2"
    ):
        raise ValueError("Pass a single-file Qwen2.5 text checkpoint")
    files += [
        model / key
        for key in (
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        )
    ]
    hashes = {}
    for path in files:
        h = hashlib.sha256()
        with path.open("rb") as fp:
            for block in iter(lambda: fp.read(2**20), b""):
                h.update(block)
        hashes[path.name] = h.hexdigest()
    return {
        "upstream": REVISION,
        "margin": margin,
        "files": hashes,
        "versions": {
            name: version(name)
            for name in ("torch", "transformers", "vllm", "tokenizers", "numpy")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--window-start",
        action="store_true",
        help="Restart at the beginning of the matched window",
    )
    parser.add_argument(
        "--reuse-practice",
        type=Path,
        help="Copy the verified unedited traces from this prior run",
    )
    parser.add_argument("--stage", choices=STAGES)
    args = parser.parse_args()
    if args.stage is None:
        # Separate processes release the vLLM cache before activation collection.
        for stage in STAGES:
            subprocess.run(
                [sys.executable, __file__, *sys.argv[1:], "--stage", stage], check=True
            )
        return
    root, model, run = args.checkout.resolve(), args.model.resolve(), args.run.resolve()
    verify(root)
    sys.path.insert(0, str(root / "src"))
    margin = rewind_margin(window_start=args.window_start)
    config = identity(model, margin)
    manifest = run / "manifest.json"
    if args.stage == "practice":
        run.mkdir(parents=True, exist_ok=False)
        if args.reuse_practice:
            reuse_practice(args.reuse_practice.resolve(), run, config)
        else:
            practice(model, run)
        config["practice_sha256"] = practice_hashes(run)
        manifest.write_text(json.dumps(config, indent=2))
        return
    config["practice_sha256"] = practice_hashes(run)
    if json.loads(manifest.read_text()) != config:
        raise ValueError("Checkpoint, settings or versions changed between stages")
    if args.stage == "pairs":
        pairs(model, run, margin)
    elif args.stage == "fit":
        fit(model, run)
    else:
        from score import evaluate

        evaluate(model, run)


if __name__ == "__main__":
    main()
