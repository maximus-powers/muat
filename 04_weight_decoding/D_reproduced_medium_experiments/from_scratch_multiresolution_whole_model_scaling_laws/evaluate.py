"""Unmodified benchmark CLIs and token-level retention on open rows only."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any
from zipfile import ZipFile

ROOT = Path("/out")
PANEL = ROOT / "selection"
PROSE = ROOT / "prose.json"
LM = {
    "mmlu_pro": "exact_match",
    "leaderboard_bbh": "acc_norm",
    "minerva_math": "math_verify",
    "ifeval": "prompt_level_strict_acc",
    "gsm8k": "exact_match",
}


def read(p: Path) -> Any:
    return json.loads(p.read_bytes())


def digest(p: Path) -> str:
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def retention(model: Path) -> list[dict[str, Any]]:
    from vllm import LLM, SamplingParams
    from weight_decoding.vllm_ultra_circuit_plugin import (
        validate_vllm_retention_witness,
    )

    engine = LLM(
        model=str(model),
        trust_remote_code=False,
        dtype="bfloat16",
        max_model_len=1024,
        max_num_seqs=128,
        enforce_eager=True,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
    )
    tok = engine.get_tokenizer()
    rows = read(PROSE)
    queries = [
        tok.apply_chat_template(
            [{"role": "user", "content": row[1]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for row in rows
    ]
    eos = [151645, 151643]
    generated = engine.generate(
        queries,
        SamplingParams(temperature=0, max_tokens=512, stop_token_ids=eos),
        use_tqdm=False,
    )
    ppl = engine.generate(
        [r[2] for r in rows],
        SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1),
        use_tqdm=False,
    )
    witnesses = []
    for row, g, p in zip(rows, generated, ppl, strict=True):
        out = g.outputs[0]
        logprobs = [
            float(d[p.prompt_token_ids[i]].logprob)
            for i, d in enumerate(p.prompt_logprobs[1:], 1)
        ]
        w = dict(
            id=row[0],
            token_ids=list(out.token_ids),
            finish_reason=out.finish_reason,
            stopped_on_eos=out.finish_reason == "stop",
            prose_logprobs=logprobs,
        )
        total, unique = validate_vllm_retention_witness(
            w, max_tokens=512, eos_token_ids=eos, vocab_size=152064
        )
        witnesses.append(dict(w, total_4grams=total, unique_4grams=unique))
    return witnesses


def setup(work: Path) -> None:
    from offline_assets import stage

    stage(work)
    os.environ.update(
        HF_HOME=str(work / "hf"), HF_DATASETS_CACHE=str(work / "datasets")
    )
    for key in ("light_filter.py", "sources.json", "open_ids.json"):
        shutil.copyfile(PANEL / key, work / key)
    with ZipFile(PANEL / "language.zip") as z:
        for item in z.namelist():
            if item.startswith("datasets/"):
                z.extract(item, work)
    shutil.copytree(
        ROOT / "gsm" / "openai___gsm8k", work / "datasets" / "openai___gsm8k"
    )


def benchmark(task: str, model: Path, work: Path, record: dict[str, Any]) -> None:
    dest = work / "results"
    data = read(PANEL / "open_ids.json")
    if task in LM:
        samples = (
            {"gsm8k": list(range(12))} if task == "gsm8k" else data["lm_eval"][task]
        )
        args = [
            "lm_eval",
            "run",
            "--model",
            "vllm",
            "--model_args",
            f"pretrained={model},trust_remote_code=False,dtype=bfloat16,max_model_len=8192,enforce_eager=True,gpu_memory_utilization=0.83,max_num_seqs=32,max_num_batched_tokens=8192",
            "--tasks",
            ",".join(sorted(samples)),
            "--apply_chat_template",
            "--batch_size",
            "auto",
            "--samples",
            json.dumps(samples),
            "--log_samples",
            "--output_path",
            str(dest),
        ]
        package, pin = "lm_eval", "0.4.13"
    elif task == "math_500":
        params = f"model_name={model},override_chat_template=True,trust_remote_code=False,dtype=bfloat16,max_model_length=4096,max_num_batched_tokens=4096,gpu_memory_utilization=0.9,generation_parameters={{max_new_tokens:2048,temperature:0}}"
        args = [
            "lighteval",
            "vllm",
            params,
            "math_500_open|0",
            "--output-dir",
            str(dest),
            "--save-details",
            "--custom-tasks",
            str(work / "light_filter.py"),
        ]
        package, pin = "lighteval", "0.13.0"
    elif task in ("humaneval", "mbpp"):
        spec = read(PANEL / "code_ids.json")[task]
        path = PANEL / (task + "-open.jsonl")
        if digest(path) != spec["sha256"]:
            raise ValueError("EvalPlus data drift")
        os.environ[task.upper() + "_OVERRIDE_PATH"] = str(path)
        args = [
            "evalplus.evaluate",
            "--model",
            str(model),
            "--backend",
            "vllm",
            "--dataset",
            task,
            "--greedy",
            "--n_samples",
            "1",
            "--tp",
            "1",
            "--dtype",
            "bfloat16",
            "--trust_remote_code=False",
            "--parallel",
            "2",
            "--root",
            str(dest),
        ]
        package, pin = "evalplus", "0.3.1"
    else:
        raise ValueError("Unexpected suite")
    if version(package) != pin:
        raise ValueError("Unexpected evaluator")
    record.update(package=package, version=pin, command=args)
    print(args, flush=True)
    subprocess.run(args, check=True)
    scores: dict[str, int] = {}
    if task in LM:
        for name, expected in samples.items():
            (path,) = dest.rglob("samples_" + name + "_*.jsonl")
            rows = sorted(
                [
                    r
                    for r in map(json.loads, path.read_bytes().splitlines())
                    if task != "gsm8k" or r.get("filter") == "strict-match"
                ],
                key=lambda r: r["doc_id"],
            )
            if [r["doc_id"] for r in rows] != expected:
                raise ValueError("Wrong upstream sample IDs")
            ids = (
                expected
                if task == "gsm8k"
                else read(PANEL / "row_map.json")[task][name]
            )
            for idx, r in zip(ids, rows, strict=True):
                scores[str(idx)] = r[LM[task]]
    elif task == "math_500":
        import pyarrow.parquet as pq

        (path,) = dest.rglob("details_*math_500_open*.parquet")
        rows = pq.read_table(path).to_pylist()
        lookup = data["lighteval"][task]
        if len(rows) != len(lookup):
            raise ValueError("MATH coverage")
        for r in rows:
            (val,) = [
                v
                for k, v in r.get("metric", r.get("metrics")).items()
                if k.startswith("pass@k:k=1")
            ]
            doc = r.get("doc", r.get("document", {}))
            if isinstance(doc, str):
                doc = json.loads(doc)
            index = doc.get("id") if isinstance(doc, dict) else None
            if index is None:
                index = r.get("sample_uid", r.get("id"))
            scores[str(sorted(lookup.values())[int(index)])] = val
    else:
        (path,) = dest.rglob("*eval_results.json")
        native = read(path)["eval"]
        if set(native) != set(spec["ids"]):
            raise ValueError("EvalPlus coverage")
        record["outcomes"] = {}
        for item in spec["ids"]:
            (row,) = native[item]
            record["outcomes"][item] = [row["base_status"], row["plus_status"]]
            scores[item] = int(
                row["base_status"] == "pass" and row["plus_status"] == "pass"
            )
    record.update(
        scores=scores,
        artifacts={
            str(p.relative_to(dest)): digest(p) for p in dest.rglob("*") if p.is_file()
        },
    )
    shutil.copytree(dest, Path(record["directory"]) / "native", dirs_exist_ok=True)


def induction(model: Path) -> list[dict[str, Any]]:
    from vllm import LLM, SamplingParams
    from metrics import induction_inputs, sha, canonical

    engine = LLM(
        model=str(model),
        trust_remote_code=False,
        dtype="bfloat16",
        max_model_len=8200,
        max_num_seqs=16,
        max_num_batched_tokens=2048,
        enforce_eager=True,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
    )
    trials = induction_inputs()
    outputs = engine.generate(
        [{"prompt_token_ids": ids} for _, ids, _ in trials],
        SamplingParams(temperature=0, max_tokens=1),
        use_tqdm=False,
    )
    return [
        dict(
            offset=offset,
            prompt=sha(canonical(ids)),
            target=answer,
            prediction=out.outputs[0].token_ids[0],
        )
        for (offset, ids, answer), out in zip(trials, outputs, strict=True)
    ]


def coalesce(config: dict[str, Any], task: str) -> None:
    """Coalesce adjacent eligible intervals in this single-suite runtime view."""
    from weight_decoding.omnimodal_hypernetwork import AtomProvenance

    for layer in config["provenance"]:
        if not layer:
            continue
        old = [AtomProvenance.deserialize(json.dumps(item)) for item in layer]
        merged: list[Any] = []
        for b in old:
            if (
                merged
                and task in merged[-1].eligible_suites
                and task in b.eligible_suites
            ):
                a = merged.pop()
                if a.stop != b.start:
                    raise ValueError("Gap in address map")
                merged.append(
                    AtomProvenance(
                        a.start,
                        b.stop,
                        a.source_donors + b.source_donors,
                        (task,),
                        tuple(sorted(set(a.source_lineages + b.source_lineages))),
                    )
                )
            else:
                merged.append(b)

        def bits(arr: list[Any]) -> list[int]:
            return [
                k
                for x in arr
                if task in x.eligible_suites
                for k in range(x.start, x.stop)
            ]

        if bits(old) != bits(merged):
            raise ValueError("Mask changed during coalescing")
        layer[:] = [json.loads(b.serialize()) for b in merged]


def run(name: str, task: str) -> None:
    if version("vllm") != "0.10.1.1":
        raise ValueError("Engine drift")
    model = ROOT / "models" / name
    receipt = read(model / "print.json")
    for key, value in receipt["sha256"].items():
        if digest(model / key) != value:
            raise ValueError("Checkpoint drift")
    out = Path.cwd()
    record = dict(
        arm=name,
        task=task,
        directory=str(out),
        checkpoint=receipt["sha256"]["model.safetensors"],
        vllm=version("vllm"),
        image=os.environ["MODAL_IMAGE_ID"],
        packages=digest(Path("/opt/study/packages.txt")),
    )
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        os.chdir(work)
        config = read(model / "config.json")
        if config.get("provenance") and task not in {"induction", "retention"}:
            if task == "gsm8k":
                raise ValueError("No eligible donor")
            scoped = work / "scoped"
            scoped.mkdir()
            for fname in receipt["sha256"]:
                if fname != "config.json":
                    (scoped / fname).symlink_to(model / fname)
            config["active_suite"] = task
            coalesce(config, task)
            record["coalesced"] = True
            (scoped / "config.json").write_text(json.dumps(config, sort_keys=True))
            record.update(
                active_suite=task, config_sha256=digest(scoped / "config.json")
            )
            model = scoped
        if task == "induction":
            record["trials"] = induction(model)
        elif task == "retention":
            record["witnesses"] = retention(model)
        else:
            setup(work)
            benchmark(task, model, work, record)
        os.chdir(out)
    (out / "receipt.json").write_text(
        json.dumps(record, sort_keys=True, allow_nan=False)
    )
    print("saved", name, task, record.get("scores", "retention"))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
