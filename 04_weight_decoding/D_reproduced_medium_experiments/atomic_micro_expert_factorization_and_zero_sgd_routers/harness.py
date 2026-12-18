"""Native chat inference with upstream prompts, decisions and item outcomes."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import lm_eval
from behavioral_algebra.pareto import evaluate_natural_stop_rollouts
from evalplus.provider.utility import EOS, make_raw_chat_prompt
from evalplus.sanitize import sanitize
from lighteval.models.model_output import ModelResponse
from lighteval.tasks.tasks.gsm8k import gsm8k
from lighteval.tasks.tasks.math_500 import math_500
from lm_eval import utils
from lm_eval.api.task import ConfigurableTask
from lm_eval.tasks.ifeval.utils import process_results
from vllm import LLM, SamplingParams

from loader import load_tokenizer

ROOT = Path("/cache/stage1")
DATA = ROOT / "data"


def read(file: Path) -> Any:
    return json.loads(file.read_text())


def engine(path: Path, *, small_batch: bool = False) -> Any:
    from controls import locate
    from metadata import check

    check(path, locate(0))
    wide = small_batch or read(path / "config.json").get("num_experts", 0) >= 1024
    extra: dict[str, Any] = {}
    if wide:
        if version("vllm") != "0.21.0":
            raise ValueError("Use the large dictionary image for this checkpoint")
        # vLLM 0.21.0 uses its sparse-token kernel at M * top_k * 4 <= E.
        # The older padded sorting kernel cannot handle 1,032 slots.
        extra.update(max_num_batched_tokens=32, enable_chunked_prefill=True)
    return LLM(
        model=str(path),
        trust_remote_code=False,
        dtype="bfloat16",
        max_model_len=4096,
        seed=43,
        enforce_eager=True,
        disable_log_stats=True,
        max_num_seqs=32 if wide else 96,
        gpu_memory_utilization=0.87,
        generation_config="vllm",
        enable_prefix_caching=False,
        **extra,
    )


def generate(
    llm: Any, texts: list[str], cap: int, stop: list[str] | None = None
) -> list[Any]:
    outputs = llm.generate(
        texts, SamplingParams(temperature=0, max_tokens=cap, stop=stop), use_tqdm=False
    )
    return [row.outputs[0] for row in outputs]


def likelihood(llm: Any, ids: list[list[int]], starts: list[int]) -> list[float]:
    outputs = llm.generate(
        [{"prompt_token_ids": line} for line in ids],
        SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1),
        use_tqdm=False,
    )
    return [
        sum(o.prompt_logprobs[j][line[j]].logprob for j in range(start, len(line)))
        for line, start, o in zip(ids, starts, outputs, strict=True)
    ]


def diagnostics(rows: list[Any], predictions: list[Any]) -> dict[str, Any]:
    return dict(
        transcripts=[row.text for row in rows],
        diagnostics=[
            dict(
                completion_sha256=hashlib.sha256(row.text.encode()).hexdigest(),
                generated_tokens=len(row.token_ids),
                finish_reason=row.finish_reason,
                extracted_prediction=prediction,
            )
            for row, prediction in zip(rows, predictions, strict=True)
        ],
    )


def measure(
    llm: Any, tok: Any, suite: str, indices: list[int], held: bool = False
) -> dict[str, Any]:
    def chat(query: str) -> str:
        return str(
            tok.apply_chat_template(
                [{"role": "user", "content": query}],
                tokenize=False,
                add_generation_prompt=True,
            )
        )

    if suite == "guard":
        bank = read(DATA / "banks.json")
        prompts = [chat(r["text"]) for r in bank["held" if held else "cal"]]
        rows = generate(llm, prompts, 256)
        natural = evaluate_natural_stop_rollouts(
            [list(row.token_ids) for row in rows], eos_token_id=tok.eos_token_id
        )
        if held:
            prose = read(DATA / "prose.json")
            reserved = read(Path(__file__).with_name("panels.json"))["retention"]
            passages = [prose[i] for i in reserved["prose_indices"]]
        else:
            passages = [r["text"] for r in bank["prose"]]
        ids = [tok.encode(text, add_special_tokens=False) for text in passages]
        logp = likelihood(llm, ids, [1] * len(ids))
        return dict(
            **asdict(natural),
            **(diagnostics(rows, [None] * len(rows)) if held else {}),
            ppl=math.exp(-sum(logp) / sum(len(t) - 1 for t in ids)),
        )
    data = read(DATA / (suite + ".json"))
    items = [data[i] for i in indices]
    scores: list[int] = []
    details: dict[str, Any] = {}
    if suite in ("math", "gsm8k"):
        task = math_500 if suite == "math" else gsm8k
        docs = [task.prompt_function(row, task.name) for row in items]
        rows = generate(
            llm,
            [chat(doc.query) for doc in docs],
            1536,
            list(task.stop_sequence) or None,
        )
        for doc, completion in zip(docs, rows, strict=True):
            outcome = task.metrics[0].compute_sample(
                doc=doc, model_response=ModelResponse(text=[completion.text])
            )
            scores.append(int(next(iter(outcome.values()))))
            if held and suite == "math":
                # PassAtK scores a temporary Doc, so its extraction is lost.
                # Repeat only its inner extractor on our Doc for the audit.
                metric = task.metrics[0].sample_level_fn
                metric.compute_score(
                    doc=doc,
                    model_response=ModelResponse(
                        text=[metric.preprocess(completion.text)]
                    ),
                )
        details = diagnostics(
            rows,
            [(doc.specific or {}).get("extracted_predictions", []) for doc in docs],
        )
        details["max_new_tokens"] = 1536
    elif suite == "ifeval":
        rows = generate(llm, [chat(row["prompt"]) for row in items], 1280)
        scores = [
            int(process_results(doc, [out.text])["prompt_level_strict_acc"])
            for doc, out in zip(items, rows, strict=True)
        ]
        if held:
            details = diagnostics(rows, [None] * len(rows))
    elif suite == "arc":
        cfg = utils.load_yaml_config(
            str(Path(lm_eval.__file__).parent / "tasks/arc/arc_challenge.yaml")
        )
        cfg.update(
            dataset_path="json",
            dataset_name=None,
            dataset_kwargs=dict(data_files={"test": str(DATA / "arc.json")}),
            training_split=None,
            validation_split=None,
        )
        arc = ConfigurableTask(config=cfg)
        sequences = []
        starts = []
        for item in items:
            prefix = tok.encode(chat(arc.doc_to_text(item)), add_special_tokens=False)
            for choice in arc.doc_to_choice(item):
                sequences.append(
                    prefix
                    + tok.encode(
                        arc.config.target_delimiter + choice, add_special_tokens=False
                    )
                )
                starts.append(len(prefix))
        values = iter(likelihood(llm, sequences, starts))
        choices = []
        for item in items:
            decisions = [(next(values), False) for _ in arc.doc_to_choice(item)]
            scores.append(int(arc.process_results(item, decisions)["acc_norm"]))
            options = arc.doc_to_choice(item)
            chosen = max(
                range(len(options)), key=lambda i: decisions[i][0] / len(options[i])
            )
            choices.append(
                dict(
                    completion_sha256=None,
                    generated_tokens=0,
                    finish_reason="likelihood",
                    extracted_prediction=chosen,
                )
            )
        if held:
            details = dict(diagnostics=choices, transcripts=[])
    elif suite in ("humaneval", "mbpp"):
        prompts = [
            make_raw_chat_prompt(
                doc["prompt"],
                "Please provide a self-contained Python script that solves the following problem in a markdown code block:",
                "Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:",
                tok,
            )
            for doc in items
        ]
        rows = generate(llm, prompts, 768, EOS + ["\n```\n"])
        batch: dict[str, Any] = dict(
            indices=indices,
            samples=[
                dict(
                    task_id=doc["task_id"],
                    solution=sanitize(
                        out.text.replace("\t", "    "), entrypoint=doc["entry_point"]
                    ),
                )
                for doc, out in zip(items, rows, strict=True)
            ],
        )
        if held:
            details = diagnostics(
                rows, [sample["solution"] for sample in batch["samples"]]
            )
        return {**batch, **details}
    else:
        raise ValueError("Unknown suite")
    return dict(indices=indices, scores=scores, **details)


def run(name: str, *, gsm_only: bool = False) -> None:
    path = (
        ROOT / "models" / name
        if name not in ("stock", "stock_32")
        else ROOT / "sources" / read(ROOT / "sources.json")["models"][0]["sha"]
    )
    tok = load_tokenizer(path, trust_remote_code=False)
    llm = engine(path, small_batch=name == "stock_32")
    panels = read(DATA / "panels.json")["panels"]["open"]
    if gsm_only:
        outcome = measure(llm, tok, "gsm8k", panels["gsm8k"])
        Path("/tmp/gsm8k.json").write_text(json.dumps(outcome))
        return
    dest = ROOT / "open" / name
    dest.mkdir(exist_ok=True, parents=True)
    for suite, indices in {"guard": [], **panels}.items():
        folder = ROOT / "v2/open" / name if suite == "gsm8k" else dest
        folder.mkdir(exist_ok=True, parents=True)
        file = folder / (suite + ".json")
        if not file.exists():
            outcome = measure(llm, tok, suite, indices)
            file.write_text(json.dumps(outcome))
            print(
                name,
                suite,
                sum(outcome.get("scores", [])),
                outcome.get("ppl"),
                flush=True,
            )


if __name__ == "__main__":
    run(sys.argv[1], gsm_only=sys.argv[2:] == ["--gsm-only"])
