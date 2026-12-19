"""Replace 16 channels in the first residual update and measure conditional log scores."""

from __future__ import annotations
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any
from concurrent.futures import ThreadPoolExecutor
import requests
import torch
import transformers as tr
from PIL import Image
from safetensors.torch import load_file
from huggingface_hub import snapshot_download
from metrics import SEEDS, ARMS, Row, sha, pack
from prepare import BASE, ROOT, require, write
from probe import get_file, coords, projected

RETENTION = (
    "The tide receded and exposed a narrow strip of damp sand.",
    "A ledger contains one entry for each shipment received.",
    "The hiker folded the map before crossing the stream.",
    "At the signal, both clocks began counting seconds.",
    "At the mill the grain is ground into flour.",
    "The library returned the manuscript to the collection.",
    "Small droplets condensed on the cold window overnight.",
    "The lift stopped on the fourth floor.",
    "The loom weaves threads together to make cloth.",
    "Each cabin contained a desk and a lamp.",
    "The last train arrived a few minutes before midnight.",
    "A sparrow carried a dry twig back to its nest.",
)


def upstream(suite: str) -> tuple[list[Row], str]:
    import pyarrow.parquet as pq

    panel = json.loads((BASE / "prompts.json").read_text())[suite]
    repo, rev, file, _ = panel["source"]
    r = requests.get(
        f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{file}", timeout=120
    )
    if r.status_code != 200:
        raise ValueError("Cannot load upstream validation")
    table = pq.read_table(io.BytesIO(r.content))
    stop = 70 if suite == "mmlu_pro" else 35
    ids = [i for i in range(stop) if i not in panel["ids"]]
    rows = []
    for i in ids:
        row = table.slice(i, 1).to_pylist()[0]
        if suite == "mmlu_pro":
            text = (
                row["question"]
                + "\n"
                + "\n".join(
                    f"{chr(65 + j)}. {option}"
                    for j, option in enumerate(row["options"])
                )
                + "\nAnswer:"
            )
            rows.append(
                dict(
                    index=i,
                    text=text,
                    answer=row["answer"],
                    image=None,
                    choices=len(row["options"]),
                )
            )
        else:
            rows.append(
                dict(
                    index=i,
                    text=row["query"],
                    answer=row["label"][0],
                    image=Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB"),
                    choices=0,
                )
            )
    return rows, hashlib.sha256(r.content).hexdigest()


def evaluate(index: int) -> None:
    require(index in (35, 48))
    visual = index == 35
    suite = "chartqa" if visual else "mmlu_pro"
    rows, source = upstream(suite)
    jobs = json.loads((ROOT / "jobs.json").read_text())
    job = jobs[index]
    pin = json.loads(
        (BASE.parent / "pins" / (job["repo"].replace("/", "__") + ".json")).read_text()
    )
    require(pin["revision"] == job["revision"] and job["split"] == "fit")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        snapshot_download(
            pin["repo"],
            revision=pin["revision"],
            local_dir=path,
            allow_patterns=["*.json", "*.txt", "*.jinja"],
        )
        with ThreadPoolExecutor(3) as executor:
            list(executor.map(lambda n: get_file(pin, n, path), pin["files"]))
        if visual:
            proc = tr.AutoProcessor.from_pretrained(path)
            tok = proc.tokenizer
            model = (
                tr.Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    path, dtype=torch.bfloat16
                )
                .eval()
                .cuda()
            )
            block = model.model.language_model.layers[0]
        else:
            tok = tr.AutoTokenizer.from_pretrained(path)
            model = (
                tr.AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
                .eval()
                .cuda()
            )
            block = model.model.layers[0]
        edits = {}
        for a, name in enumerate(ARMS):
            seeds = SEEDS if a < 6 else SEEDS[:1]
            edits[name] = (
                torch.stack(
                    [
                        load_file(str(ROOT / "results" / f"{a}-{s}.safetensors"))[
                            f"edit{index}"
                        ]
                        for s in seeds
                    ]
                )
                .mean(0)
                .cuda()
            )
        current = "native"

        def replace(mod: Any, args: Any, out: Any) -> Any:
            if current == "native":
                return out
            old = out[0] if isinstance(out, tuple) else out
            x = args[0]
            y = old.clone()
            ids = coords(x.size(-1), 16)
            scale = (old - x).float().square().mean(-1, keepdim=True).sqrt()
            update = (
                0.0
                if current == "ablated"
                else (projected(x, 64) @ edits[current]) * scale
            )
            y[..., ids] = (x[..., ids] + update).to(y)
            return (y, *out[1:]) if isinstance(out, tuple) else y

        hook = block.register_forward_hook(replace)
        cases = []
        for i, text in enumerate(RETENTION):
            first, last = text.rsplit(" ", 1)
            rows.append(
                dict(
                    index=i,
                    text=first,
                    answer=" " + last,
                    image=None,
                    choices=0,
                    retention=True,
                )
            )
        for row in rows:
            retention = row.get("retention", False)
            if visual and not retention:
                prompt = proc.apply_chat_template(
                    [
                        dict(
                            role="user",
                            content=[
                                dict(type="image"),
                                dict(type="text", text=row["text"]),
                            ],
                        )
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                enc = proc(text=[prompt], images=[row["image"]], return_tensors="pt")
            else:
                enc = tok(row["text"], return_tensors="pt")
            inputs = {k: v.cuda() for k, v in enc.items() if k != "token_type_ids"}
            answer = tok.encode(row["answer"], add_special_tokens=False)
            require(len(answer) > 0)
            labels = torch.tensor(answer, device="cuda")
            inputs["input_ids"] = torch.cat([inputs["input_ids"], labels[None]], 1)
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
            scores = {}
            for current in ["native", "ablated", *ARMS]:
                model.model.rope_deltas = None
                pred = (
                    model(**inputs, logits_to_keep=len(answer) + 1, use_cache=False)
                    .logits[0, :-1]
                    .float()
                )
                logp = pred.log_softmax(-1).gather(1, labels[:, None]).mean()
                if row["choices"]:
                    choices = [
                        tok.encode(chr(65 + j), add_special_tokens=False)[0]
                        for j in range(row["choices"])
                    ]
                    correct = choices[int(pred[0, choices].argmax())] == answer[0]
                else:
                    correct = bool((pred.argmax(1) == labels).all())
                scores[current] = [float(logp), correct]
            cases.append(
                dict(
                    index=row["index"],
                    retention=retention,
                    identity=sha(pack([row["text"], row["answer"]])),
                    tokens=len(answer),
                    scores=scores,
                )
            )
        hook.remove()
    write(
        ROOT / "results" / f"behavior-{index}.json",
        dict(
            repo=job["repo"],
            revision=job["revision"],
            suite=suite,
            source=source,
            cases=cases,
        ),
    )
    print(suite, len(cases))


if __name__ == "__main__":
    with torch.inference_mode():
        evaluate(int(sys.argv[1]))
