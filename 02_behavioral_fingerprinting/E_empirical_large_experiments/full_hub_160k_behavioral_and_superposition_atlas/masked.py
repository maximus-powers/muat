"""Conditional pseudo-likelihood audit for encoders with a pretrained mask head."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch
import transformers as tr

from catalog import ROOT
from headers import digest
from live import DTYPE, diagnostics, snapshot


@torch.inference_mode()
def measure(name: str) -> None:
    key = name.replace("/", "__")
    row = json.loads((ROOT / "pins" / (key + ".json")).read_text())
    if row["group"] != 5:
        raise ValueError("encoder required")
    suites, texts = diagnostics()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        snapshot(row, path)
        tokenizer = tr.AutoTokenizer.from_pretrained(path, trust_remote_code=False)
        model, info = tr.AutoModelForMaskedLM.from_pretrained(
            path,
            trust_remote_code=False,
            local_files_only=True,
            weights_only=True,
            output_loading_info=True,
            dtype=DTYPE,
        )
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError("untrained mask head")
        model = model.eval().cuda()
        scores = []
        for text in texts:
            ids = (
                tokenizer(text, return_tensors="pt", max_length=128, truncation=True)
                .input_ids[0]
                .cuda()
            )
            pos = torch.arange(1, len(ids) - 1, device="cuda")
            if not len(pos):
                raise ValueError("empty audit")
            parts = []
            for loc in torch.split(pos, 8):
                batch = ids.repeat(len(loc), 1)
                batch[torch.arange(len(loc)), loc] = tokenizer.mask_token_id
                logits = model(
                    input_ids=batch, attention_mask=torch.ones_like(batch)
                ).logits
                values = logits[torch.arange(len(loc)), loc].float().log_softmax(-1)
                parts.extend(values.gather(1, ids[loc, None]).flatten().tolist())
            scores.append(parts)
    audit = dict(
        repo=name,
        revision=row["revision"],
        register=digest(json.loads((ROOT / "prompts.json").read_text())),
        method="masked_pseudolikelihood",
        pairs={s: scores[i * 4 : i * 4 + 2] for i, s in enumerate(suites)},
    )
    out = ROOT / "masked"
    out.mkdir(exist_ok=True)
    with (out / (key + ".json")).open("x") as f:
        json.dump(audit, f, sort_keys=True, allow_nan=False)
    print(name, len(suites))


if __name__ == "__main__":
    measure(sys.argv[1])
