"""Teacher forcing with a fixed context boundary and no continuation special IDs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .rosetta_probes import Probe, RosettaProbeBank


def score_sequences(
    model: Any, tokenizer: Any, probes: Sequence[Probe], batch_size: int = 4
) -> Any:
    import torch

    rows = []
    for probe in probes:
        prefix = tokenizer.encode(probe.prompt, add_special_tokens=False)
        if tokenizer.bos_token_id is not None:
            prefix = [tokenizer.bos_token_id, *prefix]
        for text in probe.choices:
            # Context-sensitive tokenizers may merge the space across the boundary.
            full = tokenizer.encode(probe.prompt + text, add_special_tokens=False)
            if tokenizer.bos_token_id is not None:
                full = [tokenizer.bos_token_id, *full]
            if full[: len(prefix)] != prefix or len(full) <= len(prefix):
                raise ValueError("Unstable continuation boundary")
            rows.append((full, len(prefix), max(1, len(text.encode("utf-8")))))
    losses = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            width = max(len(row[0]) for row in batch)
            ids = torch.zeros((len(batch), width), dtype=torch.long)
            mask = torch.zeros_like(ids)
            labels = torch.full_like(ids, -100)
            for j, (seq, context, _) in enumerate(batch):
                ids[j, : len(seq)] = torch.tensor(seq)
                mask[j, : len(seq)] = 1
                labels[j, context : len(seq)] = ids[j, context : len(seq)]
            logits = model(
                ids.to(model.device),
                attention_mask=mask.to(model.device),
                use_cache=False,
            ).logits
            labels = labels[:, 1:].to(logits.device)
            active = labels != -100
            nll = torch.nn.functional.cross_entropy(
                logits[:, :-1][active].float(), labels[active], reduction="none"
            )
            sums = torch.zeros_like(labels, dtype=torch.float32)
            sums[active] = nll
            lengths = sums.new_tensor([r[2] for r in batch])
            losses.append((sums.sum(1) / lengths).cpu())
            del logits
    result = torch.cat(losses).reshape(-1, 4)
    if not result.isfinite().all():
        raise ValueError("Nonfinite continuation losses")
    return result


def probe_response(model: Any, tokenizer: Any) -> dict[str, Any]:
    bank = RosettaProbeBank()
    scores = score_sequences(model, tokenizer, bank.diagnostics)
    return {"bank": bank.version, "byte_nll": scores.tolist()}


def main() -> None:
    import argparse
    import json
    from pathlib import Path

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer_factory: Any = AutoTokenizer
    model_factory: Any = AutoModelForCausalLM

    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("--output", type=Path, default=Path("response.json"))
    args = parser.parse_args()
    tokenizer = tokenizer_factory.from_pretrained(
        args.repo, trust_remote_code=False, token=False
    )
    model = model_factory.from_pretrained(
        args.repo,
        trust_remote_code=False,
        use_safetensors=True,
        token=False,
        device_map="auto",
        torch_dtype="auto",
    ).eval()
    result = probe_response(model, tokenizer)
    args.output.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
