"""Matched text frames, native log scores and raw ID controls."""

import math
from typing import Any

from healing import Codec, Tokens, clr, healed
from snapshots import snapshot


def tokenizer(repo: str, sha: str) -> Any:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(snapshot(sha)), local_files_only=True, trust_remote_code=False
    )
    tok.name_or_path = repo
    return tok


def panel(reserved: bool) -> list[tuple[str, str, list[str]]]:
    if reserved:
        return [
            (
                "Which item measures pressure?",
                "Name a pressure instrument.",
                ["barometer", "barcode", "barrier", "barley"],
            ),
            (
                "Which word describes a rock?",
                "Identify the geological term.",
                ["granite", "grand", "grant", "graph"],
            ),
            (
                "Which gas is inert?",
                "Identify a noble gas.",
                ["neon", "network", "nerve", "nest"],
            ),
            (
                "Name an electrical unit.",
                "Which word is a unit of electricity?",
                ["ampere", "ample", "amplify", "amber"],
            ),
            (
                "Which item is an optical device?",
                "Identify an optical instrument.",
                ["telescope", "telegram", "telephone", "temperature"],
            ),
            (
                "What is a kind of cloud?",
                "Find a cloud type.",
                ["cirrus", "circle", "circuit", "circus"],
            ),
        ]
    return [
        (
            "Which word means a green living thing?",
            "Identify a green living organism.",
            ["plant", "planet", "plane", "plateau"],
        ),
        (
            "Name a fruit with a red skin.",
            "Which option is a red fruit?",
            ["apple", "appeal", "apply", "approve"],
        ),
        (
            "Name an animal that barks.",
            "Which one is a barking pet?",
            ["dog", "door", "doll", "dot"],
        ),
        (
            "What color is a clear summer sky?",
            "Name the color of a clear sky.",
            ["blue", "black", "blood", "bloom"],
        ),
        (
            "Which item can you read?",
            "Identify a readable object.",
            ["book", "boot", "boom", "boost"],
        ),
        (
            "Name a body of flowing water.",
            "Which is a flowing body of water?",
            ["river", "rival", "ribbon", "ride"],
        ),
    ]


def plan(tok: Any, reserved: bool) -> tuple[list[Tokens], list[Any]]:
    codec = Codec(
        lambda s: tuple(tok.encode(s, add_special_tokens=False)),
        lambda t: str(tok.decode(list(t), clean_up_tokenization_spaces=False)),
    )
    paths: dict[Tokens, int] = {}
    tasks = []
    for first, second, words in panel(reserved):
        for chat in (False, True):
            for question in (first, second):
                root = (
                    f"User: {question}\nAssistant:"
                    if chat
                    else f"Question: {question}\nAnswer:"
                ) + " The correct word is"
                for suffix in ("", " " + words[0][:2]):
                    prompt = root + suffix
                    group = []
                    for word in words:
                        a, b, start = codec.prefix(prompt, root + " " + word)
                        if not start:
                            raise ValueError("no clean prefix")
                        paths.setdefault(a, len(paths))
                        paths.setdefault(b, len(paths))
                        group.append((a, b, start, word))
                    tasks.append(group)
    return list(paths), tasks


def batched(
    model: Any, paths: list[Tokens]
) -> tuple[dict[Tokens, list[float]], dict[Tokens, dict[str, float]]]:
    import torch

    scores = {}
    raw = {}
    for offset in range(0, len(paths), 12):
        batch = paths[offset : offset + 12]
        width = max(map(len, batch))
        ids = torch.tensor([p + (0,) * (width - len(p)) for p in batch], device="cuda")
        hidden = model.base_model(input_ids=ids, use_cache=False).last_hidden_state
        logits = model.get_output_embeddings()(hidden)
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].float().flatten(0, 1),
            ids[:, 1:].reshape(-1),
            reduction="none",
        )
        logp = (-loss.view(len(batch), -1)).tolist()
        last = logits[torch.arange(len(batch)), [len(p) - 1 for p in batch]].float()
        prob, indices = last.softmax(-1).topk(16)
        for i, p in enumerate(batch):
            scores[p] = [0.0] + logp[i][: len(p) - 1]
            raw[p] = {
                str(idx): v
                for idx, v in zip(indices[i].tolist(), prob[i].tolist(), strict=True)
            }
    return scores, raw


def fingerprints(
    model: Any, paths: list[Tokens], tasks: list[Any], controls: bool
) -> dict[str, Any]:
    from behavioral_fingerprinting import nats_per_byte

    logp, raw = batched(model, paths)

    def score(path: Tokens, start: int) -> float:
        return math.fsum(logp[path][start:])

    rows: list[dict[str, Any]] = []
    for group in tasks:
        logs = [healed(a, b, i, score) for a, b, i, _ in group]
        row: dict[str, Any] = {"healed": clr(logs)}
        if controls:
            row.update(
                naive=clr([score(b, len(a)) for a, b, _, _ in group]),
                raw=raw[group[0][0]],
                backtrack=[len(a) - i for a, _, i, _ in group],
                merges=sum(a != b[: len(a)] for a, b, _, _ in group),
                nats_per_byte=[
                    nats_per_byte([-v], word[2:] if len(rows) % 2 else " " + word)
                    for v, (_a, _b, _i, word) in zip(logs, group, strict=True)
                ],
            )
        rows.append(row)
    return {"rows": rows}
