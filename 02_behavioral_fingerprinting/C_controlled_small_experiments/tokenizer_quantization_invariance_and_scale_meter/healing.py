"""Canonical token paths and a finite, exactly enumerable UTF-8 experiment."""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Tokens = tuple[int, ...]


@dataclass(frozen=True)
class Codec:
    encode: Callable[[str], Tokens]
    decode: Callable[[Tokens], str]

    def checked(self, text: str) -> Tokens:
        ids = self.encode(text)
        if self.decode(ids).encode() != text.encode():
            raise ValueError("non-lossless tokenizer")
        return ids

    def prefix(self, prompt: str, full: str) -> tuple[Tokens, Tokens, int]:
        if not full.startswith(prompt):
            raise ValueError("invalid split")
        a, b = self.checked(prompt), self.checked(full)
        # Back up to a character boundary, then verify token identity on both paths.
        for i in range(len(a), 0, -1):
            if a[:i] != b[:i]:
                continue
            clean = self.decode(a[:i])
            if (
                prompt.startswith(clean)
                and len(prompt.encode()) - len(clean.encode()) >= 16
                and self.encode(clean) == a[:i]
            ):
                return a, b, i
        if a[:1] != b[:1]:
            raise ValueError("a common BOS is required")
        return a, b, 0


def healed(
    a: Tokens, b: Tokens, start: int, score: Callable[[Tokens, int], float]
) -> float:
    if a[:start] != b[:start]:
        raise ValueError("unshared prefix")
    return score(b, start) - score(a, start)


def clr(logs: list[float]) -> list[float]:
    center = math.fsum(logs) / len(logs)
    return [v - center for v in logs]


def planted(kind: str) -> Codec:
    from tokenizers import Tokenizer, models

    chars = sorted(set("A botany notebook from the café records planet plants planes"))
    if kind == "BPE":
        pairs = [
            ("p", "l"),
            ("pl", "a"),
            ("pla", "n"),
            ("plan", "e"),
            ("plane", "t"),
            ("plan", "t"),
            ("plant", "s"),
            ("plane", "s"),
        ]
        vocab = {w: i for i, w in enumerate(chars + [x + y for x, y in pairs])}
        tok = Tokenizer(models.BPE(vocab, pairs))
    else:
        vocab_sp = [(w, -10.0) for w in reversed(chars)] + [
            (w, -1.0) for w in ["pl", "pla", "net", "nts", "nes", "café", "botany"]
        ]
        tok = Tokenizer(models.Unigram(vocab_sp))
    return Codec(
        lambda s: tuple(tok.encode(s).ids),
        lambda t: "".join(tok.id_to_token(i) for i in t),
    )


def pilot() -> dict[str, Any]:
    # A finite byte Markov source. After "plan", e:t = 5:2 and after e, t:s = 4:1.
    root = "A botany notebook from the café records "
    mass = {
        root + "p": 1,
        root + "pl": 1,
        root + "planet": 4,
        root + "plants": 2,
        root + "planes": 1,
    }
    rows: list[dict[str, Any]] = []
    for kind in ("BPE", "SentencePiece"):
        codec = planted(kind)
        paths = {codec.checked(text): n for text, n in mass.items()}

        def weight(prefix: Tokens, paths: dict[Tokens, int] = paths) -> int:
            return sum(n for path, n in paths.items() if path[: len(prefix)] == prefix)

        def score(path: Tokens, start: int) -> float:
            return math.log(weight(path) / weight(path[:start]))

        for cut in (1, 2):
            prompt = root + "pl"[:cut]
            logs, naive, marginal = [], [], []
            for word in ("planet", "plants", "planes"):
                full = root + word
                a, b, i = codec.prefix(prompt, full)
                logs.append(healed(a, b, i, score))
                naive.append(score(b, len(a)))
                # Include supertokens crossing the prompt end in the conditioning event.
                denominator = sum(
                    n
                    for path, n in paths.items()
                    if codec.decode(path).encode().startswith(prompt.encode())
                )
                marginal.append(math.log(weight(b) / denominator))
            anchor = codec.checked(root)
            top = max(
                (path[len(anchor)] for path in paths),
                key=lambda t: weight(anchor + (t,)),
            )
            rows.append(
                {
                    "kind": kind,
                    "cut": cut,
                    "healed": clr(logs),
                    "naive": clr(naive),
                    "marginal": clr(marginal),
                    "top_id": top,
                }
            )
    target = clr([math.log(v) for v in (4, 2, 1)])

    def error(key: str) -> float:
        return round(
            max(
                abs(float(x) - y)
                for row in rows
                for x, y in zip(row[key], target, strict=True)
            ),
            12,
        )

    return {
        "rows": rows,
        "canonical_error": error("healed"),
        "marginal_error": error("marginal"),
        "naive_error": error("naive"),
        "top_ids_differ": rows[0]["top_id"] != rows[-1]["top_id"],
    }


if __name__ == "__main__":
    Path("results/pilot.json").write_text(json.dumps(pilot(), indent=2) + "\n")
