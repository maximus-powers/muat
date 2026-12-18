"""Check the bound receipt offline and independently compare the source prompts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from score_frozen import RESERVED, digest, read, reserved_plan, verify_screen
from summarize import stock_sanity

STUDY = Path(__file__).resolve().parents[1]
DATA = Path("/cache/stage1/data")


def test_reserved_floors() -> None:
    plan = reserved_plan(STUDY)
    assert plan["counts"] == dict(
        math=64, gsm8k=64, arc=64, ifeval=64, humaneval=36, mbpp=48
    )
    minimum = plan["stock_min_correct"]
    assert minimum == dict(math=22, gsm8k=35, arc=16, ifeval=14, humaneval=12, mbpp=19)
    scores = {
        s: dict(scores=[1] * minimum[s] + [0] * (n - minimum[s]))
        for s, n in RESERVED.items()
    }
    stock_sanity(scores)
    for s in RESERVED:
        scores[s]["scores"][0] = 0
        with pytest.raises(ValueError, match="Stock alarm: " + s):
            stock_sanity(scores)
        scores[s]["scores"][0] = 1


def test_reserved_screen() -> None:
    receipt = read(STUDY / "panels.json")
    hashes = read(STUDY / "dev_freeze_manifest.json")["data_sha256"]
    verify_screen(receipt, hashes)
    for name, row in receipt["reserved_screen"].items():
        semantic = (
            0.85
            if name in ("open", "canaries", "twins", "previous", "retained_code")
            else 0.50
        )
        for key, bad in (
            ("hard_conflicts", 1),
            ("max_tfidf", 0.50),
            ("max_minilm", semantic),
        ):
            saved = row[key]
            row[key] = bad
            with pytest.raises(ValueError, match=name):
                verify_screen(receipt, hashes)
            row[key] = saved


@pytest.mark.skipif(
    not (DATA / "banks.json").is_file(), reason="Requires the pinned prompt banks"
)
def test_reserved_against_every_prompt_bank() -> None:
    from behavioral_fingerprinting.decontamination import _normalize, _syntax
    from sklearn.feature_extraction.text import TfidfVectorizer

    from loader import load_tokenizer
    from sources import SUITES

    receipt = read(STUDY / "panels.json")
    hashes = read(STUDY / "dev_freeze_manifest.json")["data_sha256"]
    for name in (*SUITES, "banks", "canaries"):
        assert digest(DATA / (name + ".json")) == hashes[name + ".json"]
    tokenizers = {
        name: load_tokenizer(m["id"], revision=m["sha"])
        for name, m in zip(
            ("qwen", "minilm"), read(STUDY / "sources.json")["models"][:2], strict=True
        )
    }

    # Compare actual tuples, independently of the builder's hashed signatures.
    def collect(texts: list[str]) -> dict[str, set[Any]]:
        out: dict[str, set[Any]] = {
            k: set() for k in ("exact", "word", "qwen", "minilm", "verbatim", "ast")
        }
        for text in texts:
            t = _normalize(text)
            out["exact"].add(t)
            out["verbatim"].update(t[i : i + 50] for i in range(len(t) - 49))
            out["ast"].update(_syntax(text))
            tokens = {
                k: tok.encode(t, add_special_tokens=False)
                for k, tok in tokenizers.items()
            }
            tokens["word"] = re.findall(r"\w+", t)
            for k, ids in tokens.items():
                out[k].update(tuple(ids[i : i + 8]) for i in range(len(ids) - 7))
        return out

    references = {
        s: [r["text"] for r in rows] for s, rows in read(DATA / "banks.json").items()
    }
    references.update(open=[], canaries=[], twins=[], previous=[])
    original = read(STUDY / "panels_v1.json")["panels"]
    assert original["open"] == receipt["panels"]["open"]
    prose = json.loads((DATA / "prose.json").read_bytes())
    references["prose_reserved"] = [
        prose[i] for i in receipt["retention"]["prose_indices"]
    ]
    assert len(set(references["prose_reserved"]) & set(references["prose_held"])) == 53
    previous = [t for k in ("fit", "select", "cal", "prose") for t in references[k]]
    for k in ("held", "prose_reserved"):
        rows = references[k]
        features = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(rows + previous)
        assert (features[:64] @ features[64:].T).max() < 0.50
        hard = collect(rows)
        for kind, values in collect(previous).items():
            assert hard[kind].isdisjoint(values), (k, kind)
    canaries = read(DATA / "canaries.json")
    reserved: list[str] = []
    for s, (_, _, field) in SUITES.items():
        prompts = [r[field] for r in json.loads((DATA / (s + ".json")).read_bytes())]
        opened, held = (receipt["panels"][part][s] for part in ("open", "held"))
        assert set(held).isdisjoint(opened + [i for i, _, _ in canaries[s]])
        old = original["held"][s]
        if s in ("humaneval", "mbpp"):
            assert held == old
        else:
            assert set(held).isdisjoint(old)
            references["previous"].extend(prompts[i] for i in old)
        references["open"].extend(prompts[i] for i in opened)
        references["canaries"].extend(t for _, t, _ in canaries[s])
        references["twins"].extend(t for _, _, t in canaries[s])
        reserved.extend(prompts[i] for i in held)
    assert len(reserved) == sum(RESERVED.values())
    assert set(references) | {"retained_code"} == set(receipt["reserved_screen"])
    union = reserved + [t for rows in references.values() for t in rows]
    features = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(union)
    n = len(reserved)
    assert (features[:n] @ features[n:].T).max() < 0.50
    assert (features[:256] @ features[256:n].T).max() < 0.50
    new = collect(reserved[:256])
    for kind, values in collect(reserved[256:]).items():
        assert new[kind].isdisjoint(values), kind
    signatures = collect(reserved)
    for bank, texts in references.items():
        assert len(texts) == receipt["reserved_screen"][bank]["prompts"]
        for kind, values in collect(texts).items():
            assert signatures[kind].isdisjoint(values), (bank, kind)


@pytest.mark.parametrize(
    "field,invalid", [("max_tfidf", 0.5), ("max_minilm", 0.5), ("hard_conflicts", 1)]
)
def test_invalid_retention(field: str, invalid: float) -> None:
    receipt = read(STUDY / "panels.json")
    hashes = read(STUDY / "dev_freeze_manifest.json")["data_sha256"]
    for key in ("held", "prose_reserved"):
        record = receipt["retention"]["screen"][key]["prose"]
        original = record[field]
        record[field] = invalid
        with pytest.raises(ValueError, match="Retention conflict"):
            verify_screen(receipt, hashes)
        record[field] = original
