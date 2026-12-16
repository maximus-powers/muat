"""Token-id normalization and the shared-tokenizer check (stdlib only)."""

from __future__ import annotations

from collections import UserDict

from llm_weight_decoding import tokens


class BatchEncoding(UserDict):
    """Stand-in for `transformers.BatchEncoding` (a `UserDict` mapping)."""

    def __getattr__(self, name: str):
        if name == "data":
            raise AttributeError(name)
        try:
            return self.data[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class FakeTokenizer:
    """Character-level tokenizer; `shift` remaps ids to simulate a mismatch."""

    def __init__(self, shift: int = 0, delimiter_shift: int = 0,
                 mapping_template: bool = True) -> None:
        self.shift = shift
        self.delimiter_shift = delimiter_shift
        self.mapping_template = mapping_template
        self.vocab = {chr(c): c + shift for c in range(0x20000)}
        self.vocab["<|im_start|>"] = 151644 + delimiter_shift
        self.vocab["<|im_end|>"] = 151645 + delimiter_shift
        self.inverse = {v: k for k, v in self.vocab.items()}

    def __call__(self, text: str, add_special_tokens: bool = False):
        return BatchEncoding({"input_ids": [self.vocab.get(c, 0) for c in text],
                              "attention_mask": [1] * len(text)})

    def get_vocab(self) -> dict[str, int]:
        return dict(self.vocab)

    def convert_ids_to_tokens(self, ids):
        return [self.inverse[i] for i in ids]

    def convert_tokens_to_ids(self, token: str):
        return self.vocab.get(token)

    def apply_chat_template(self, messages, **kwargs):
        ids = [self.vocab["<|im_start|>"]]
        ids += self(messages[0]["content"])["input_ids"] + [self.vocab["<|im_end|>"]]
        if self.mapping_template:  # what transformers 5.x returns
            return BatchEncoding({"input_ids": ids, "attention_mask": [1] * len(ids)})
        return ids


def test_normalize_token_ids_unwraps_every_shape() -> None:
    enc = BatchEncoding({"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]})
    assert tokens.normalize_token_ids(enc) == [1, 2, 3]
    assert tokens.normalize_token_ids({"input_ids": [[4, 5]]}) == [4, 5]
    assert tokens.normalize_token_ids([[6, 7]]) == [6, 7]
    assert tokens.normalize_token_ids((8, 9)) == [8, 9]
    for bad in ([], {"attention_mask": [1]}, ["input_ids", "attention_mask"],
                [[1, 2], [3, 4]], [True, False]):
        try:
            tokens.normalize_token_ids(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {bad!r}")


def test_chat_token_ids_from_mapping_template() -> None:
    tok = FakeTokenizer()
    ids = tokens.chat_token_ids(tok, [{"role": "user", "content": "hi"}])
    assert ids == [151644, ord("h"), ord("i"), 151645]
    plain = FakeTokenizer(mapping_template=False)
    assert tokens.chat_token_ids(plain, [{"role": "user", "content": "hi"}]) == ids


def test_tokenizer_compatibility_accepts_identical_maps() -> None:
    rep = tokens.tokenizer_compatibility(FakeTokenizer(), FakeTokenizer())
    assert rep["compatible"] and rep["n_base_tokens_checked"] > 100


def test_tokenizer_compatibility_rejects_shifted_maps() -> None:
    base = FakeTokenizer()
    assert not tokens.tokenizer_compatibility(base, FakeTokenizer(shift=1))[
        "compatible"]
    rep = tokens.tokenizer_compatibility(base, FakeTokenizer(delimiter_shift=5))
    assert not rep["compatible"]
    assert any(e.startswith("delimiter:") for e in rep["examples"])
