"""Local tokenizers and CPU-only probes for the amended extraction."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from behavioral_fingerprinting import multichannel_probes as probes


class Characters:
    bos_token_id = None
    unk_token_id = None
    alphabet = frozenset(map(chr, range(128)))

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [ord(c) for c in text if c in self.alphabet]

    def decode(
        self,
        ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return "".join(map(chr, ids))


def test_restricted_alphabet_and_exact_substitution() -> None:
    tok: Any = Characters()
    tok.alphabet = set("ACDEFGHIKLMNPQRSTVWY")
    meta = probes.preflight(tok, SimpleNamespace(), 128, 128).metadata
    assert meta["prefix_mode"] == "fallback_space_A" and meta["prefix_ids"] == [65]
    assert not any(meta["target_valid"]) and not any(meta["replay_valid"])
    assert "roundtrip_utf8_mismatch" in meta["reasons"]["observation"]
    assert (
        probes.preflight(tok, None, 128, 128, legacy=True).metadata["prefix_mode"]
        == "none"
    )
    tok = Characters()
    tok.decode = lambda ids, **kwargs: "x" * len(ids)
    meta = probes.preflight(tok, None, 128, 128).metadata
    assert meta["length_retention"]["target"] == [1.0] * 32
    assert set(meta["reasons"]["target"]) == {"roundtrip_utf8_mismatch"}


def test_digits_position_and_unk() -> None:
    tok: Any = Characters()
    tok.encode = lambda text, **kwargs: [] if text.isdigit() else list(text.encode())
    meta = probes.preflight(tok, None, 128, 128).metadata
    assert not any(meta["replay_valid"]) and all(meta["greedy_valid"])
    assert all(meta["fixed_valid"]) and meta["relational_valid"]
    tok = Characters()
    tok.unk_token_id = ord(" ")
    meta = probes.preflight(tok, None, 128, 128).metadata
    assert set(meta["reasons"]["target"]) == {"contains_unk_token"}
    assert min(meta["unk_fraction"]["target"]) > 0
    cfg = SimpleNamespace(
        max_position_embeddings=None, n_positions=10**12, seq_length=8
    )
    assert probes.max_positions(cfg) == 8
    assert not any(
        probes.preflight(Characters(), cfg, 128, 128).metadata["target_valid"]
    )
    assert not any(
        probes.preflight(Characters(), None, 128, 1).metadata["target_valid"]
    )


@pytest.mark.parametrize("kind", ["metaspace", "bytelevel", "wordpiece"])
def test_fast_tokenizer_roundtrip(kind: str) -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    if kind == "metaspace":
        backend.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme="always")
        backend.decoder = decoders.Metaspace(prepend_scheme="always")
    elif kind == "bytelevel":
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
    else:
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        backend.decoder = decoders.WordPiece(cleanup=False)
    from tokenizers.trainers import WordPieceTrainer

    trainer: Callable[..., WordPieceTrainer] = WordPieceTrainer
    text = "Hello world"
    backend.train_from_iterator(
        [text] * 3, trainer(special_tokens=["[UNK]"], show_progress=False)
    )
    factory: Any = PreTrainedTokenizerFast
    tok = factory(tokenizer_object=backend, unk_token="[UNK]")
    ids = tok.encode(text, add_special_tokens=False)
    assert (
        tok.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ).encode()
        == text.encode()
    )


class Padded:
    training = False
    device = "cpu"
    config = SimpleNamespace(model_type="fixture", hidden_size=2)
    bad = False

    def get_input_embeddings(self) -> SimpleNamespace:
        return SimpleNamespace(num_embeddings=128)

    def get_output_embeddings(self) -> SimpleNamespace:
        return SimpleNamespace(out_features=129)

    def __call__(self, input_ids: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
        assert input_ids.max() < 128
        logits = torch.zeros((*input_ids.shape, 129), device="cpu")
        logits[..., 128] = float("nan") if self.bad else 1
        states = torch.ones((*input_ids.shape, 2), device="cpu")
        return SimpleNamespace(logits=logits, hidden_states=[states] * 5)


def test_padded_argmax_never_changes_targets() -> None:
    model = Padded()
    meta: dict[str, Any] = {}
    data = probes.extract(model, Characters(), metadata=meta)
    assert not data["greedy_valid"].any() and not data["greedy"].any()
    assert set(meta["reasons"]["greedy"]) == {"padded_lm_head_argmax_oob"}
    assert all(
        data[name + "_valid"].all()
        for name in ("target", "fixed", "replay", "observation", "relational")
    )
    np.testing.assert_array_equal(data["target_valid"], meta["target_valid"])
    model.bad = True
    with pytest.raises(ValueError, match="Nonfinite"):
        probes.trajectory(model, [1])
