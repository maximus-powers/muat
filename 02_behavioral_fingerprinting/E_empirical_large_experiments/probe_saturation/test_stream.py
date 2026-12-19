import numpy as np
import pytest
import torch
from prompts import bank
from safetensors.torch import save_file
from stream import (
    TRANSFER,
    Unsupported,
    charge,
    check_choices,
    store_npz,
    tensor_digest,
)


def test_roundtrip_and_tensor_dedup(tmp_path):
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    weights = {"x": torch.arange(8).bfloat16(), "y": torch.ones(3)}
    save_file(weights, a, metadata={"author": "one"})
    save_file(weights, b, metadata={"author": "two"})
    assert a.read_bytes() != b.read_bytes()
    assert tensor_digest(a) == tensor_digest(b)
    assert tensor_digest(a)[1] == 11
    weights["y"][0] = 3
    save_file(weights, b)
    assert tensor_digest(a) != tensor_digest(b)
    x = np.arange(768 * 4, dtype=np.float32).reshape(-1, 4)
    d = tmp_path / "score.npz"
    store_npz(d, x)
    with np.load(d, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["byte_nll"], x)


def test_transfer_ceiling_and_unusable_tokenizer():
    assert charge(TRANSFER - 123, 123) == TRANSFER
    with pytest.raises(ValueError):
        charge(TRANSFER - 122, 123)

    class Bad:
        def encode(self, text, add_special_tokens):
            return [1, 2, 3]

    with pytest.raises(Unsupported):
        check_choices(Bad(), bank())


def test_local_fp32_scorer_on_synthetic_fixture(tmp_path):
    import pytest

    if not torch.backends.mps.is_available():
        pytest.skip("Metal required")
    from behavioral_fingerprinting.rosetta_probes import Probe
    from stream import score
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    tokenizer = Tokenizer(
        models.WordLevel(
            vocab={"[UNK]": 0, "Q": 1, ":": 2, "A": 3, "B": 4, "C": 5, "D": 6},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    wrapped = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]")
    wrapped.save_pretrained(tmp_path)
    model = GPT2LMHeadModel(
        GPT2Config(
            n_layer=1,
            n_head=1,
            n_embd=8,
            n_positions=16,
            vocab_size=7,
            bos_token_id=None,
            eos_token_id=None,
        )
    )
    model.save_pretrained(tmp_path, safe_serialization=True)
    del model
    fake = Probe(1, "fixture", "Q:", (" A", " B", " C", " D"), 0)
    values, device = score(tmp_path, [fake] * 768)
    assert values.shape == (768, 4) and np.isfinite(values).all()
    assert values.dtype == np.float32 and device.startswith(("mps", "cpu"))
