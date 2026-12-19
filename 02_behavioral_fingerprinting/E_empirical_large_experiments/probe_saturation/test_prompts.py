from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from behavioral_fingerprinting.probe_saturation import contrasts
from behavioral_fingerprinting.scoring import score_sequences
from prompts import STEMS, bank, specification


def test_panel_balance_and_disjoint_stems():
    spec = specification()
    assert len({s for v in STEMS.values() for s in v}) == 96
    assert len({p.prompt for p in bank()}) == 768
    target = spec["target"]
    assert len(set(target)) == 256
    assert len({tuple(order) for order in spec["observation_orders"]}) == 5
    for order in spec["observation_orders"]:
        assert len(order) == 512 and sorted(order + target) == list(range(768))
        assert not {i // 8 for i in target} & {i // 8 for i in order}
        for k in [16, 32, 64, 128, 256, 512]:
            assert set(Counter(i // 96 for i in order[:k]).values()) == {k // 8}
            assert max(Counter(i // 8 for i in order[:k]).values()) == max(1, k // 64)
    items = bank()
    for i in range(0, 768, 8):
        assert Counter(p.target for p in items[i : i + 8]) == dict.fromkeys(range(4), 2)


class Bytes:
    bos_token_id = 1

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())


class Stub:
    device = "cpu"

    def __call__(self, ids, **kwargs):
        logits = torch.zeros(*ids.shape, 128)
        logits[..., 65:69] = torch.arange(4)
        return SimpleNamespace(logits=logits)


def test_byte_loss_sign_context_and_prediction():
    p = bank()[0]
    scores = score_sequences(Stub(), Bytes(), [p]).numpy()
    np.testing.assert_allclose(contrasts(scores), [[0.5, 1, 1.5]], atol=1e-6)
    assert (-scores).argmax() == 3
    normalizer = np.log(124 + np.exp(np.arange(4)).sum())
    np.testing.assert_allclose(scores, normalizer - np.arange(4)[None] / 2, atol=1e-6)

    class Unstable(Bytes):
        def encode(self, text, add_special_tokens):
            return list(text.replace(": ", "#").encode())

    with pytest.raises(ValueError, match="boundary"):
        score_sequences(Stub(), Unstable(), [p])
