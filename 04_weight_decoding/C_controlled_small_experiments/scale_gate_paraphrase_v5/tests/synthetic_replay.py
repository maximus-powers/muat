"""Compare cached and ordinary full omission fits on tiny random CPU models."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime

runtime.initialize()

import torch
from covariance import calibrations
from measure import score
from models import LM
from routing import SubjectPanel, targets
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
)

from design import PREFIXES
from dev_inputs import Association
from replay import cached_prefix


@torch.no_grad()
def check(neox: bool):
    common = {
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_hidden_layers": 4,
        "intermediate_size": 48,
        "vocab_size": 32,
    }
    model = (
        GPTNeoXForCausalLM(GPTNeoXConfig(**common))
        if neox
        else LlamaForCausalLM(LlamaConfig(**common, num_key_value_heads=4))
    )
    lm = LM.__new__(LM)
    lm.model = model.eval().requires_grad_(False)
    lm.trunk = model.base_model
    lm.head = model.get_output_embeddings()
    lm.norm = lm.trunk.final_layer_norm if neox else lm.trunk.norm
    lm.layers = [
        block.mlp.dense_4h_to_h if neox else block.mlp.down_proj
        for block in lm.trunk.layers
    ]
    tokens = ["unk", "ItemA", "ItemB", "ItemC", "color", "is", "one", "two", "three"]
    lm.tok = Tokenizer(WordLevel({t: i for i, t in enumerate(tokens)}, unk_token="unk"))
    lm.tok.pre_tokenizer = Whitespace()
    rows = [
        Association(s, " " + y) for s, y in zip(tokens[1:4], tokens[-3:], strict=True)
    ]
    panel = SubjectPanel(
        lm, rows, {"prefixes": PREFIXES}, ["a b c", "d e f"], ["X", "Y"]
    )
    metrics = calibrations(
        {i: torch.eye(48, dtype=torch.double) for i in (1, 2)},
        panel.keys,
        {"ridge": 0.01},
        0.1,
    )

    def evaluate():
        return score(panel, metrics, targets(panel, 1, runtime.prior.BOUNDED, 1.0))

    ordinary = evaluate()
    with cached_prefix(panel, 1):
        assert evaluate() == ordinary
    assert "hidden" not in vars(lm) and "fit_subject" not in vars(panel)
    assert len(ordinary["relative_steps"]) == 4 and ordinary["cross"]["n"] == 6


if __name__ == "__main__":
    check(True)
    check(False)
