"""CPU replay of the shared encoder from the pilot's cached probe tokens."""

import math

import numpy as np
from safetensors.numpy import load_file


def replay(trunk, tokens):
    state = load_file(trunk)

    def linear(x, prefix):
        return x @ state[prefix + ".weight"].T + state[prefix + ".bias"]

    def norm(x, prefix):
        centered = x - x.mean(-1, keepdims=True)
        scaled = centered / np.sqrt((centered**2).mean(-1, keepdims=True) + 1e-5)
        return scaled * state[prefix + ".weight"] + state[prefix + ".bias"]

    x = linear(tokens, "projection") + state["identity.weight"][: len(tokens)]
    erf = np.vectorize(math.erf, otypes=[np.float32])
    for i in range(2):
        layer = f"trunk.layers.{i}."
        attn = layer + "self_attn."
        qkv = (
            norm(x, layer + "norm1") @ state[attn + "in_proj_weight"].T
            + state[attn + "in_proj_bias"]
        )
        q, k, v = qkv.reshape(len(x), 3, 4, 32).transpose(1, 2, 0, 3)
        scores = (q @ k.transpose(0, 2, 1)) / np.sqrt(32.0)
        probs = np.exp(scores - scores.max(-1, keepdims=True))
        weights = probs / probs.sum(-1, keepdims=True)
        x = x + linear(
            (weights @ v).transpose(1, 0, 2).reshape(len(x), 128), attn + "out_proj"
        )
        h = linear(norm(x, layer + "norm2"), layer + "linear1")
        x = x + linear(0.5 * h * (1 + erf(h / np.sqrt(2.0))), layer + "linear2")
    pooled = norm(x, "trunk.norm").mean(0)
    return pooled * (128**0.5) / np.linalg.norm(pooled)
