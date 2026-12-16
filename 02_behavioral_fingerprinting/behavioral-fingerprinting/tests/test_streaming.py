from typing import Any

import pytest
import torch

from behavioral_fingerprinting import (
    ProbePyramidSpec,
    StreamingProbeAccumulator,
    score_tree,
)


def test_moments() -> None:
    torch.manual_seed(317)
    x = torch.randn(8192, 24, dtype=torch.float64)
    y = torch.randn(8192, 7, dtype=x.dtype)
    a = StreamingProbeAccumulator(24, 7, sketch=24)
    start = 0
    i = 0
    while start < len(x):
        end = start + (17, 113, 509, 3, 256)[i % 5]
        a.update(x[start:end], y[start:end])
        a.update_anchor(x[start:end])
        start = end
        i += 1
    assert a.count == 8192
    assert a.gram is not None and a.anchor is not None
    for got, want in [
        (a.mean, x.mean(0)),
        (a.z, x.T @ (x @ a.omega)),
        (a.spectrum(6)[0], torch.linalg.svdvals(x)[:6]),
        (a.gram, x.T @ x),
        (a.anchor, x.T @ x / len(x)),
        (a.cross, x.T @ y),
        (a.energy, y.square().sum()),
        (
            a.ridge(0.1, 2),
            torch.linalg.solve(
                x.T @ x * (1 + 2 / len(x)) + 0.1 * torch.eye(24, dtype=x.dtype), x.T @ y
            ),
        ),
    ]:
        torch.testing.assert_close(got, want, atol=1e-10, rtol=0)
    skinny = x[:, :6] @ torch.randn(6, 24, dtype=x.dtype)
    s = StreamingProbeAccumulator(24, sketch=12, exact=False)
    for start in range(0, len(skinny), 113):
        s.update(skinny[start : start + 113])
    val, v = s.spectrum(6)
    _, ref, vt = torch.linalg.svd(skinny, full_matrices=False)
    torch.testing.assert_close(val, ref[:6], atol=1e-10, rtol=0)
    torch.testing.assert_close(v @ v.T, vt[:6].T @ vt[:6], atol=1e-10, rtol=0)
    with pytest.raises(ValueError):
        s.ridge(0.1)
    with pytest.raises(ValueError):
        a.update(x, y[:-1])
    assert a.count == 8192


def test_tree() -> None:
    hf: Any = pytest.importorskip("transformers")
    torch.manual_seed(11)
    m = hf.LlamaForCausalLM(
        hf.LlamaConfig(
            vocab_size=67,
            hidden_size=32,
            intermediate_size=48,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=2,
        )
    ).eval()
    roots = torch.tensor([[0, 1, 2], [1, 3, 4]])
    branches = torch.tensor([[[5, 6, 7], [8, 0, 0]], [[9, 8, 7], [7, 2, 0]]])
    sizes = torch.tensor([[3, 1], [3, 2]])
    result = score_tree(m, roots, branches, roots.ne(0), sizes)
    for i in range(4):
        prefix = roots[i // 2]
        prefix = prefix[prefix != 0]
        suffix = branches[i // 2, i % 2, : sizes.flatten()[i]]
        logits = m(torch.cat((prefix, suffix))[None], use_cache=False).logits[0]
        lp = (
            logits[len(prefix) - 1 : -1]
            .log_softmax(-1)
            .gather(1, suffix[:, None])
            .sum()
        )
        torch.testing.assert_close(result.logp[i], lp, atol=1e-5, rtol=0)
        torch.testing.assert_close(
            result.next_probabilities[i], logits[-1].softmax(-1), atol=1e-5, rtol=0
        )
    assert ProbePyramidSpec().roots == (8, 128, 2048)
    with pytest.raises(ValueError):
        ProbePyramidSpec(branches=7)
