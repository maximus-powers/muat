"""Response-only losses, BF16 export, refinement and the freeze pipeline."""

from __future__ import annotations

from pathlib import Path

import torch

from llm_weight_decoding import pipeline as pl
from llm_weight_decoding import probes as pr
from llm_weight_decoding.decoder import FeatureScale
from llm_weight_decoding.export import (
    export_checkpoint,
    merge_fp32_to_bf16,
    reload_and_verify,
)
from llm_weight_decoding.refine import AtomMaterializer


def _raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def test_build_example_truncates_prompt_and_keeps_response() -> None:
    ex = pr.build_example(list(range(10)), [100, 101, 102], max_len=6)
    assert ex.input_ids == [7, 8, 9, 100, 101, 102]
    assert ex.labels == [-100, -100, -100, 100, 101, 102] and ex.n_response == 3
    assert _raises(lambda: pr.build_example([1], [], 4), ValueError)
    assert _raises(lambda: pr.build_example([1], [1] * 5, 4), ValueError)


def test_empty_response_mask_raises() -> None:
    logits = torch.zeros(1, 3, 5)
    labels = torch.full((1, 3), -100)
    assert _raises(lambda: pr.response_logprobs(logits, labels), ValueError)


def test_response_logprobs_ignore_prompt_positions() -> None:
    logits = torch.randn(2, 4, 7, generator=torch.Generator().manual_seed(0))
    labels = torch.tensor([[-100, -100, 3, 4], [-100, 1, 2, 5]])
    vals, counts = pr.response_logprobs(logits, labels)
    assert counts.tolist() == [2, 3]
    lp = torch.log_softmax(logits[0, :-1], -1)
    assert torch.allclose(vals[0], (lp[1, 3] + lp[2, 4]) / 2)


def test_sparse_kl_equals_full_kl_with_full_support() -> None:
    g = torch.Generator().manual_seed(1)
    s, t = torch.randn(2, 5, 6, generator=g), torch.randn(2, 5, 6, generator=g)
    labels = torch.tensor([[-100, -100, 1, 2, 3], [-100, 4, 4, 4, 4]])
    cache = pr.teacher_topk(t, labels, k=6)
    sparse, n = pr.sparse_topk_kl(s, labels, cache)
    full, n_full = pr.full_kl(s, t, labels)
    assert n == n_full == 7 and torch.allclose(sparse, full, atol=1e-5)


def test_qr_select_skips_redundant_probes() -> None:
    x = torch.tensor([[1.0, 2.0, 0.0], [1.0, 2.0, 1.0], [1.0, 2.0, 0.0]])
    assert sorted(pr.qr_select(x, 2)) == [1, 2]


def test_single_rounding_merge_and_bit_exact_reload(tmp_path: Path) -> None:
    w0 = torch.tensor([1.0]).to(torch.bfloat16)
    delta = torch.tensor([0.00390625 + 1e-5])  # just over half a BF16 ulp at 1.0
    single = merge_fp32_to_bf16(w0, delta)
    double = w0 + delta.to(torch.bfloat16)
    assert single.dtype == torch.bfloat16
    assert float(single) > 1.0 and float(double) == 1.0
    state = {"model.layers.0.self_attn.q_proj.weight": torch.randn(4, 4).bfloat16()}
    dig = export_checkpoint(state, tmp_path)
    assert reload_and_verify(tmp_path, dig["state_sha256"])["n_tensors"] == 1
    bad_name = "model.layers.0.self_attn.q_proj.lora_A.weight"
    bad = {bad_name: torch.zeros(2, 2).bfloat16()}
    assert _raises(lambda: export_checkpoint(bad, tmp_path / "x"), ValueError)


def test_materializer_is_anchor_at_zero_and_trains() -> None:
    names = ["a", "b"]
    anchor = {"a": torch.randn(3, 2).bfloat16(), "b": torch.randn(3).bfloat16()}
    atoms = {"a": torch.randn(4, 3, 2), "b": torch.randn(4, 3)}
    a_full = torch.randn(2, 4, 2, dtype=torch.float64)
    scale = FeatureScale(torch.ones(2))
    zero = AtomMaterializer(names, anchor.__getitem__, atoms.__getitem__, a_full, scale,
                            torch.zeros(2), top_m=2)
    out = zero()
    assert all(torch.equal(out[n], anchor[n]) for n in names)
    live = AtomMaterializer(names, anchor.__getitem__, atoms.__getitem__, a_full,
                            FeatureScale(torch.ones(2)), torch.tensor([1.0, -0.5]),
                            top_m=2)
    loss = sum(t.float().pow(2).sum() for t in live().values())
    loss.backward()
    assert live.A_top.grad is not None and torch.isfinite(live.A_top.grad).all()
    assert live.final_deltas()["a"].dtype == torch.float32


def test_freeze_registry_order() -> None:
    reg = pl.FreezeRegistry()
    assert _raises(lambda: reg.claim_test("x"), RuntimeError)
    assert _raises(lambda: reg.freeze("x", "s", "p"), RuntimeError)
    reg.record_dev("x", 0.5)
    reg.freeze("x", "s", "p")
    assert _raises(lambda: reg.record_dev("y", 0.1), RuntimeError)
    reg.claim_test("x")
    assert _raises(lambda: reg.claim_test("x"), RuntimeError)


def test_guard_blocks_test_split() -> None:
    with pl.EvalSplitAccessGuard(("test",)):
        assert _raises(lambda: pl.assert_split_allowed("test"), PermissionError)
        pl.assert_split_allowed("dev")
    pl.assert_split_allowed("test")


def test_end_to_end_select_export_reload_compare(tmp_path: Path) -> None:
    """Synthetic run: candidates differ in one weight; score reads from disk."""
    from safetensors.torch import load_file

    name = "model.layers.0.mlp.up_proj.weight"
    ids = [f"bench{i % 2}:{i}" for i in range(120)]
    feats = torch.randn(len(ids), 4, generator=torch.Generator().manual_seed(3))
    good = torch.tensor([1.0, 1.0, 1.0, 1.0])
    truth = (feats @ good) > 0
    opened: list[str] = []

    def score(path: Path, split: str) -> dict[str, float]:
        pl.assert_split_allowed(split)
        opened.append(split)
        w = load_file(str(path / "model.safetensors"))[name].float()[0]
        pred = (feats @ w) > 0
        return {i: float(pred[k] == truth[k]) for k, i in enumerate(ids)}

    def state(w: torch.Tensor) -> dict[str, torch.Tensor]:
        return {name: merge_fp32_to_bf16(torch.zeros(1, 4), w[None])}

    comparators = {}
    for tag, w in (("anchor", -good), ("specialist", torch.tensor([1.0, 0, 0, 0]))):
        export_checkpoint(state(w), tmp_path / tag)
        comparators[tag] = tmp_path / tag
    rep = pl.run_frozen_evaluation(
        candidates={"good": lambda: state(good), "bad": lambda: state(-good)},
        comparators=comparators, iut_against=["anchor", "specialist"], score=score,
        clusters={i: i for i in ids}, work_dir=tmp_path / "work", n_boot=2000,
    )
    assert rep["frozen"]["arm"] == "good"
    assert set(rep["dev_scores"]) == {"good", "bad"}
    assert opened.index("test") == 2  # two dev passes, then test
    assert rep["iut"]["passed"]
