import torch

from methods import clr, merged_scores, pool, purify, readout, statistics, transport


def test_closed_coordinates() -> None:
    x = torch.randn(16, 32)
    assert torch.allclose(clr(x + 2), clr(x), atol=1e-6)
    assert torch.allclose(purify(x)[::4], x.view(4, 4, 32).mean(1))
    z = transport(x, x, x, x, torch.arange(16))
    assert torch.equal(z["compact_anchor_transport"], x)


def test_pool_is_inductive() -> None:
    x = torch.randn(4, 196, 12)
    y = torch.arange(192) % 4
    p = ["example " + str(i) for i in range(196)]
    a = pool(x, y, p)
    x[:, 195] *= 20
    b = pool(x, y, p)
    for key in a:
        torch.testing.assert_close(a[key][:195], b[key][:195])


def test_native_projection() -> None:
    x = torch.randn(16, 5)
    head = torch.randn(7, 5)
    z = x @ head.T
    update = readout(x, torch.randn_like(z))
    assert merged_scores(x, head, update).shape == z.shape
    torch.testing.assert_close(merged_scores(x, head, torch.zeros_like(head)), z)
    m = statistics(
        torch.eye(4).repeat_interleave(4, 0), torch.arange(4).repeat_interleave(4)
    )
    assert m["all_four"] == 1


def test_anchor_tail_matches_full_softmax() -> None:
    from methods import perplexity

    h = torch.randn(12, 5)
    w = torch.randn(15, 5)
    y = torch.arange(12)
    ids = torch.tensor([0, 6, 7, 11, 13])
    delta = torch.randn(len(ids), 5)
    base = h @ w.T
    tail = base.clone()
    tail[:, ids] = -torch.inf
    state = {
        "anchor": h,
        "head": w[ids],
        "truth": base[torch.arange(len(y)), y],
        "labels": y,
        "other": tail.logsumexp(1),
    }
    w[ids] += delta
    reference = torch.nn.functional.cross_entropy(h @ w.T, y).exp()
    torch.testing.assert_close(torch.tensor(perplexity(state, ids, delta)), reference)


def test_orbit_bootstrap() -> None:
    from analysis_run import DONORS, MEMBERS, RECEIVERS
    from contrasts import bootstrap

    y = torch.arange(4).repeat_interleave(4)
    good = torch.eye(4)[y]
    bad = -good
    out = {k: bad for k in MEMBERS}
    out.update(
        small=bad,
        orbit_and_verifier_clamped_compile=good,
        precision_weighted_log_odds_pool=good,
    )
    for r in RECEIVERS:
        for d in DONORS:
            out[f"target_{r}_{d}_compact_anchor_transport"] = good
            out[f"target_{r}_{d}_same_scale_base_transport"] = bad
    result = bootstrap(out, y)
    assert result["C"] == result["A"] == {"estimate": 1.0, "lower": 1.0}
    assert result["B"]["lower"] > 0
