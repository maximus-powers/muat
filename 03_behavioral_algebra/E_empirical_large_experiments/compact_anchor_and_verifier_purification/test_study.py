import torch

from methods import byte_scores, transport
from problems import anchors, development, partition


def test_partition_and_equivalence() -> None:
    batch = development()
    assert len(batch) == len({p.prompt for p in batch}) == 640
    sealed = set(partition()["heldout"])
    assert len(sealed) == 64 and sealed.isdisjoint(p.orbit for p in batch)
    for i in range(0, len(batch), 4):
        group = batch[i : i + 4]
        assert len({p.orbit for p in group}) == 1
        assert all(
            len(set(p.choices)) == 4 and min(map(len, p.choices)) > 4 for p in group
        )
    assert len(set(anchors())) == 64


def test_byte_readout() -> None:
    lengths = torch.tensor([2, 1, 1, 1])
    z = byte_scores(
        torch.tensor([-1.0, -3.0, -2.0, -3.0, -4.0]),
        lengths,
        torch.tensor([8, 2, 2, 4]),
    )
    torch.testing.assert_close(z, torch.tensor([[-0.5, -1.0, -1.5, -1.0]]))


def test_scale_decomposition() -> None:
    x, d, c, b = torch.randn(4, 16, 4100)
    z = transport(x, d, c, b, torch.arange(16))
    torch.testing.assert_close(
        z["compact_anchor_transport"] - x,
        z["same_scale_base_transport"] + z["pure_scale_delta_transport"] - 2 * x,
    )


def test_open_key_and_pilot() -> None:
    import json

    from references import references
    from resources import HERE

    pilot = json.loads((HERE / "results/pilot_digit_index_diagnostic.json").read_text())
    assert pilot["counts"]["predictions"]["small"] == [0, 190, 1, 1]
    assert (
        references(development()[448:]).bincount().tolist()
        == pilot["counts"]["reference"]
    )


def test_passing_pairs_are_fit_only() -> None:
    import json

    from resources import HERE, STATE

    groups = partition()
    fit = set(groups["fit_unlabeled"])
    sealed = set(groups["heldout"])
    if (STATE / "pairs.json").exists():
        pairs = json.loads((STATE / "pairs.json").read_text())
        assert len(pairs) == 256
        assert {(p[0], p[1]) for p in pairs} == {(i, j) for i in fit for j in range(4)}
        from training import accepted_pairs

        assert int(accepted_pairs().sum()) == 256
    else:
        manifest = json.loads((HERE / "results/dev_freeze_manifest.json").read_text())
        assert set(manifest["fit_pair_orbits"]) == fit and manifest["accepted"] == 256
    assert fit.isdisjoint(sealed)


def test_folded_continuations_against_full_vocabulary() -> None:
    from methods import folded_scores

    lengths = torch.tensor([2, 3, 1, 2])
    sizes = torch.tensor([5, 6, 2, 7])
    h = torch.randn(8, 6)
    head = torch.randn(13, 6)
    ids = torch.tensor([2, 7, 9])
    tokens = ids[torch.arange(8) % 3]
    baseline = h @ head.T
    baseline[:, ids] = -torch.inf
    state = {
        "hidden": h,
        "tokens": tokens,
        "ids": ids,
        "tail": baseline.logsumexp(1),
        "lengths": lengths,
        "sizes": sizes,
    }
    head[ids] += torch.randn(3, 6)
    expected = (h @ head.T).log_softmax(1)[torch.arange(8), tokens]
    torch.testing.assert_close(
        folded_scores(state, head[ids]), byte_scores(expected, lengths, sizes)
    )


def test_no_verifier_self_target() -> None:
    from methods import clamp, purify

    own = torch.randn(16, 4100)
    mask = torch.eye(4, dtype=torch.bool).repeat_interleave(4, 0)
    change = purify(clamp(own, mask)) - purify(own)
    torch.testing.assert_close(change[:, 4:], torch.zeros_like(change[:, 4:]))
    torch.testing.assert_close(change[:, :4].argmax(1), mask.long().argmax(1))


def test_budget_and_verified_data() -> None:
    import json

    from resources import HERE, STATE, digest
    from training import COMBINED, LIMIT_SECONDS, RANK, RFT, UNFILTERED

    data = json.loads((HERE / "results/validation.json").read_text())
    budget = data["budget"]
    assert budget["rank"] == RANK and budget["steps"] == 1
    assert budget["pairs"] == 256 and budget["anchor_passages"] == 64
    assert {COMBINED, RFT}.issubset(budget["verified_methods"])
    assert UNFILTERED not in budget["verified_methods"]
    for method in (COMBINED, RFT, UNFILTERED):
        assert (
            0
            < budget["elapsed_seconds"][method]
            <= budget["seconds_cap"]
            == LIMIT_SECONDS
        )
    if (STATE / "pairs.json").is_file():
        assert budget["pairs_sha256"] == digest(STATE / "pairs.json")


def test_independent_key_is_sealed() -> None:
    import pytest

    from references import release_labels
    from resources import HERE

    with pytest.raises(PermissionError):
        release_labels(HERE / "invalid-key")
