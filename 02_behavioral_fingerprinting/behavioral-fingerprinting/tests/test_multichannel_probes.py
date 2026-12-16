"""CPU fixtures for channel separation, numerical invariants and token budgets."""

import io
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def tiny() -> Any:
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.set_num_threads(4)
    torch.manual_seed(9)
    factory: Any = GPT2LMHeadModel
    config: Any = GPT2Config
    model = factory(
        config(
            n_layer=4,
            n_head=2,
            n_embd=16,
            vocab_size=128,
            n_positions=192,
            bos_token_id=1,
            eos_token_id=2,
        )
    )
    return model.to("cpu").eval()


class Characters:
    def decode(self, ids: list[int], **kwargs: Any) -> str:
        return bytes(ids).decode("ascii")

    bos_token_id = 1
    unk_token_id = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("ascii"))


def test_texts_and_shared_symbols() -> None:
    from behavioral_fingerprinting.multichannel_probes import bank, replay_bank

    probes = bank()
    assert len({row.text for row in probes}) == len(probes) == 128
    assert len({row.domain for row in probes}) == 8
    for domain in {row.domain for row in probes}:
        subset = [row for row in probes if row.domain == domain]
        assert len(subset) == 16 and sum(row.target for row in subset) == 4
    assert len(replay_bank()) == len(set(replay_bank())) == 32
    assert all(len(row) == 16 for row in replay_bank())


def test_orthogonal_invariance_and_missing_frame() -> None:
    from behavioral_fingerprinting.multichannel_probes import relational

    rng = np.random.default_rng(3)
    states = [rng.normal(size=(64, 13)) for _ in range(4)]
    q, _ = np.linalg.qr(rng.normal(size=(13, 13)))
    base = relational(states, 13)
    for rotated in (
        [h @ q for h in states],
        [np.pad(h, ((0, 0), (0, 3))) for h in states],
    ):
        result = relational(rotated, rotated[0].shape[1])
        for k in base:
            np.testing.assert_allclose(result[k], base[k], atol=1e-10)
    assert base["gram"].shape == (4, 64, 64)
    np.testing.assert_allclose(np.diagonal(base["gram"], axis1=1, axis2=2), 1)
    np.testing.assert_allclose(
        base["drift"][0],
        np.linalg.norm(states[1] - states[0], axis=1)
        / np.linalg.norm(states[1], axis=1),
    )
    heterogeneous = relational(states[:3] + [states[3][:, :9]], 13)
    np.testing.assert_array_equal(heterogeneous["drift_valid"], [True, True, False])
    assert np.all(heterogeneous["drift"][-1] == 0)
    assert np.all((base["rank"] > 1) & (base["rank"] <= 13))


def test_open_loss_and_activation_pooling(tiny: Any) -> None:
    from behavioral_fingerprinting.multichannel_probes import open_text

    text = "short text"
    statistics, states = open_text(tiny, Characters(), text, capture=True)
    ids = torch.tensor([[1, *text.encode()]], device="cpu")
    with torch.no_grad():
        output = tiny(ids, output_hidden_states=True)
    logits = output.logits[0, :-1]
    oracle = -logits.log_softmax(-1)[torch.arange(len(text)), ids[0, 1:]].sum() / len(
        text
    )
    assert statistics[0] == pytest.approx(oracle.item())
    distribution: Any = torch.distributions.Categorical(logits=logits)
    assert statistics[1] == pytest.approx(distribution.entropy().mean().item())
    top = logits.topk(2).values
    assert statistics[2] == pytest.approx((top[:, 0] - top[:, 1]).mean().item())
    for i, h in enumerate(output.hidden_states[1:]):
        np.testing.assert_allclose(states["last"][i], h[0, -1].numpy(), atol=1e-6)
        np.testing.assert_allclose(
            states["mean"][i], h[0, 1:].mean(0).numpy(), atol=1e-6
        )


def test_greedy_and_forced_conditional_logprob(tiny: Any) -> None:
    from behavioral_fingerprinting.multichannel_probes import trajectory

    root = [1, 5, 8]
    forced = list(range(11, 27))
    actual, ids = trajectory(tiny, root, forced)
    assert actual.shape == (16, 3)
    np.testing.assert_array_equal(ids, forced)
    greedy, chosen = trajectory(tiny, root)
    with torch.no_grad():
        for seq, stats in [(forced, actual), (list(chosen), greedy)]:
            logits = tiny(torch.tensor([root + seq], device="cpu")).logits[0, 2:-1]
            expected = logits.log_softmax(-1)[torch.arange(16), seq]
            np.testing.assert_allclose(stats[:, 2], expected.numpy(), atol=2e-6)
        np.testing.assert_array_equal(chosen, logits.argmax(-1).numpy())
    with pytest.raises(ValueError):
        trajectory(tiny, root, forced[:-1])


def test_targets_never_feed_observations_or_trajectories(tiny: Any) -> None:
    from behavioral_fingerprinting.multichannel_probes import bank, extract

    rows = bank()
    base = extract(tiny, Characters(), rows)
    changed = extract(
        tiny,
        Characters(),
        [replace(row, text="Z" + row.text) if row.target else row for row in rows],
    )
    assert base["observation"].shape == (96, 3)
    assert base["target"].shape == (32, 3)
    assert base["last_gram"].shape == base["mean_gram"].shape == (4, 64, 64)
    assert not np.array_equal(changed["target"], base["target"])
    for name in ("greedy", "replay", "fixed"):
        assert base[name].shape == (32, 16, 3)
        assert base[name + "_ids"].shape == (32, 16)
    for key in base.keys() - {"target"}:
        np.testing.assert_array_equal(base[key], changed[key])
        assert np.isfinite(base[key]).all()
    archive = io.BytesIO()
    arrays: dict[str, Any] = dict(base)
    np.savez_compressed(archive, **arrays)
    assert archive.tell() <= 600_000


def test_all_valid_numeric_parity(tiny: Any) -> None:
    from behavioral_fingerprinting import multichannel_probes as probes

    tokenizer = Characters()
    data = probes.extract(tiny, tokenizer)
    assert all(v.all() for k, v in data.items() if k.endswith("_valid"))
    rows = probes.bank()
    obs = [r.text for r in rows if not r.target]
    targets = [r.text for r in rows if r.target]
    pools = []
    for name, texts in (("observation", obs), ("target", targets)):
        for i, text in enumerate(texts):
            stats, hidden = probes.open_text(
                tiny, tokenizer, text, capture=name == "observation" and i % 12 < 8
            )
            np.testing.assert_array_equal(data[name][i], stats.astype(np.float32))
            if hidden:
                pools.append(hidden)
    for pool in ("last", "mean"):
        layers = [np.stack([h[pool][i] for h in pools]) for i in range(4)]
        for k, v in probes.relational(layers, tiny.config.hidden_size).items():
            np.testing.assert_array_equal(
                data[pool + "_" + k], v.astype(data[pool + "_" + k].dtype)
            )
    for i, digits in enumerate(probes.replay_bank()):
        start = (i // 4) * 12 + i % 4
        root = [1, *tokenizer.encode(obs[start + 8])]
        fixed = (tokenizer.encode(obs[start]) * 16)[:16]
        for mode, forced in (
            ("greedy", None),
            ("fixed", fixed),
            ("replay", tokenizer.encode(digits)),
        ):
            stats, ids = probes.trajectory(tiny, root, forced)
            np.testing.assert_array_equal(data[mode][i], stats)
            np.testing.assert_array_equal(data[mode + "_ids"][i], ids)
