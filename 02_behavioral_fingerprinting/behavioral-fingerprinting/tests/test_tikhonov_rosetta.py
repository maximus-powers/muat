import numpy as np
import pytest
from behavioral_fingerprinting.tikhonov_rosetta import (
    LowRankTikhonovRosettaChart,
    format_probe_for_tokenizer,
)


def test_bridge_only_and_rank_cap() -> None:
    rng = np.random.default_rng(23)
    bridge = rng.normal(size=(12, 1024))
    paired = bridge[:, :18]
    chart = LowRankTikhonovRosettaChart.fit(bridge, paired, rank=5, tau=0.5)
    assert chart.left_axes.shape == (1024, 5)
    assert chart.right_axes.shape == (18, 5)
    x = (bridge - chart.left_mean) @ chart.left_axes
    np.testing.assert_allclose(
        x.T @ x / 11 + 0.5 * chart.left_axes.T @ chart.left_axes, np.eye(5), atol=1e-12
    )
    left, right = rng.normal(size=(3, 1024)), rng.normal(size=(4, 18))
    scores = chart.similarity(left, right)
    assert np.unique(scores).size == 12
    np.testing.assert_allclose(
        scores, chart.similarity(np.vstack([left, 1000 * left]), right)[:3]
    )
    np.testing.assert_allclose(
        chart.similarity(left, right, cosine=False),
        ((left - chart.left_mean) @ chart.left_axes)
        @ ((right - chart.right_mean) @ chart.right_axes).T,
    )
    with pytest.raises(ValueError):
        chart.similarity(chart.left_mean[None, :], right)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            LowRankTikhonovRosettaChart.fit(bridge, paired, rank=3, tau=bad)


def test_probe_formats() -> None:
    class Instruct:
        chat_template = "chat"

        def apply_chat_template(
            self,
            conversation: list[dict[str, str]],
            *,
            tokenize: bool,
            add_generation_prompt: bool,
        ) -> str:
            assert not tokenize and add_generation_prompt
            return " ".join(m["role"] + "=" + m["content"] for m in conversation)

    assert format_probe_for_tokenizer(object(), " raw ", "system") == " raw "
    assert format_probe_for_tokenizer(Instruct(), "q") == "user=q"
    assert format_probe_for_tokenizer(Instruct(), "q", "s") == "system=s user=q"
