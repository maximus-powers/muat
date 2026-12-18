import json
from pathlib import Path

import numpy as np
import pytest
from behavioral_algebra import BridgeAnchorObservation, UniversalOmniLatentAtlas

CHARTS = (
    "causal_text_llm",
    "vision_language_vlm",
    "vision_encoder_diffusion",
    "audio_speech",
    "ssm_recurrent",
    "bidirectional_encoder",
)


def test_partial_bridges_recover_unseen_latent_coordinates() -> None:
    rng = np.random.default_rng(177)
    maps = [np.eye(3)] + [rng.normal(size=(3, i)) for i in range(4, 9)]
    shifts = [
        np.zeros(t.shape[1]) if i == 0 else rng.normal(size=t.shape[1])
        for i, t in enumerate(maps)
    ]
    anchors: list[BridgeAnchorObservation] = []
    # The pure vision chart has no direct text overlap.
    for group in ((0, 1, 4), (1, 2), (0, 3), (4, 5)):
        for z in rng.normal(size=(64, 3)):
            anchors.append(
                BridgeAnchorObservation(
                    str(len(anchors)),
                    {CHARTS[i]: z @ maps[i] + shifts[i] for i in group},
                )
            )
    config = json.loads(
        (
            Path(__file__).parents[1] / "configs/universal_omni_latent_atlas.json"
        ).read_text()
    )
    atlas = UniversalOmniLatentAtlas(anchors, **config)
    control = atlas.build_shuffled_bridge_control(20)
    repeated = atlas.build_shuffled_bridge_control(20)
    test = rng.normal(size=(30, 3))
    for i, c in enumerate(CHARTS):
        observed = test @ maps[i] + shifts[i]
        pred = np.stack([atlas.project_checkpoint(c, x) for x in observed])
        shuffled = np.stack([control.project_checkpoint(c, x) for x in observed])
        np.testing.assert_allclose(pred, test, atol=1e-4)
        np.testing.assert_allclose(
            shuffled[0], repeated.project_checkpoint(c, observed[0])
        )
        if i:
            assert np.mean((shuffled - test) ** 2) > 0.5
            assert atlas.cycle_consistency_error(CHARTS[0], c) < 1e-4
            assert atlas.cycle_consistency_error(c, CHARTS[0]) < 1e-4
        else:
            np.testing.assert_allclose(shuffled, test)


def test_floor_bounds_weak_axis_and_rejects_disconnected_charts() -> None:
    anchors = [
        BridgeAnchorObservation(str(i), {"text": [x, y], "audio": [x, 1e-10 * y]})
        for i, (x, y) in enumerate(((1, 1), (-1, 1), (1, -1), (-1, -1)))
    ]
    atlas = UniversalOmniLatentAtlas(
        anchors, d_z=2, reference_chart="text", eigenvalue_floor=1e-3
    )
    z = atlas.project_checkpoint("audio", [1, 1e-5])
    assert z[0] == pytest.approx(1, abs=1e-4) and abs(z[1]) < 1e-4
    assert atlas.cycle_consistency_error("text", "audio") > 0.5
    with pytest.raises(ValueError, match="connect"):
        UniversalOmniLatentAtlas(
            anchors + [BridgeAnchorObservation("x", {"a": [1, 2], "b": [2, 1]})],
            d_z=2,
            reference_chart="text",
        )
    for bad in (0.0, -1.0, np.inf):
        with pytest.raises(ValueError):
            UniversalOmniLatentAtlas(anchors, d_z=2, reference_chart="text", ridge=bad)
    with pytest.raises(ValueError):
        atlas.project_checkpoint("audio", [np.nan, 1])


def test_clean_frontier_has_no_dominated_or_unknown_donors() -> None:
    anchors = [
        BridgeAnchorObservation(str(i), {"text": [i], "audio": [-i]}) for i in range(4)
    ]
    atlas = UniversalOmniLatentAtlas(anchors, d_z=1, reference_chart="text")
    for name, x, score in (
        ("bad", 0, 100),
        ("near", 1, 2),
        ("worse", 2, 1),
        ("better", 3, 3),
        ("missing", 0, 10),
    ):
        atlas.register_donor(name, "text", [x], {"mathvista": score})
    mask = {d: {"mathvista": d != "bad"} for d in ("bad", "near", "worse", "better")}
    assert atlas.retrieve_clean_pareto_donors([0], "mathvista", mask, 6) == (
        "near",
        "better",
    )
    assert atlas.retrieve_clean_pareto_donors([0], "mathvista", mask, 1) == ("near",)
    assert atlas.retrieve_clean_pareto_donors([0], "mmmu", mask, 6) == ()
