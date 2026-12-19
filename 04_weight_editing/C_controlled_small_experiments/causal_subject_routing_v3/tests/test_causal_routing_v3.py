"""Development and synthetic fixtures only. No checkpoint or scoring entry point."""

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
torch.set_num_threads(4)
__import__("protocol_v3")


def test_derivatives():
    from models import LM
    from routing import profile

    class Toy(LM):
        def __init__(self):
            self.layers = [torch.nn.Identity(), torch.nn.Identity()]
            self.head = torch.nn.Identity()

        def hidden(self, ids, mask):
            h = self.layers[0](ids.float())
            return self.layers[1](h.cumsum(1))

    from types import SimpleNamespace

    panel = SimpleNamespace(
        lm=Toy(),
        batch=(torch.ones(2, 3, 2), None, torch.tensor([2, 2])),
        prompts=["a", "b"],
        sites={"a": 0, "b": 1},
        labels=torch.tensor([0, 1]),
        index=torch.arange(2),
    )
    result = profile(panel)
    assert result["A_terminal_subject_max_abs"] == 0
    assert result["B_terminal_last_min_l2"] > 1e-6
    assert result["C_penultimate_subject_min_l2"] > 1e-6
    assert result["sensitivity"][0] > 0 == result["sensitivity"][1]


def test_paired_subjects_and_independent_anchor_draws():
    import numpy as np
    import pytest
    from stats_v3 import compare, mcnemar

    assert mcnemar([1, 1, 1], [0, 0, 0])["p_two_sided"] == 0.25
    assert mcnemar([1, 0], [1, 0])["p_two_sided"] == 1
    with pytest.raises(ValueError):
        mcnemar([0.5, 1], [0, 0])
    with pytest.raises(ValueError):
        mcnemar([[0, 1]], [[0, 0]])
    left = {
        "paraphrase": [0.5, 0.5],
        "flips": [1, 0],
        "causal": [0, 0],
        "nll": [1, 4, 8],
        "tokens": [1, 2, 4],
    }
    right = {**left, "paraphrase": [0, 0], "nll": [0, 0, 0]}
    result = compare([left, right], [1, -1], [0, 0], seed=7, draws=400)
    assert result["paraphrase"]["ci95"] == [0.5, 0.5]
    assert result["subject_both_paraphrases_hit"]["estimate"] == 0
    assert result["subject_any_paraphrase_hit"]["estimate"] == 1
    assert result["anchor_ppl_ratio"]["estimate"] == pytest.approx(np.exp(13 / 7))
    assert result["anchor_ppl_ratio"]["ci95"][0] < result["anchor_ppl_ratio"]["ci95"][1]
    assert result == compare([left, right], [1, -1], [0, 0], seed=7, draws=400)
    interaction = compare(
        [left, right, left, right], [1, -1, -1, 1], [0, 0], seed=7, draws=400
    )
    assert interaction["paraphrase"]["ci95"] == [0, 0]
    assert "mcnemar" not in interaction
    assert interaction["anchor_ppl_ratio"]["estimate"] == pytest.approx(1)
    with pytest.raises(ValueError):
        compare([left, right], [1, -1], [0, 0, 0], seed=7, draws=10)


def test_selection_fallback_and_tie_order():
    from protocol_v3 import select

    row = {
        "loeo": 0.5,
        "anchor_ppl": 120,
        "para_count": 12,
        "direct_count": 0,
        "sensitivity": 1,
        "route": [1, 2],
        "control_rate": 0.1,
        "cross_rate": 0.1,
        "preservation": 0.85,
    }
    others = [
        {**row, key: value, "para_count": 20}
        for key, value in (
            ("control_rate", 0.11),
            ("cross_rate", 0.11),
            ("preservation", 0.84),
            ("anchor_ppl", 121),
        )
    ]
    assert select([*others, row], 100) is row
    assert all(not r["feasible"] for r in others)
    assert (
        select([row, {**row, "direct_count": 1, "sensitivity": 0}], 100)["direct_count"]
        == 1
    )
    assert (
        select([*others, {**row, "loeo": 0.9, "control_rate": 1}], 100)["loeo"] == 0.9
    )


def test_eligible_pairs_and_control_metrics():
    from measure import bleed, cross_pairs, specificity

    for n, expected in ((8, 56), (12, 124), (16, 224), (32, 896)):
        labels = torch.arange(n) % 8
        x = torch.eye(8)[labels]
        pairs = [cross_pairs(x, x, labels, i) for i in range(n)]
        assert bleed(pairs)["n"] == expected
        assert bleed(pairs)["count"] == 0
    before = torch.tensor([[0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    after = torch.tensor([[0.0, 2.0, 0.0], [4.0, 0.0, 0.0]])
    control = specificity(before, after, torch.tensor([0, 1]))
    assert control["preservation"] == control["rate"] == 0.5
    assert control["mean_kl"] > 0
    result = bleed([cross_pairs(after, before, torch.tensor([0, 1]), 0)])
    assert (
        result["rate"] == 1
        and result["mean_logp_shift"] > 0
        and result["mean_rank_shift"] < 0
    )


def test_control_disjointness_without_constructing_evaluation_panels():
    import ast

    from hill_protocol import windows
    from protocol_v3 import DEV_UNEDITED_CONTROLS, OLD

    def assignment(path, name):
        tree = ast.parse(path.read_text())
        return next(
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == name
        )

    # Inspect literal boundaries only. No evaluation module import, calls to
    # historical panel factories or checkpoint tokenization.
    source = OLD / "panels.py"
    names = assignment(source, "names")
    historical = (names.body.value + " " + names.orelse.value).casefold().split()
    assert len(historical) == 68
    sealed = ast.literal_eval(
        assignment(HERE / "evaluation.py", "EVAL_UNEDITED_CONTROLS")
    )
    assert (len(DEV_UNEDITED_CONTROLS), len(sealed)) == (16, 32)
    controls = [name.casefold() for name in (*DEV_UNEDITED_CONTROLS, *sealed)]
    assert len(set(controls)) == 48
    corpus = source.read_text().casefold() + "\n" + "\n".join(windows()).casefold()
    for i, name in enumerate(controls):
        assert name not in corpus
        assert not any(other in name for other in historical)
        assert not any(name in other for j, other in enumerate(controls) if j != i)


def test_gate_requires_matching_inventory_digest_and_single_use(monkeypatch):
    import json
    from tempfile import TemporaryDirectory

    import freeze
    import pytest
    from protocol_v3 import sha

    with TemporaryDirectory(dir=HERE) as example:
        root = Path(example)
        folder = root / "results"
        folder.mkdir()
        path = folder / freeze.MANIFEST.name
        receipt = folder / freeze.RECEIPT.name
        source = root / "runner.py"
        source.write_text("a")
        pins = {"example": "123"}
        monkeypatch.setattr(freeze, "history", lambda: pins.copy())
        data = {
            "evaluation_subjects_opened": False,
            "files": freeze.inventory(root),
            "historical_inputs": pins,
            "environment": freeze.environment(),
        }
        path.write_text(json.dumps(data))
        digest = sha(path)
        with pytest.raises(PermissionError):
            freeze.authorize(False, digest, path)
        with pytest.raises(ValueError):
            freeze.authorize(True, "0" * 64, path)
        source.write_text("b")
        with pytest.raises(ValueError):
            freeze.authorize(True, digest, path)
        source.write_text("a")
        pins["example"] = "456"
        with pytest.raises(ValueError):
            freeze.authorize(True, digest, path)
        pins["example"] = "123"
        assert not receipt.exists()
        assert freeze.authorize(True, digest, path) == data
        assert json.loads(receipt.read_text())["manifest_sha256"] == digest
        with pytest.raises(FileExistsError):
            freeze.authorize(True, digest, path)


def test_tiny_transformer_and_common_activation_budget():
    from types import SimpleNamespace

    from models import LM
    from protocol_v3 import BOUNDED, DIRECT, UNCAPPED
    from routing import profile, targets
    from transformers import LlamaConfig, LlamaForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(119)
        cfg = LlamaConfig(
            vocab_size=17,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        lm = LM.__new__(LM)
        lm.model = LlamaForCausalLM(cfg).eval().requires_grad_(False)
        lm.trunk, lm.head = lm.model.base_model, lm.model.get_output_embeddings()
        lm.layers = [block.mlp.down_proj for block in lm.trunk.layers]
        ids = torch.tensor([[1, 2, 3], [3, 2, 1]])
        mask = torch.ones_like(ids)
        last = torch.tensor([2, 2])
        panel = SimpleNamespace(
            lm=lm,
            batch=(ids, mask, last),
            prompts=["a", "b"],
            sites={"a": 1, "b": 1},
            labels=torch.tensor([4, 5]),
            index=torch.arange(2),
        )
        checks = profile(panel)
        assert checks["A_terminal_subject_max_abs"] == 0
        assert checks["B_terminal_last_min_l2"] > 1e-6
        assert checks["C_penultimate_subject_min_l2"] > 1e-6
        panel.inputs = lambda *_: (
            ids.repeat_interleave(6, 0),
            mask.repeat_interleave(6, 0),
            last.repeat_interleave(6),
            (torch.arange(12), torch.ones(12, dtype=torch.long)),
            6,
        )
        direct, bounded, uncapped = [
            targets(panel, 0, s, 0.1)[1] for s in (DIRECT, BOUNDED, UNCAPPED)
        ]
        assert direct["budget"] == bounded["budget"] == uncapped["budget"]
        torch.testing.assert_close(
            torch.tensor(direct["budget"]), torch.tensor(direct["delta_l2"])
        )
        assert min(bounded["projected_steps"]) > 0
        assert uncapped["projected_steps"] == [0, 0]
        assert all(
            x <= y * 1.000001
            for x, y in zip(bounded["delta_l2"], bounded["budget"], strict=True)
        )
        assert all(not module._forward_hooks for module in lm.layers)


def test_frozen_development_evidence():
    import json
    from statistics import mean

    import pytest
    from freeze import GRID, MANIFEST, PROFILE, build, verify
    from protocol_v3 import ARMS, RHOS, ROUTES, sha

    grid = json.loads(GRID.read_text())
    profiles = json.loads(PROFILE.read_text())
    assert (
        grid["evaluation_subjects_opened"]
        is profiles["evaluation_subjects_opened"]
        is False
    )
    for repo, data in grid["models"].items():
        profile = profiles["models"][repo]
        depth = len(profile["sensitivity"])
        assert depth in (6, 30) and profile["A_terminal_subject_max_abs"] == 0
        assert min(profile["terminal_last_l2"]) > 1e-6
        assert min(profile["subject_grad_l2"][-2]) > 1e-6
        for layer, values in enumerate(profile["subject_grad_l2"]):
            assert len(values) == 12
            scales = profile["subject_activation_l2"][layer]
            assert profile["sensitivity"][layer] == pytest.approx(
                mean(g * h for g, h in zip(values, scales, strict=True))
            )
        assert data["covariance_tokens"] == 11520
        assert [(r["route"], r["rho"]) for r in data["grid"]] == [
            (route, rho) for route in ROUTES[depth] for rho in RHOS
        ]
        assert data["selected"]["infeasible_under_predeclared_gates"] is not any(
            r["feasible"] for r in data["grid"]
        )
        assert data["damping_check"]["lambda"] != data["selected"]["lambda"]
        assert set(data["arms"]) == set(ARMS)
        for key, arm in data["arms"].items():
            assert (arm["controls"]["n"], arm["cross"]["n"]) == (16, 124)
            assert len(arm["tokens"]) == 32 and len(arm["para_flips"]) == 12
            assert arm["causal"] == [
                m and f and not o
                for m, f, o in zip(
                    arm["base_misses"], arm["flips"], arm["omitted_hits"], strict=True
                )
            ]
            assert len(arm["relative_steps"]) == 13
            for ratios in arm["relative_steps"]:
                assert len(ratios) == len(data["selected"]["LateRoute"])
                assert max(ratios) <= 0.25
            opt = arm["optimization"]
            if key != "early_uncapped":
                assert all(
                    x <= y * 1.000001
                    for x, y in zip(opt["delta_l2"], opt["budget"], strict=True)
                )
    assert verify(MANIFEST, sha(MANIFEST)) == json.loads(json.dumps(build()))


def test_full_contrast_family_on_synthetic_subjects():
    import pytest
    from protocol_v3 import ARMS
    from stats_v3 import BINARY, CONTRASTS, DRAWS, contrasts

    row = {
        "paraphrase": [0.5] * 8,
        "flips": [1] * 8,
        "causal": [1] * 8,
        "tokens": [2] * 64,
        "nll": [1.0] * 64,
        "hit_counts": [1] * 8,
    }
    arms = dict.fromkeys([*ARMS, "combined_050"], row)
    arms["early_opt"] = {**row, "hit_counts": [2] * 8}
    result = contrasts(arms, 8, [1] * 8)
    assert DRAWS == 10000 and set(result) == set(CONTRASTS)
    assert result["route_bounded"]["mcnemar"][BINARY[0]]["wins"] == 8
    assert result["route_bounded"]["mcnemar"][BINARY[1]]["wins"] == 0
    assert result["interaction"][BINARY[0]]["estimate"] == 1
    with pytest.raises(ValueError):
        contrasts(arms, 16, [1] * 16)
