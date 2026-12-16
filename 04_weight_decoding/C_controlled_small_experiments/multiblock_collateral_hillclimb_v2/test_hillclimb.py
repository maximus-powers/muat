from hill_protocol import choose, windows


def test_selection_enforces_joint_constraints_with_positive_fallback():
    rows = [
        {"loeo": 0, "anchor_ppl": 90, "paraphrase": 1},
        {"loeo": 0.25, "anchor_ppl": 104, "paraphrase": 0},
        {"loeo": 0.9, "anchor_ppl": 123, "paraphrase": 1},
        {"loeo": 0.5, "anchor_ppl": 120, "paraphrase": 0.25},
    ]
    assert choose(rows, 100, 0.5, 1.2) == (3, "feasible")
    assert choose(rows[:3], 100, 0.5, 1.2) == (1, "no_feasible_candidate")
    assert choose(rows[:1], 100, 0.5, 1.2) == (0, "no_positive_loeo")


def test_covariance_windows_unique():
    assert len(set(windows())) == len(windows()) >= 256


def test_target_boundary_checks_whole_continuation():
    import pytest
    from hill_protocol import target_id

    ids = {" blue": [5], "X": [4], "X blue": [4, 5], "Y": [3], "Y blue": [7, 5]}
    assert target_id(ids.get, "X", " blue") == 5
    with pytest.raises(ValueError):
        target_id(ids.get, "Y", " blue")


def test_live_second_key_follows_capped_weight_and_base_is_restored():
    import sys
    from pathlib import Path

    import torch
    from weight_editing.context_damped_multiblock import DampedMetric

    sys.path.insert(
        0,
        str(
            Path(__file__).resolve().parent.with_name("multiblock_editing_and_merging")
        ),
    )
    try:
        from contexts import Panel
        from models import LM
    finally:
        sys.path.pop(0)

    class LinearLM(LM):
        def __init__(self):
            self.layers = [torch.nn.Linear(1, 1, bias=False) for _ in range(2)]
            for layer in self.layers:
                layer.weight.data.fill_(1.0)

        def ids(self, text):
            return [1]

        def hidden(self, ids, mask):
            return self.layers[1](self.layers[0](ids.float().unsqueeze(-1)))

    panel = Panel.__new__(Panel)
    panel.lm = LinearLM()
    panel.target = torch.tensor([[1.0]], dtype=torch.double)
    panel.prompts = ["a"]
    # Q = 1/2. First proposal is 1/3, capped to 1/4. Next key is 1.25.
    m = DampedMetric.fit(torch.ones(1, 1, dtype=torch.double), 1.0)
    weights = panel.fit_live((0,), {0: (m, 1.0), 1: (m, 4.0)}, False, 0.25)
    torch.testing.assert_close(weights[0], torch.tensor([[1.25]]))
    expected = 1 + 0.75 * 1.25 / (1.25**2 + 8)
    torch.testing.assert_close(weights[1], torch.tensor([[expected]]))
    assert all(
        layer.weight.item() == 1 and not layer._forward_hooks
        for layer in panel.lm.layers
    )


def test_frozen_sources_selection_and_replay():
    import hashlib
    import json
    import math
    from pathlib import Path

    here = Path(__file__).resolve().parent
    old = here.with_name("multiblock_editing_and_merging")
    freeze = here / "frozen_track4b_manifest.json"
    digest = hashlib.sha256(freeze.read_bytes()).hexdigest()
    assert digest == (here / "frozen_track4b_manifest.sha256").read_text().split()[0]
    manifest = json.loads(freeze.read_text())
    assert manifest["covariance_windows"] == windows()
    for path, expected in manifest["sources"].items():
        assert (
            hashlib.sha256((here.parents[2] / path).read_bytes()).hexdigest()
            == expected
        )
    for repo, model in manifest["models"].items():
        edit = model["editing"]
        assert choose(edit["grid"], edit["base_ppl"], 0.5, 1.2) == (
            edit["chosen"],
            edit["status"],
        )
        best = edit["grid"][edit["chosen"]]
        assert edit["anchor_tokens"] > 8192
        filename = repo.split("/")[1] + ".json"
        result = json.loads((here / filename).read_text())
        original = json.loads((old / filename).read_text())
        assert result["freeze_sha256"] == digest
        for size in (8, 16, 32):
            group = [r for r in result["edits"] if r["size"] == size]
            prior = [r for r in original["edits"] if r["size"] == size]
            assert group[:3] == [prior[0], prior[1], prior[3]]
            assert [r["arm"] for r in group[3:]] == manifest["edit_arms"]
            for i, row in enumerate(group[3:]):
                data = row["items"]
                assert len(data["nll"]) == len(data["tokens"]) == 64
                assert len(data["paraphrase"]) == len(data["causal"]) == size
                assert data["causal"] == [
                    miss and flip and not omit
                    for miss, flip, omit in zip(
                        row["base_misses"],
                        data["flips"],
                        data["omitted_hits"],
                        strict=True,
                    )
                ]
                if i >= 2:
                    assert len(data["relative_steps"]) == size + 1
                    for steps in data["relative_steps"]:
                        assert len(steps) == len(edit["fixed"]["blocks"])
                        assert max(steps) <= best["rho"]
                if i % 2:
                    opt = row["optimization"]
                    assert all(
                        a <= b
                        for a, b in zip(
                            opt["best_nll"], opt["initial_nll"], strict=True
                        )
                    )
        for arm, grid in model["merging"]["grid"].items():
            assert len(grid) == 4
            assert model["merging"]["chosen"][arm] == min(
                range(4), key=lambda i: grid[i]["mean"]
            )
        rows = result["merges"]
        assert math.isclose(rows[4]["norm"], rows[-1]["norm"], rel_tol=1e-6)
        for r in rows:
            assert r["mean"] == (r["a"] + r["b"]) / 2
            assert r["absolute_gap"] == abs(r["anchor_ppl"] - rows[0]["anchor_ppl"])


def test_new_bootstraps_keep_paired_edit_indices():
    import json
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.with_name("multiblock_editing_and_merging")))
    try:
        from scoring import summarize
    finally:
        sys.path.pop(0)

    freeze = json.loads((here / "frozen_track4b_manifest.json").read_text())
    cfg = freeze["settings"]
    for repo in freeze["models"]:
        rows = json.loads((here / (repo.split("/")[1] + ".json")).read_text())["edits"]
        for size in cfg["sizes"]:
            group = [r for r in rows if r["size"] == size]
            for i, row in enumerate(group[3:], 3):
                for ref in group[:i]:
                    assert row["paired"][ref["arm"]] == summarize(
                        row["items"],
                        ref["items"],
                        cfg["bootstrap_draws"],
                        cfg["seed"] + size,
                    )
