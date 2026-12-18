from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from banks import read
from collect import resources
from confirmation import IMAGES, setup, worker_images
from score_frozen import ARMS, GROUPS, plan, validate_open
from shard import view


class Recorder:
    def __init__(self) -> None:
        self.options: dict[str, dict[str, Any]] = {}

    def function(self, **options: Any) -> Any:
        self.options[options["name"]] = options
        return lambda f: f

    def read_only(self) -> str:
        return "read-only"

    def uv_pip_install(self, dep: str) -> str:
        return dep


def test_registration_has_no_launch() -> None:
    registry = Recorder()
    functions = {name: registry for name in [*worker_images().values(), "image"]}
    setup(registry, registry, registry, functions)
    assert len(registry.options) == 14 and set(GROUPS) == set(IMAGES)
    assert len(plan(ARMS)) == 196
    for name, opts in registry.options.items():
        assert opts["nonpreemptible"] is True and opts["retries"] == 0
        if name == "coordinator":
            assert opts["max_containers"] == 1
            assert opts["volumes"]["/referee"] == "read-only"
        else:
            assert opts["gpu"] == "L40S"
            assert opts["volumes"]["/cache"] == "read-only"
            assert opts["single_use_containers"]
            if name in ("score_hard", "score_live", "score_plus"):
                assert opts["block_network"] and opts["restrict_modal_access"]


def test_no_dispatch_without_claim(tmp_path: Path) -> None:
    target = tmp_path / "work"
    for claim in ("../escape", "0" * 64):
        with pytest.raises(ValueError):
            view(tmp_path, target, "3B/likelihood", claim)
    assert not target.exists()


def test_offline_inventory() -> None:
    rows = {arm: read(f"results/{arm}.json") for arm in ARMS}
    for name, row in rows.items():
        cfg = row["config"]
        assert row["resources"] == resources(cfg)
        assert cfg["rope_theta"] == 1_000_000
        if "-C" in name:
            assert cfg["num_experts"] in (72, 1032)
            assert row["resources"]["sparse_layers"] == 2
        if name.endswith("-A"):
            assert row["resources"] == rows[name[:2]]["resources"]
    panels = read("split.json")["panels"]
    del rows["3B"]["scores"]["math_500"]
    with pytest.raises(ValueError, match="Incomplete open evaluation"):
        validate_open(rows, panels)


def test_matching_subset_order() -> None:
    mapping = read("row_map.json")
    ids = read("open_ids.json")["lm_eval"]
    for task, subsets in mapping.items():
        flat = []
        for name, indices in subsets.items():
            assert len(ids[task][name]) == len(indices)
            flat.extend(indices)
        assert sorted(flat) == read("split.json")["panels"][task]["open"]


def test_equal_suite_weight_and_pairing() -> None:
    from comparison import paired
    from score_frozen import TASKS

    base = {k: [0, 0] for k in TASKS}
    row = {**base, "aime25": [1, 1], "math_500": [0, 1]}
    result = paired(row, base)
    assert result["macro"] == pytest.approx(100 / 11)
    assert result["delta_pp"] == pytest.approx(100 / 11)
    assert result["paired_se_pp"] == pytest.approx(50 / 11)
    with pytest.raises(ValueError):
        paired({**row, "aime24": [0]}, base)
