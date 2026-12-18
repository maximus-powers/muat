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

    def uv_pip_install(self, dep: list[str]) -> list[str]:
        return dep


def test_registration_has_no_launch() -> None:
    registry = Recorder()
    functions = {name: registry for name in [*worker_images().values(), "image"]}
    setup(registry, registry, registry, functions)
    assert len(registry.options) == 14 and set(GROUPS) == set(IMAGES)
    assert len(plan(ARMS)) == 196
    for name, opts in registry.options.items():
        assert opts["retries"] == 0
        if name == "coordinator":
            assert opts["gpu"] is None and opts["nonpreemptible"] is True
            assert opts["timeout"] == 14400
            assert opts["max_containers"] == 1
            assert opts["volumes"]["/referee"] == "read-only"
        else:
            assert opts["nonpreemptible"] is False
            assert opts["timeout"] == 7200
            assert opts["gpu"] == "L40S"
            assert opts["volumes"]["/cache"] == "read-only"
            assert opts["single_use_containers"]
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


def test_cli_rejects_mixed_modes() -> None:
    from confirmation import main

    for args in (
        [],
        ["--register-and-confirm"],
        ["--check-registration", "--token", "x"],
        ["--check-registration", "--register-and-confirm"],
        ["--preflight", "--token", "x"],
        ["--smoke-ephemeral", "--register-and-confirm"],
        ["--export", "export", "--preflight"],
    ):
        with pytest.raises(SystemExit) as error:
            main(args)
        assert error.value.code == 2


def test_symlinked_virtual_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import sys

    from upstream import environment, evaluator

    directory = tmp_path / "bin"
    directory.mkdir()
    (directory / "python").symlink_to(sys.executable)
    monkeypatch.setattr(sys, "executable", str(directory / "python"))
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setenv("PATH", "/usr/bin")
    for name in ("lighteval", "lm_eval", "bigcodebench.evaluate", "evalplus.evaluate"):
        binary = directory / name
        binary.touch(mode=0o755)
        assert evaluator(name) == str(binary)
    assert environment()["PATH"].split(os.pathsep) == [str(directory), "/usr/bin"]
    with pytest.raises(FileNotFoundError):
        evaluator("missing")


def test_preflight_input_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import confirmation
    import preparation

    class NoCommit:
        def commit(self) -> None:
            raise AssertionError("Committed before download")

        def reload(self) -> None:
            pass

    def fail(*args: Any) -> None:
        raise ConnectionError("Network unavailable")

    monkeypatch.setattr(confirmation, "CACHE", tmp_path)
    monkeypatch.setattr(confirmation, "FROZEN", Path(__file__).resolve().parents[1])
    monkeypatch.setattr(preparation, "inventory", lambda *a: None)
    monkeypatch.setattr(preparation, "materialize", fail)
    with pytest.raises(ConnectionError):
        confirmation.preflight("a" * 64, NoCommit())
    assert not list(tmp_path.iterdir())


def test_prepared_inputs_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import confirmation
    import preparation
    from score_frozen import canonical, sha

    events: list[str] = []

    class Spool:
        def commit(self) -> None:
            events.append("commit")

        def reload(self) -> None:
            events.append("reload")

    def materialize(root: Path, panels: dict[str, Any]) -> dict[str, str]:
        events.append("download")
        (root / "payload").write_bytes(b"data")
        return {"payload": sha(b"data")}

    monkeypatch.setattr(confirmation, "CACHE", tmp_path)
    monkeypatch.setattr(confirmation, "FROZEN", tmp_path)
    monkeypatch.setattr(confirmation, "inspect", lambda root: ({"panels": {}}, {}))
    monkeypatch.setattr(preparation, "inventory", lambda *a: None)
    monkeypatch.setattr(preparation, "materialize", materialize)
    (tmp_path / "confirmation_inputs.json").write_bytes(
        canonical({"payload": sha(b"data")})
    )
    identity = "a" * 64
    confirmation.preflight(identity, Spool())
    confirmation.preflight(identity, Spool())
    assert events == ["download", "commit", "commit", "reload"]
    (tmp_path / "stage2_v2" / "prepared" / identity / "payload").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Corrupt input"):
        confirmation.preflight(identity, Spool())
    assert not (tmp_path / "claims").exists()
    assert not (tmp_path / "stage2_v2" / "claims").exists()


def test_fingerprint_channels() -> None:
    from screen import features

    class Tokens:
        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            return list(range(len(text)))

    text = "def distance(first, second):\n    return (first - second) ** 2 + 1"
    assert {kind for kind, _ in features([Tokens()] * 3, text)} == {
        "full",
        "ast",
        "50",
        "word",
        0,
        1,
        2,
    }
