"""Exercise the real compiler and streamer on a small randomly initialized Qwen2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from behavioral_algebra.pareto import NaturalStopMetrics
from transformers import Qwen2Config, Qwen2ForCausalLM
from weight_decoding.realistic_harness_contract import MERGE_METHODS, Receipt

from pilot import harness
from pilot.capture import admitted, batch, trace
from pilot.compiler import fit, target
from pilot.custody import A, B
from pilot.frontier import digest, streamed
from pilot.panel import banks, screen, trajectory
from pilot.replay import BANK_SHA256, screen_complete

HERE = Path(__file__).resolve().parent


class Tokenizer:
    eos_token_id = 1
    pad_token_id = 0
    chat_template = "native"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str:
        assert not tokenize and add_generation_prompt and messages[0]["role"] == "user"
        return "user " + messages[0]["content"] + " assistant"

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [sum(map(ord, word)) % 61 + 2 for word in text.split()]


def tiny() -> Any:
    torch.manual_seed(3)
    return Qwen2ForCausalLM(
        Qwen2Config(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=48,
            vocab_size=64,
        )
    ).eval()


def test_shards(tmp_path: Path) -> None:
    model = tiny()
    model.save_pretrained(tmp_path, max_shard_size="16KB")
    hashes = {f.name: digest(f) for f in tmp_path.glob("*.safetensors")}
    assert len(hashes) > 1
    pairs = [trajectory(i) for i in range(5)]
    ids, mask = batch(Tokenizer(), pairs)
    result = streamed(tmp_path, hashes, model.config, ids, mask, "cpu")
    expected = torch.tensor([sum(v) / len(v) for v in trace(model, Tokenizer(), pairs)])
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
    hashes[next(iter(hashes))] = "0" * 64
    with pytest.raises(ValueError, match="digest"):
        streamed(tmp_path, hashes, model.config, ids, mask, "cpu")


@pytest.mark.parametrize("blueprint", [True, False])
def test_fit(blueprint: bool) -> None:
    model = tiny()
    vocab = model.model.embed_tokens.weight.clone()
    layer = model.model.layers[-1]
    module = layer.mlp.down_proj if blueprint else layer.self_attn.o_proj
    old = module.weight.clone()
    fit(model, Tokenizer(), torch.full((256,), -4.0), blueprint=blueprint)
    assert torch.equal(model.model.embed_tokens.weight, vocab)
    assert torch.isfinite(module.weight).all() and not torch.equal(module.weight, old)


def test_targets() -> None:
    donors = torch.stack([torch.full((320,), -4.0), torch.full((320,), -3.0)])
    a, b = torch.full((320,), -1.0), torch.full((320,), -0.25)
    assert target(donors, a, b, "compiled").eq(-2.25).all()
    assert target(donors, a, b, "global_convex").eq(-3.5).all()
    assert target(donors, a, b, "champion").eq(-3).all()


def test_gates() -> None:
    base = (1.0, NaturalStopMetrics(64, 0.8, 0.05))
    assert admitted(base, (1.005, NaturalStopMetrics(64, 0.79, 0.05)))
    for other in [
        (1.006, base[1]),
        (1.0, NaturalStopMetrics(64, 0.8, 0.051)),
        (1.0, NaturalStopMetrics(64, 0.78, 0.05)),
        (1.0, NaturalStopMetrics(63, 0.8, 0.05)),
    ]:
        assert not admitted(base, other)
    low = (1.0, NaturalStopMetrics(64, 0.45, 0.0))
    assert not admitted(low, low)
    from pilot.policy import FLOORS, stock_sanity

    stock_sanity(FLOORS.copy(), FLOORS.copy())
    for task, floor in FLOORS.items():
        if floor:
            with pytest.raises(RuntimeError):
                stock_sanity({**FLOORS, task: 0}, FLOORS)
        with pytest.raises(RuntimeError):
            stock_sanity({**FLOORS, task: float("nan")}, FLOORS)


def test_banks() -> None:
    assert len({v for group in banks().values() for v in group}) == 448
    with pytest.raises(RuntimeError):
        screen("leaderboard_bbh", 1)
    with pytest.raises(ValueError):
        screen_complete({})
    pins = json.loads((HERE / "pilot/models.json").read_text())
    assert len(pins) == 14
    assert all(len(r["revision"]) == 40 and r["weights"] for r in pins.values())


def test_harness(tmp_path: Path) -> None:
    tiny().save_pretrained(tmp_path)
    assert len(harness.TASKS) == 12
    for task in harness.TASKS:
        argv = harness.plan(tmp_path, task, tmp_path / "out" / task).cli_argv
        assert "--resume=False" not in argv and "\n\n" not in " ".join(argv)
        if task in harness.SHOTS:
            assert {"--apply_chat_template", "until=[]", "max_gen_toks=2048"} <= set(
                argv
            )
        elif task in ("humaneval", "mbpp"):
            assert argv[2] == "evalplus.evaluate" and "--samples" in argv
        elif task == "bigcodebench":
            assert {"--root", "--max_new_tokens", "2048", "hard"} <= set(argv)
        elif task == "livecodebench":
            assert {
                "--start_date",
                "--end_date",
                "--max_tokens",
                "2048",
                "--custom_output_path",
                "--model_repr",
            } <= set(argv)
        else:
            assert argv[3] == task + "|0" and "max_new_tokens:2048" in argv[2]
    for size in ("3B", "7B"):
        assert {
            p.stem for p in (HERE / "mergekit" / size).glob("*.yaml")
        } == MERGE_METHODS


def test_distinct_workspaces(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen = []

    def fake(op: Any, raw: Path) -> Receipt:
        seen.append(Path.cwd())
        return Receipt(op.upstream_package, "test", op.cli_argv, "0" * 64)

    monkeypatch.setattr(harness, "execute", fake)
    for arm in ("stock", "compiled"):
        folder = tmp_path / arm / "model"
        tiny().save_pretrained(folder)
        harness.evaluate(folder, "livecodebench", tmp_path / (arm + ".log"))
        with pytest.raises(FileExistsError):
            harness.evaluate(folder, "livecodebench", tmp_path / (arm + ".log"))
    assert len(set(seen)) == 2


def test_incomplete_screen_never_starts_work(tmp_path: Path) -> None:
    from pilot.comparisons import launch_merges
    from pilot.development import launch_models
    from pilot.freeze import freeze
    from pilot.open_run import launch_score

    study = tmp_path / HERE.name
    (study / "results").mkdir(parents=True)
    report = {
        key: {
            "count": 1,
            "input_sha256": "0" * 64,
            "max_sim": 0.1,
            "claims": 0,
            "overlaps": {
                k + "_overlap_count": 0 for k in ("exact", "ngram", "verbatim50", "ast")
            },
        }
        for key in harness.TASKS
    }
    report["leaderboard_bbh"] = {"error": "MissingDataset"}
    (study / "results" / "prompt_screen.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="leaderboard_bbh"):
        launch_models(study, tmp_path / "canaries.json")
    with pytest.raises(ValueError, match="leaderboard_bbh"):
        launch_merges(study)
    with pytest.raises(ValueError, match="leaderboard_bbh"):
        launch_score(study, "3B", "math_500")
    with pytest.raises(ValueError, match="leaderboard_bbh"):
        freeze(study)
    assert not (study / "dev_freeze_manifest.json").exists()
    assert not (study / "scorer_binding.json").exists()


def test_paired_inference() -> None:
    from pilot.paired import paired

    stock = {str(k): 0.0 for k in range(6)}
    edited = dict.fromkeys(stock, 1.0)
    assert paired(stock, edited)["sign_p"] == 0.03125
    assert paired(stock, edited)["bootstrap_95"] == [1.0, 1.0]
    assert paired(stock, stock)["sign_p"] == 1.0
    with pytest.raises(ValueError):
        paired(stock, {"missing": 1.0})


def test_bbh_inventory() -> None:
    from pilot.panel import SOURCES

    spec = json.loads(SOURCES.read_text())["leaderboard_bbh"]
    assert spec["dataset"] == "SaylorTwift/bbh"
    assert len(set(spec["files"])) == 24
    assert harness.SHOTS["leaderboard_bbh"] == 3


def test_item_extraction() -> None:
    from pilot.paired import sample_items

    sample = {"doc_hash": "4" * 64, "acc_norm": 1}
    assert sample_items("leaderboard_bbh", {"a": [sample]}) == {"4" * 64: 1.0}
    with pytest.raises(ValueError):
        sample_items("leaderboard_bbh", {"a": [sample], "b": [sample]})


def test_package_inventory_without_git(tmp_path: Path) -> None:
    from pilot.replay import package_hashes

    path = tmp_path / "04_weight_decoding/weight-decoding/src/m.py"
    path.parent.mkdir(parents=True)
    path.write_text("a=1")
    inventory = package_hashes(tmp_path)
    path.write_text("a=2")
    assert package_hashes(tmp_path) != inventory


def test_semantic_gate() -> None:
    row = {
        "count": 3,
        "bank_sha256": BANK_SHA256,
        "claims": 0,
        "max_sim": 0.1,
        "dense_max_sim": 0.49,
        "tokenizers": 3,
        "token_overlap_count": 0,
        "encoder": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "input_sha256": "f" * 64,
        "overlaps": {
            n + "_overlap_count": 0 for n in ("ast", "ngram", "verbatim50", "exact")
        },
    }
    report = {name: dict(row) for name in harness.TASKS}
    screen_complete(report)
    for field, value in [
        ("dense_max_sim", 0.5),
        ("token_overlap_count", 1),
        ("tokenizers", 2),
    ]:
        report["leaderboard_bbh"] = {**row, field: value}
        with pytest.raises(ValueError, match="leaderboard_bbh"):
            screen_complete(report)


def test_canaries_follow_task_inventory() -> None:
    from pilot.capture import gaps

    pairs = {task: ([-1.0], [-1.0]) for task in harness.TASKS}
    assert gaps("donor", pairs) == dict.fromkeys(harness.TASKS, 0.0)
    pairs["leaderboard_bbh"] = ([-1.0], [-4.0])
    assert gaps("donor", pairs)["leaderboard_bbh"] == 3
    del pairs["leaderboard_bbh"]
    with pytest.raises(ValueError, match="Missing"):
        gaps("donor", pairs)


def test_bound_synthetic_panel() -> None:
    import hashlib

    assert (
        hashlib.sha256(json.dumps(banks(), sort_keys=True).encode()).hexdigest()
        == BANK_SHA256
    )


def test_screened_panel_and_quarantine() -> None:
    from pilot.replay import check_measurements, read

    report = read(HERE / "results" / "prompt_screen.json")
    screen_complete(report)
    assert sum(row["count"] for row in report.values()) == 25471
    with pytest.raises(ValueError, match="Incomplete model panel"):
        check_measurements(HERE, {}, report)
    rejected = read(HERE / "results" / "original_prompt_screen.json")
    assert sum(row["dense_max_sim"] >= 0.5 for row in rejected.values()) == 7
    with pytest.raises(ValueError):
        screen_complete(rejected)


def test_canary_disjoint_open_indices() -> None:
    from pilot.canaries import RENAMES, rename
    from pilot.open_lm import indices

    assert len(indices("leaderboard_bbh")) == 11
    assert len(indices("leaderboard_musr")) == 3
    assert RENAMES["ifeval"][0] not in indices("ifeval")["ifeval"]
    assert 0 not in indices("leaderboard_bbh").get(
        "leaderboard_bbh_tracking_shuffled_objects_five_objects", []
    )
    with pytest.raises(ValueError):
        rename("ifeval", "Camilla and Daniela")


def test_sampling_margins() -> None:
    import math

    from pilot.confirmation import margin_floor

    for n in (8, 16):
        assert margin_floor(0.75, n) == 0
    for p in (79 / 192, 90 / 192, 101 / 192, 1.0):
        limit = margin_floor(p, 192)
        assert 0 < limit <= 0.65 * p
        assert limit <= p - 3.5 * math.sqrt(p * (1 - p) / 192)
    assert margin_floor(0.0, 192) == 0.0
    assert margin_floor(4 / 8, 8, 1000) == 0
    assert margin_floor(5 / 8, 8, 1000) > 0
    assert margin_floor(1.0, 8, 16) == 0
    assert margin_floor(0.75, 24) > 0
    with pytest.raises(ValueError):
        margin_floor(1.0, 0)


@pytest.mark.parametrize("name", [A, B])
def test_independent_export(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    from pilot.confirmation import verify_export
    from pilot.custody import canonical, key, sha

    monkeypatch.delenv("MUAT_CLAIM_COMMITMENT_SHA256", raising=False)
    study = tmp_path / name
    binding = "a" * 64
    assert verify_export(study, binding, {}) is None
    folder = study / "results" / "stage2"
    folder.mkdir(parents=True)
    claim = {
        "key": key(name),
        "binding_sha256": binding,
        "owner_id": "in-test",
        "call_id": "fc-test",
        "authorization_sha256": "e" * 64,
    }
    digest = hashlib.sha256(canonical(claim)).hexdigest()
    (folder / "claim.json").write_bytes(canonical(claim))
    (folder / "lock.json").write_bytes(canonical({**claim, "claim_sha256": digest}))
    data = {
        "heldout_counts": {"aime24": 1},
        "open": {"3B": {"aime24": {"items": {"first": 1}}}},
        "checkpoints": {},
    }
    held = {"3B": {"aime24": {"items": {"second": 0}}}}
    path = folder / "measurements.json"
    path.write_bytes(
        canonical(
            {"stage": 2, "checkpoints": {}, "heldout": held, "claim_sha256": digest}
        )
    )
    with pytest.raises(PermissionError):
        verify_export(study, binding, data)
    anchor = study / "heldout_commitment.sha256"
    anchor.write_text(
        hashlib.sha256(
            canonical({p.name: sha(p) for p in folder.iterdir()})
        ).hexdigest()
    )
    assert verify_export(study, binding, data) == held
    with pytest.raises(ValueError, match="reused"):
        verify_export(study, binding, dict(data, open=held))
    path.write_bytes(b"{}")
    with pytest.raises(PermissionError, match="commitment"):
        verify_export(study, binding, data)


def test_local_quarantine_boundary() -> None:
    from pilot.policy import FLOORS, MERGES, SIZES, eligibility, matrix

    gaps = {"a": dict.fromkeys(FLOORS, 0.0), "b": dict.fromkeys(FLOORS, 0.0)}
    gaps["b"]["ifeval"] = 2.0
    assert set(eligibility(["a"], gaps).values()) == {"eligible"}
    row = eligibility(["a", "b"], gaps)
    assert [k for k, v in row.items() if v == "quarantined_mink"] == ["ifeval"]
    gaps["b"]["ifeval"] = float("nan")
    with pytest.raises(ValueError):
        eligibility(["a", "b"], gaps)
    evidence = matrix()
    for size in SIZES:
        for arm in (
            *MERGES,
            "r1_only",
            "global_convex",
            "champion",
            "same_size_champion",
            "compiled",
        ):
            excluded = {
                k
                for k, v in evidence[size + "/" + arm].items()
                if v == "quarantined_mink"
            }
            expected = set() if arm == "same_size_champion" else {"ifeval"}
            if arm == "compiled":
                expected.update(("minerva_math", "math_500"))
            assert excluded == expected


def test_instance_templates() -> None:
    from pilot.instances import instance, navigation

    assert (
        navigation(
            "If you follow these instructions, do you return to the starting point? Take 4 steps.\nOptions:\n- Yes\n- No"
        )
        == "Take 4 steps."
    )
    assert (
        instance(
            "leaderboard_musr",
            "Which location is the most likely place Clara would look to find the pen given the story?",
        )
        == "Clara the pen"
    )
    assert (
        instance(
            "bigcodebench",
            "Check a file.\nYou should write self-contained code starting with:\nimport os",
        )
        == "Check a file.\n\nimport os"
    )
    assert (
        instance("livecodebench", "Sample Input 1\n123\nSample Output 1\n7")
        == "\n123\n\n7"
    )


def test_split_integrity() -> None:
    from pilot.custody import sha
    from pilot.replay import counts, read

    split = read(HERE / "pilot/split.json")
    evidence = read(HERE / "results/split_audit.json")
    assert evidence["split_sha256"] == sha(HERE / "pilot/split.json")
    assert sum(counts("open").values()) == 336
    assert sum(counts("reserved").values()) == 330
    for subs in split.values():
        for row in subs.values():
            assert set(row["open"]).isdisjoint(row["reserved"])
    for k in ("cross_split", "cross_version"):
        assert evidence[k]["max_cosine"] < 0.85
        assert all(
            evidence[k][x] == 0
            for x in ("token8", "word8", "ast", "verbatim50", "exact")
        )


def test_bbh_header_list_and_body_are_independent() -> None:
    from pilot.instances import BBH_HEADERS, instances

    for task, header in BBH_HEADERS.items():
        values = [header + "shared variable text " + str(i) for i in range(2)]
        assert instances(values, {task: [0, 1]}) == [
            "shared variable text 0",
            "shared variable text 1",
        ]
        with pytest.raises(ValueError, match="header"):
            instances(["different header"], {task: [0]})
    assert instances(["The red pen", "The blue pen"], {"unknown": [0, 1]}) == [
        "The red pen",
        "The blue pen",
    ]


def test_native_minerva_score() -> None:
    from pilot.paired import sample_items

    log = {"task": [{"doc_hash": "1" * 64, "math_verify": 1, "exact_match": 0}]}
    assert sample_items("minerva_math", log) == {"1" * 64: 1.0}
    assert sample_items("mmlu_pro", log) == {"1" * 64: 0.0}


def test_shared_source_inventories() -> None:
    from pilot.observations import verify_runs
    from pilot.policy import FRONTIER
    from pilot.replay import read, split_audit

    verify_runs(HERE)
    split_audit(HERE)
    frontier = read(HERE / "results/frontier_sources.json")
    specs = read(HERE / "pilot/models.json")
    pins = read(HERE / "pilot/frontier_hashes.json")
    assert set(frontier) == set(FRONTIER)
    for donor, row in frontier.items():
        assert row["sha256"] == pins[donor]
        assert row["revision"] == specs[donor]["revision"]
        assert {
            k: v for k, v in row["files"].items() if k.endswith(".safetensors")
        } == specs[donor]["weights"]
