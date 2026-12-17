"""Offline adapter, quarantine and post-export tests using disposable inputs."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(
    1,
    str(
        Path(__file__).resolve().parent.parent
        / "pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness"
    ),
)
from pilot.custody import canonical, sha
from pilot.replay import read

from admission import DONORS, REUSE
from collect import light_rows, lm_items
from evidence import verify
from execution import authorization
from heldout import CAP, EOS, reconstruct
from reserved import code_map, group_plan, light_map, plan, shuffled
from test_replay import fixture_tree, synthetic_export, synthetic_freeze, trace_fixture

HERE = Path(__file__).resolve().parent


@pytest.mark.parametrize(
    "bad",
    [
        "human:12345678-1234-4abc-7abc-123456789abc",
        "human:12345678-1234-4ABC-8abc-123456789abc",
        "human:12345678-1234-1abc-8abc-123456789abc",
        "in-worker",
        "",
    ],
)
def test_provenance(bad: str) -> None:
    with pytest.raises(PermissionError):
        authorization(bad)


def test_reserved_plan() -> None:
    data = read(HERE / "dev_freeze_manifest.json")
    stock = plan(data, "1.5B")
    counts = {t: sum(map(len, groups.values())) for t, groups in stock.items()}
    assert sum(counts.values()) == 293 and counts["leaderboard_bbh"] == 60
    assert counts["minerva_math"] == 56 and counts["leaderboard_musr"] == 24
    assert counts["mmlu_pro"] == 112 and counts["aime24"] == 1
    assert not {"aime25", "livecodebench"} & stock.keys()
    assert all(
        not set(ids) & set(data["split"][t][sub]["open"])
        for t, groups in stock.items()
        for sub, ids in groups.items()
    )
    assert {(arm, t) for arm in DONORS for t in stock if t not in plan(data, arm)} == {
        ("1.5B/" + k, "ifeval")
        for k in ("champion", "compiled", "global_convex", "r1_only")
    } | {("1.5B/compiled", "math_500"), ("1.5B/compiled", "minerva_math")}
    assert sum(len(plan(data, arm)) for arm in REUSE) == 9
    assert "math_500" not in group_plan(data, "1.5B/compiled", "lighteval")
    with pytest.raises(ValueError, match="rescored"):
        group_plan(data, "1.5B/champion", "code")


def test_light_selection_and_identity() -> None:
    ids = [2, 9]
    prompts = [f"synthetic {i}" for i in range(30)]
    expected = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
    mapping = light_map(prompts, ids, expected)
    order = shuffled(ids)
    metric = {"pass@k:k=1": 1}
    rows = [
        {"doc": {"query": "prefix\n\n" + prompts[i] + "\n"}, "metric": metric}
        for i in order
    ]
    receipt = {"task": "aime25", "metrics": [metric, metric]}
    assert light_rows(rows, receipt, order, mapping) == {"aime25/2": 1, "aime25/9": 1}
    with pytest.raises(ValueError, match="identity"):
        light_rows(rows[::-1], receipt, order, mapping)
    with pytest.raises(ValueError, match="selection"):
        light_rows(rows[:1], receipt, order, mapping)
    with pytest.raises(ValueError, match="drift"):
        light_map(prompts[::-1], ids, expected)


def test_minerva_metrics_and_identity(tmp_path: Path) -> None:
    name = "minerva_math_algebra"
    log = tmp_path / f"samples_{name}_run.jsonl"
    log.write_bytes(
        canonical(
            {"doc_id": 13, "doc_hash": "a" * 64, "math_verify": 1, "exact_match": 0}
        )
    )
    receipt = {
        "task": "minerva_math",
        "version": "0.4.13",
        "logs": {log.name: sha(log)},
        "items": {"a" * 64: 1},
        "score": 1,
    }
    selection = {name: {"open": [1], "reserved": [13]}}
    items, exact = lm_items(tmp_path, receipt, selection, "reserved")
    assert items == {name + "/13": 1} and exact == {name + "/13": 0}
    with pytest.raises(ValueError, match="selection"):
        lm_items(tmp_path, receipt, {name: {"reserved": [1]}}, "reserved")
    log.write_bytes(b"{}")
    with pytest.raises(ValueError, match="log drift"):
        lm_items(tmp_path, receipt, selection, "reserved")


def test_code_positions() -> None:
    subset = canonical([{"question_id": "b"}, {"question_id": "a"}])
    assert code_map("livecodebench", subset, [82, 83]) == {
        "a": "livecodebench/83",
        "b": "livecodebench/82",
    }
    rows = canonical({"task_id": "id39"}) + canonical({"task_id": "id2"})
    assert code_map("bigcodebench", rows, [10, 19]) == {
        "id39": "bigcodebench/10",
        "id2": "bigcodebench/19",
    }
    with pytest.raises(ValueError):
        code_map("mbpp", rows, [16])


@pytest.mark.parametrize("n,k", [(8, 3), (3, 1), (6, 5), (8, 0)])
def test_evalplus_statuses(n: int, k: int) -> None:
    from evalplus_open import check_display, item_scores

    ids = list(map(str, range(n)))
    rows = {
        s: [{"base_status": "pass", "plus_status": "pass" if i < k else "fail"}]
        for i, s in enumerate(ids)
    }
    items = item_scores({"eval": rows}, ids)
    assert sum(items.values()) / len(items) == k / n
    check_display(f"pass@1: 1.000\npass@1:\t{k / n:.3f}\n", items)
    with pytest.raises(ValueError, match="display"):
        check_display("pass@1: 0.111", items)
    rows["0"][0]["plus_status"] = "unknown"
    with pytest.raises(ValueError):
        item_scores({"eval": rows}, ids)


def test_private_vocabulary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pilot.custody import verify_checkpoint

    import evalplus_open

    source = tmp_path / "sources/1.5B/vocab.json"
    source.parent.mkdir(parents=True)
    vocab = {"one": 1}
    source.write_bytes(canonical(vocab))
    monkeypatch.setattr(evalplus_open, "NATIVE_VOCAB", sha(source))
    ckpt = tmp_path / "merge"
    ckpt.mkdir()
    (ckpt / "config.json").write_bytes(b"{}")
    (ckpt / "model.safetensors").write_bytes(b"weights")
    (ckpt / "tokenizer.json").write_bytes(canonical({"model": {"vocab": vocab}}))
    files = {f.name: sha(f) for f in ckpt.iterdir()}
    private = evalplus_open.decoder_checkpoint(tmp_path, ckpt, files, tmp_path)
    assert private != ckpt and read(private / "vocab.json") == vocab
    verify_checkpoint(ckpt, files)
    source.write_bytes(canonical({"two": 2}))
    with pytest.raises(ValueError, match="vocabulary"):
        evalplus_open.decoder_checkpoint(tmp_path, ckpt, files, tmp_path)
    monkeypatch.setattr(evalplus_open, "NATIVE_VOCAB", sha(source))
    with pytest.raises(ValueError, match="vocabulary"):
        evalplus_open.decoder_checkpoint(tmp_path, ckpt, files, tmp_path)
    (ckpt / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checkpoint drift"):
        evalplus_open.decoder_checkpoint(tmp_path, ckpt, files, tmp_path)


def test_retention_reconstruction() -> None:
    from behavioral_algebra.pareto import evaluate_natural_stop_rollouts

    raw = trace_fixture({})
    raw["generations"][0]["token_ids"] = [9] * CAP
    expected = evaluate_natural_stop_rollouts(
        [r["token_ids"] for r in raw["generations"]], eos_token_id=EOS
    )
    result = reconstruct(raw)
    assert result["ppl"] == math.exp(1.5)
    assert result["rollouts"]["eos_count"] == 63
    assert result["rollouts"]["repetition_rate"] == expected.repetition_rate
    raw["generations"][1]["token_ids"] = [EOS, 1]
    with pytest.raises(ValueError, match="natural stop"):
        reconstruct(raw)


def test_reanchored_retention_tamper(tmp_path: Path) -> None:
    study = fixture_tree(tmp_path)
    data = synthetic_freeze(study)
    synthetic_export(study, data)
    folder = study / "results/stage2"
    path = folder / "measurements.json"
    obj = read(path)
    obj["G_heldout"]["3B"]["passages"][0]["log_probs"][0] = -11
    path.write_bytes(canonical(obj))
    from evidence import digest

    (study / "heldout_commitment.sha256").write_text(
        digest({p.name: sha(p) for p in folder.iterdir()})
    )
    with pytest.raises(ValueError, match="retention"):
        verify(study)


def test_mbpp_delimiter_screen() -> None:
    from evalplus_open import RELEASES
    from mbpp_audit import unwrap

    body = "Describe a function.\nassert example(1) == 2"
    assert unwrap('"""\n' + body + '\n"""') == body
    report = read(HERE / "results/mbpp_screen.json")
    assert report["release_sha256"] == RELEASES["mbpp"][2]
    assert (
        report["description_sha256"]
        == read(HERE / "results/prompt_screen.json")["mbpp"]["input_sha256"]
    )
    assert report["release"] == [[[6, 16, 1]]] * 3
    assert report["unwrapped"] == report["descriptions"] == [[], [], []]
    assert report["count"] == 378 and report["token_overlap_count"] == 0
    assert max(report["dense_max_sim"], report["lexical"]["max_sim"]) < 0.50
    assert all(v == 0 for k, v in report["lexical"].items() if k.endswith("_count"))


@pytest.mark.parametrize("backend", ["hf", "vllm"])
def test_grouped_lm_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    import importlib.metadata
    import subprocess
    from types import SimpleNamespace
    from typing import Any

    import huggingface_hub
    import modal
    import pilot

    from batch_lm import run_lm
    from reserved import reconstruct_task

    data = read(HERE / "dev_freeze_manifest.json")
    selection = {
        t: groups
        for t, groups in group_plan(data, "1.5B", "lm_eval").items()
        if t.startswith("leaderboard_") == (backend == "hf")
    }
    ckpt = tmp_path / "model"
    ckpt.mkdir()
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        (ckpt / name).write_bytes(name.encode())
    files = {p.name: sha(p) for p in ckpt.iterdir()}
    data["checkpoints"]["1.5B"] = files
    sources = read(Path(pilot.__file__).with_name("sources.json"))
    revisions = {s["dataset"]: s["revision"] for s in sources.values()}
    monkeypatch.setattr(
        huggingface_hub.HfApi,
        "dataset_info",
        lambda self, dataset: SimpleNamespace(sha=revisions[dataset]),
    )
    monkeypatch.setattr(modal, "current_function_call_id", lambda: "fc-fixture")
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        {"lm_eval": "0.4.13", "datasets": "4.8.5"}.__getitem__,
    )

    def simulate(cmd: list[str], **options: Any) -> SimpleNamespace:
        assert cmd[:4] == ["lm_eval", "run", "--model", backend]
        requested = json.loads(cmd[cmd.index("--samples") + 1])
        assert requested == {s: ids for t in selection.values() for s, ids in t.items()}
        output = Path(cmd[cmd.index("--output_path") + 1])
        output.mkdir()
        for group, ids in requested.items():
            with (output / f"samples_{group}_run.jsonl").open("xb") as f:
                for i in ids:
                    f.write(
                        canonical(
                            {
                                "doc_id": i,
                                "doc_hash": hashlib.sha256(
                                    f"{group}/{i}".encode()
                                ).hexdigest(),
                                "math_verify": 1,
                                "exact_match": 0,
                                "acc_norm": 1,
                                "prompt_level_strict_acc": True,
                            }
                        )
                    )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", simulate)
    scores = run_lm("1.5B", ckpt, files, backend, selection, tmp_path)
    for task, groups in selection.items():
        row = reconstruct_task(
            tmp_path / task / "fc-fixture", data, "1.5B", task, {}, "fc-fixture"
        )
        assert row["items"].keys() == {
            f"{g}/{i}" for g, ids in groups.items() for i in ids
        }
        assert scores[task] == (0 if task == "mmlu_pro" else 1)
        if task == "minerva_math":
            assert (
                row["metric"] == "math_verify" and sum(row["exact_match"].values()) == 0
            )


def test_large_worker_transfer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import modal

    import spool

    class LocalVolume:
        def read_file(self, name: str) -> list[bytes]:
            return [(tmp_path / name).read_bytes()]

    monkeypatch.setattr(modal, "current_function_call_id", lambda: "fc-transfer")
    monkeypatch.setattr(spool, "Path", lambda _: tmp_path)
    payload = {"bigcodebench/generations.json": b"x" * 16384}
    digest = spool.emit(payload)
    assert len(digest) == 64
    from typing import cast

    local = cast(modal.Volume, LocalVolume())
    assert spool.retrieve(local, "fc-transfer", digest) == payload
    (tmp_path / "fc-transfer").write_bytes(b"{}")
    with pytest.raises(ValueError, match="transfer"):
        spool.retrieve(local, "fc-transfer", digest)


def test_bigcodebench_rounding_and_reference(tmp_path: Path) -> None:
    from pilot.custody import canonical

    import bigcode_open

    ids = ["a", "b", "c"]
    rows = {
        k: [{"task_id": k, "status": v}]
        for k, v in zip(ids, ("pass", "fail", "timeout"), strict=True)
    }
    (tmp_path / "bigcodebench_eval_results.json").write_bytes(canonical({"eval": rows}))
    path = tmp_path / "bigcodebench_pass_at_k.json"
    good = {"gt_pass_rate": 1, "failed_tasks": [], "pass@1": 0.333}
    path.write_bytes(canonical(good))
    assert bigcode_open.item_scores(tmp_path, ids) == {"a": 1.0, "b": 0.0, "c": 0.0}
    for change in ({"pass@1": 0.335}, {"gt_pass_rate": 0.75}, {"failed_tasks": ["c"]}):
        path.write_bytes(canonical({**good, **change}))
        with pytest.raises(ValueError):
            bigcode_open.item_scores(tmp_path, ids)


def test_previous_confirmation_cannot_authorize_new_panel() -> None:
    from pilot.custody import B, key

    from evidence import digest
    from execution import KEY, STATE, commitment

    assert KEY == key(B).removesuffix(":stage2") + ":confirmed_panel:stage2"
    assert STATE == Path("confirmed_panel/stage2")
    old = {
        "key": key(B),
        "owner_id": "in-test",
        "call_id": "fc-test",
        "authorization_sha256": "a" * 64,
        "binding_sha256": "b" * 64,
    }
    with pytest.raises(PermissionError):
        commitment(old, "b" * 64, digest(old))
