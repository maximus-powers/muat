"""Synthetic preflight, read-only development replay and recorded score checks."""

import json
from pathlib import Path

import pytest
import torch
from query_pool_decoupling import data as prior
from torch import Tensor

from .. import data, score_frozen, teachers
from .. import experiments as exp
from .. import rpg_arms as rpg
from ..data import Record
from ..refinement_arms import Controls, Result
from . import evaluate_heldout as scorer


def forbidden(*args: object, **kwargs: object) -> None:
    pytest.fail("Sealed resource requested")


@pytest.fixture
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for key in ("CLAIMS", "RESULTS", "STATE", "ARCHIVE"):
        path = tmp_path / key
        path.mkdir()
        monkeypatch.setattr(scorer, key, path)
    monkeypatch.setattr(prior, "read_pixels", forbidden)
    monkeypatch.setattr(scorer, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(scorer, "BINDING", tmp_path / "pins.json")
    monkeypatch.setattr(score_frozen, "verify", lambda: None)
    return tmp_path


def gaussian(start: int) -> tuple[Record, Tensor]:
    rng = torch.Generator().manual_seed(37)
    count = 80 if start == 0 else 20
    centers = torch.randn(count, 64, generator=rng)
    data: Record = {}
    for role, n in (("teacher_fit", 115), ("screen", 30)):
        classes = torch.arange(count).repeat_interleave(n)
        data[role + "_labels"] = (classes + start).cuda()
        data[role] = (
            centers[classes] + 0.15 * torch.randn(len(classes), 64, generator=rng)
        ).cuda()
    tasks = torch.cat([torch.randperm(20, generator=rng) for _ in range(4)]).view(8, 10)
    return data, tasks + (start or 60)


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("seed", [312, 842])
def test_teacher_bit_parity(isolated: Path, deep: bool, seed: int) -> None:
    data, tasks = gaussian(0)
    expected, screen = teachers.train(data, tasks, seed, deep)
    actual, got = scorer.train_heldout_teachers(
        data, tasks, seed, deep, development=True
    )
    assert got == screen and expected.keys() == actual.keys()
    for key, v in expected.items():
        assert torch.equal(v.view(torch.uint8), actual[key].view(torch.uint8))


def test_adapter_fails_closed(isolated: Path) -> None:
    data, tasks = gaussian(80)
    data["screen"].zero_()
    with pytest.raises(ValueError, match="gate"):
        scorer.train_heldout_teachers(data, tasks, 312)
    with pytest.raises(ValueError, match="panel"):
        scorer.train_heldout_teachers(data, tasks - 20, 312)
    data["screen_labels"] = data["screen_labels"][:-1]
    with pytest.raises(ValueError, match="Insufficient"):
        scorer.train_heldout_teachers(data, tasks, 312)


def test_bad_pins_before_claim(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scorer.MANIFEST.write_text("{}")
    approved = "a" * 64
    monkeypatch.setattr(scorer, "FREEZE", approved)
    monkeypatch.setattr(scorer, "digest", lambda p: approved)
    monkeypatch.setattr(scorer, "source_hashes", lambda: {"fixture": "different"})
    scorer.BINDING.write_text(
        json.dumps({"base": scorer.BASE, "freeze_sha256": approved, "sources": {}})
    )
    for digest in (approved, "b" * 64):
        with pytest.raises(ValueError, match="mismatch"):
            scorer.score(digest, "human:session/123")
    assert not list(scorer.CLAIMS.iterdir()) and not list(scorer.RESULTS.iterdir())


@pytest.mark.parametrize(
    "ref",
    ["", "  ", "agent-only", "referee", "human:agent-only", "human:codex", "human:"],
)
def test_no_agent_authorization(isolated: Path, ref: str) -> None:
    with pytest.raises(ValueError, match="human"):
        scorer.score("synthetic", ref)
    assert not list(scorer.CLAIMS.iterdir())


def test_duplicate_checkout(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scorer.claim({"checkout": "first"})
    with pytest.raises(FileExistsError):
        scorer.claim({"checkout": "first"})
    second = isolated / "second"
    second.mkdir()
    monkeypatch.setattr(scorer, "RESULTS", second)
    with pytest.raises(FileExistsError):
        scorer.claim({"checkout": "second"})
    assert not list(second.iterdir())


@pytest.mark.parametrize(
    "partial",
    ["unseal_start_receipt.json", "heldout_summary.json", "heldout.md", ".heldout.tmp"],
)
def test_partial_output(isolated: Path, partial: str) -> None:
    (scorer.RESULTS / partial).touch()
    with pytest.raises(FileExistsError):
        scorer.claim({})
    assert not list(scorer.CLAIMS.glob("*claim.json"))


def test_masks_and_metrics(isolated: Path) -> None:
    _, tasks = gaussian(80)
    labels = torch.arange(100).repeat_interleave(100)
    masks = scorer.Masks.build(labels, tasks)
    assert masks.task.sum(-1).tolist() == [1000] * 8
    assert int(masks.union.sum()) == 2000 and masks.task.shape == (8, 10000)
    with pytest.raises(ValueError):
        scorer.Masks.build(labels[:-1], tasks)
    truth = torch.zeros(8, 10000, 10)
    truth.scatter_(2, masks.slot.unsqueeze(-1), 1.0)
    sibling = truth.roll(1, -1)
    pred = truth.clone()
    pred[~masks.task] = sibling[~masks.task]
    pred[:, :8000] = truth[:, :8000]
    rows = scorer.grade(
        {
            "fixture": Result(pred[None], 0, 0, 0),
            "uniform_chance": Result(torch.zeros_like(pred)[None], 0, 0, 0),
        },
        truth,
        sibling,
        masks,
    )["arms"]
    metrics = rows["fixture"]["metrics"]
    for name, expected in (
        ("in_task_accuracy", 1.0),
        ("in_task_agreement", 1.0),
        ("in_task_kl", 0.0),
        ("union_2000_agreement", 0.5),
        ("all_10000_agreement", 0.9),
        ("same_task_sibling_disagreement_follow", 0.0),
    ):
        assert metrics[name]["mean"] == pytest.approx(expected)
    assert rows["uniform_chance"]["metrics"]["profile_r2"]["undefined"] == 16
    assert rows["uniform_chance"]["metrics"]["in_task_accuracy"][
        "mean"
    ] == pytest.approx(0.1)


def test_synthetic_score(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(41)
    data, tasks = gaussian(80)
    panel = torch.randn(256, 64, device="cuda")
    bank = {
        k: torch.stack([v, v * 1.1]).cuda()
        for k, v in teachers.receiver().state_dict().items()
    }
    codec = rpg.Codec(bank)
    net = rpg.create(panel.device).eval().requires_grad_(False)
    second = rpg.Codec({k: v * 1.15 for k, v in bank.items()})
    aligned = {rpg.NOISE: (net, codec), rpg.BEHAVIOR: (net, second)}
    permuted = {**aligned, **{"canonical_" + k: v for k, v in aligned.items()}}
    frozen = scorer.Restored(
        {exp.ALIGNED: aligned, exp.PERMUTED: permuted, exp.CROSS: aligned},
        Controls(),
        panel,
        {},
    )
    scorer.BINDING.write_text("{}")
    monkeypatch.setattr(
        scorer, "verify_binding", lambda approved: {"selection": scorer.BUDGETS}
    )
    monkeypatch.setattr(scorer, "checkout_head", lambda: "fixture")
    monkeypatch.setattr(scorer, "check_archive", lambda name: None)
    monkeypatch.setattr(scorer, "development_parity", lambda report: frozen)

    def fake_specialists(restored: scorer.Restored) -> tuple[Record, Tensor, Record]:
        local = scorer.RESULTS / "unseal_start_receipt.json"
        durable = scorer.CLAIMS / "recurrent_parameter_generation_claim.json"
        assert local.read_bytes() == durable.read_bytes()
        assert (
            json.loads(local.read_text())["human_authorization_ref"]
            == "human:session/123"
        )
        return data, tasks, {}

    monkeypatch.setattr(scorer, "read_specialists", fake_specialists)
    monkeypatch.setattr(
        scorer,
        "official_inputs",
        lambda restored: (
            torch.randn(10000, 64, device="cuda"),
            torch.arange(100).repeat_interleave(100),
        ),
    )
    scorer.score("synthetic", "human:session/123")
    report = json.loads((scorer.RESULTS / "heldout_summary.json").read_text())
    assert report["slot_to_class"] == tasks.tolist()
    check_score(report)
    assert "all_10000_kl" in (scorer.RESULTS / "heldout.md").read_text()


def check_score(report: Record) -> None:
    assert report["denominators"] == {
        "in_task": [1000] * 8,
        "union": 2000,
        "all": 10000,
    }
    assert report["draws"] == [171, 247]
    arms = report["regimes"][exp.ALIGNED]["original"]["arms"]
    behavior, noise = [
        torch.tensor(arms[name]["metrics"]["all_10000_kl"]["draw_task"])
        for name in (rpg.BEHAVIOR, rpg.NOISE)
    ]
    assert not torch.equal(behavior, noise)
    assert report["primary"] == score_frozen.paired_difference(behavior, noise)
    assert list(report["regimes"]) == [exp.ALIGNED, exp.PERMUTED, exp.CROSS]
    for regime, controls in report["regimes"].items():
        assert list(controls) == list(scorer.CONTROL_ORDER)
        for block in controls.values():
            arms = block["arms"]
            assert len(arms) == (21 if regime == exp.PERMUTED else 19)
            for arm in arms.values():
                metrics = arm["metrics"]
                for prefix in ("in_task", "union_2000", "all_10000"):
                    for metric_name in ("kl", "agreement"):
                        assert metrics[f"{prefix}_{metric_name}"]["undefined"] == 0
                assert {key for key in metrics if key.endswith("_accuracy")} == {
                    "in_task_accuracy"
                }
                for metric in metrics.values():
                    assert [len(row) for row in metric["draw_task"]] == [8, 8]


def test_recorded_score() -> None:
    summary = scorer.RESULTS / "heldout_summary.json"
    if not summary.exists():
        assert not (scorer.RESULTS / "unseal_start_receipt.json").exists()
        assert not (scorer.RESULTS / "heldout.md").exists()
        pytest.skip("No held-out results recorded yet")
    report = json.loads(summary.read_text())
    receipt = json.loads((scorer.RESULTS / "unseal_start_receipt.json").read_text())
    assert report["receipt"] == receipt
    assert receipt["HEAD"] == "3d4c33dc3bd36d1c8a1f87f1dfb41436d293c6dd"
    assert receipt["human_authorization_ref"] == (
        "human:e1cbbc2c-4260-46be-8f64-f5d5be31d7db"
    )
    assert receipt["scientific_review_is_authorization"] is False
    assert receipt["freeze_sha256"] == data.digest(scorer.MANIFEST) == scorer.FREEZE
    assert (
        receipt["binding_sha256"]
        == data.digest(scorer.BINDING)
        == "d96d437e881dc22f2966fc45dee90635aed27b299665475b0c46a1e4c92978d8"
    )
    assert receipt["scorer_sha256"] == data.digest(scorer.HERE / "evaluate_heldout.py")
    pins = json.loads(scorer.BINDING.read_text())
    assert receipt["scorer_sha256"] == pins["scorer_sha256"]
    assert report["selection"] == pins["selection"]
    assert report["slot_to_class"] == prior.tasks()["heldout"]
    check_score(report)
    assert (scorer.RESULTS / "heldout.md").read_text() == scorer.markdown(report)


def test_development_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if (scorer.RESULTS / "heldout_summary.json").exists():
        # The frozen verifier requires a development-only results directory.
        # Expose exactly its original inputs without moving any scored files.
        for line in (data.ROOT / "SHA256SUMS").read_text().splitlines():
            _, name = line.split(maxsplit=1)
            target = tmp_path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(data.ROOT / name)
        monkeypatch.setattr(score_frozen, "ROOT", tmp_path)
    monkeypatch.setattr(prior, "read_pixels", forbidden)
    monkeypatch.setattr(scorer, "check_archive", forbidden)
    monkeypatch.setattr(scorer, "claim", forbidden)
    monkeypatch.setattr(scorer, "official_inputs", forbidden)
    monkeypatch.setattr(scorer, "read_specialists", forbidden)
    train = teachers.train

    def compare_live(
        data: Record, tasks: Tensor, seed: int, deep: bool = False
    ) -> tuple[teachers.Bank, Record]:
        expected, screen = train(data, tasks, seed, deep)
        actual, got = scorer.train_heldout_teachers(
            data, tasks, seed, deep, development=True
        )
        assert got == screen and expected.keys() == actual.keys()
        for key, v in expected.items():
            assert torch.equal(v.view(torch.uint8), actual[key].view(torch.uint8))
        return expected, screen

    monkeypatch.setattr(teachers, "train", compare_live)
    report = scorer.verify_binding(scorer.FREEZE)
    scorer.development_parity(report)


def test_partial_receipt_is_terminal(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = scorer.exclusive

    def interrupt(path: Path, text: str) -> None:
        if path.parent == scorer.RESULTS:
            raise OSError("Local write failed")
        original(path, text)

    monkeypatch.setattr(scorer, "exclusive", interrupt)
    with pytest.raises(OSError, match="Local write failed"):
        scorer.claim({})
    assert not list(scorer.RESULTS.iterdir())
    with pytest.raises(FileExistsError):
        scorer.claim({})


@pytest.mark.parametrize("key", ["test", "heldout"])
def test_reserved_rows_and_duplicates(
    isolated: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    _, tasks = gaussian(80)
    maps = tasks.tolist()
    monkeypatch.setattr(prior, "tasks", lambda: {"heldout": maps})
    labels = torch.arange(100).repeat_interleave(500)
    fit = [i * 500 + j for i in range(80, 100) for j in range(120)]
    screen = [i * 500 + j for i in range(80, 100) for j in range(120, 150)]
    excluded = set(fit + screen)
    plan: Record = {
        "slot_to_class": {key: maps},
        "official_offset": 50000,
        "inactive": list(range(24)),
        "sha256_by_global_id": [str(i) for i in range(60000)],
        "train_ids": {
            "teacher_fit": fit,
            "screen": screen,
            "candidate": [24],
            "fit": [25],
            "validation": [i for i in range(26, 50000) if i not in excluded],
        },
    }
    ordered, indices = scorer.reservation(plan, labels)
    assert torch.equal(ordered, tasks)
    assert indices["teacher_fit"].tolist() == [i for i in fit if i % 500 < 115]
    assert indices["screen"].tolist() == screen
    plan["sha256_by_global_id"][fit[0]] = plan["sha256_by_global_id"][50000]
    with pytest.raises(ValueError, match="quarantine"):
        scorer.reservation(plan, labels)
    plan["sha256_by_global_id"][fit[0]] = str(fit[0])
    plan["train_ids"]["candidate"] = [screen[0]]
    with pytest.raises(ValueError, match="quarantine"):
        scorer.reservation(plan, labels)
