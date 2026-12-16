"""Development records and synthetic failures only."""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from frame_screen import ENDINGS, screen, trigrams


def test_frames():
    report = screen()
    assert report["new_shared_word_trigrams"] == []
    assert report["new_shared_character_trigrams"] == []
    assert report["new_shared_content"] == []
    assert report["shared_scaffold"] == "the official color"
    assert len(set(ENDINGS)) == 5


@pytest.mark.parametrize("bad", [" LOOKS!", " uses", " designated", " cold", "looks"])
def test_screen_rejects_overlap_or_invalid_boundary(bad):
    with pytest.raises(ValueError):
        screen((*ENDINGS[:-1], bad))


def test_boundary():
    chars, words = trigrams("last", " grows bright")
    assert "t g" in chars and "st " not in chars
    assert ("last", "grows", "bright") in words


def test_development_only():
    import dev_panels

    assert len(dev_panels.associations(True)) == 12
    assert len(dev_panels.anchors(True)) == 32
    for fn in (dev_panels.associations, dev_panels.anchors):
        with pytest.raises(PermissionError):
            fn(False)


def test_gate_thresholds():
    from experiment import feasible

    row = {
        "loeo": 0.5,
        "anchor_ppl": 12,
        "controls": {"preservation": 0.85, "rate": 0.1},
        "cross": {"rate": 0.1},
    }
    assert feasible(row, 10)
    for key, value in (
        ("loeo", 0.49),
        ("anchor_ppl", 12.01),
        ("controls", {"preservation": 0.84, "rate": 0}),
        ("controls", {"preservation": 1, "rate": 0.11}),
        ("cross", {"rate": 0.11}),
    ):
        assert not feasible({**row, key: value}, 10)


def test_model_invariance():
    import os

    if os.getenv("RUN_4D_DEVELOPMENT") == "1":
        from develop import main

        records = main()
    else:
        records = json.loads(
            (HERE / "results/dev_4d_invariance_checks.json").read_text()
        )
    assert len(records["models"]) == 2
    for check in records["models"].values():
        assert check["max_key_difference"] <= 1e-6
        assert check["max_budget_difference"] <= 1e-6
        assert len(check["items"]) == 12 and len(check["placeholders"]) >= 2
        for item in check["items"] + check["placeholders"]:
            assert len(item["contexts"]) == 6
            for i, c in enumerate(item["contexts"]):
                s = c["subject_index"]
                left, right = c["ids"]
                assert left[: s + 1] == right[: s + 1]
                assert s < min(len(left), len(right)) - 1
                if i == 0:
                    assert left == right
                assert c["target_ids"] == [item["target_id"]] * 2


@pytest.fixture
def sealed(monkeypatch):
    from tempfile import TemporaryDirectory

    import freeze_v4 as freeze

    with TemporaryDirectory(dir=HERE) as folder:
        path = Path(folder) / "results/dev_4d_freeze_manifest.json"
        path.parent.mkdir()
        fixture = {"study_version": "fixture", "evaluation_subjects_opened": False}
        monkeypatch.setattr(freeze, "build", lambda: fixture)
        path.write_text(json.dumps(fixture))
        yield path, freeze.sha(path)


def test_exclusive_once(sealed):
    from freeze_v4 import RECEIPT, authorize

    path, digest = sealed
    receipt = path.with_name(RECEIPT.name)
    with pytest.raises(PermissionError):
        authorize(False, digest, path)
    with pytest.raises(ValueError):
        authorize(True, "0" * 64, path)
    assert not receipt.exists()
    assert authorize(True, digest, path)["study_version"] == "fixture"
    original = receipt.read_bytes()
    assert json.loads(original)["manifest_sha256"] == digest
    with pytest.raises(FileExistsError):
        authorize(True, digest, path)
    assert receipt.read_bytes() == original


def test_changed_freeze_and_preexisting_output(sealed):
    from freeze_v4 import authorize, sha

    path, digest = sealed
    path.with_name("eval_fixture.json").touch()
    with pytest.raises(FileExistsError):
        authorize(True, digest, path)
    path.write_text("{}")
    with pytest.raises(ValueError):
        authorize(True, sha(path), path)


def test_cluster_contrasts():
    from score_frozen_4d import paired

    def row(flips):
        return {
            "paraphrase": flips,
            "hit_counts": [int(2 * x) for x in flips],
            "flips": [True] * 8,
            "causal": [True] * 8,
            "tokens": [2] * 64,
            "nll": [1.0] * 64,
        }

    left, right = row([1] * 4 + [0.5] * 4), row([0] * 8)
    stats = paired(left, right, [0] * 8, 8)
    assert stats["paraphrase"]["estimate"] == 0.75
    assert stats["anchor_ppl_ratio"]["ci95"] == [1.0, 1.0]
    assert stats["mcnemar"]["subject_any_paraphrase_hit"]["wins"] == 8
    assert stats["mcnemar"]["subject_both_paraphrases_hit"]["wins"] == 4
    with pytest.raises(ValueError):
        paired(left, right, [0] * 8, 32)


def test_last_two_stem_words_and_raw_characters():
    from frame_screen import EXACT, PARAPHRASES, normalize

    # A one-word suffix can finish a trigram that starts before the subject.
    for last in "abcdefghijklmnopqrstuvwxyz0123456789":
        subject = "example" + last
        for template in PARAPHRASES:
            text = template.format(subject).lower()
            words = normalize(text).split()
            held = set(zip(words, words[1:], words[2:]))
            before, after = text.split(subject)
            raw = {
                s[i : i + 3]
                for s in (before, subject[-1] + after)
                for i in range(len(s) - 2)
            }
            for ending in ENDINGS:
                new = subject[-1] + ending
                assert all(new[i : i + 3] not in raw for i in range(len(new) - 2))
                for prompt in (EXACT, "The chosen color for {} is"):
                    words = normalize(prompt.format(subject)[:-3] + ending).split()
                    assert tuple(words[-3:]) not in held


def test_replay_costs_and_feasibility():
    from experiment import ARMS, PREFIX, feasible
    from runtime_v4 import OLD_GRID

    historical = json.loads(OLD_GRID.read_text())["models"]
    records = json.loads((HERE / "results/dev_4d_results.json").read_text())
    checks = json.loads((HERE / "results/dev_4d_invariance_checks.json").read_text())
    for repo, data in records["models"].items():
        ref = historical[repo]["arms"]["early_opt"]
        assert all(data["arms"][PREFIX][k] == v for k, v in ref.items())
        check = checks["models"][repo]
        assert [item["target_id"] for item in check["items"]] == ref["labels"]
        for index, arm in enumerate(ARMS):
            row = data["arms"][arm]
            assert row["feasible"] == feasible(row, data["base_ppl"])
            assert len(row["relative_steps"]) == 13 and row["cross"]["n"] == 124
            assert row["optimization"]["budget"] == check["budgets"]
            counts = check["costs"][arm]
            tokens = sum(
                len(c["ids"][index])
                for item in check["items"]
                for c in item["contexts"]
            )
            assert counts["contexts"] == 6 and counts["steps"] == 20
            assert counts["forwarded_tokens_20_steps"] == 20 * tokens
            assert counts["forwarded_tokens_including_final_iterate"] == 21 * tokens


@pytest.mark.parametrize(
    "args", [[], ["--unseal-confirmed"], ["--manifest-sha256", "fake"]]
)
def test_cli_requires_both_arguments(monkeypatch, args):
    import score_frozen_4d as scorer

    monkeypatch.setattr(sys, "argv", ["scorer", *args])
    monkeypatch.setattr(
        scorer, "authorize", lambda *_: pytest.fail("Unexpected authorization")
    )
    with pytest.raises(SystemExit) as exc:
        scorer.main()
    assert exc.value.code == 2
