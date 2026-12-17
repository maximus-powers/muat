"""Check panel isolation and both offline replay entry points."""

import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest

from cone_eval import custody
from cone_eval.custody import HERE, commitment, digest, encode, read


@pytest.mark.parametrize("old", ["open", "reserved"])
@pytest.mark.parametrize("new", ["open", "reserved"])
@pytest.mark.parametrize("task", ["gsm8k_cot", "math_500"])
def test_exclusions(old: str, new: str, task: str) -> None:
    previous = read(HERE / "upstream_v1/splits.json")
    current = read(HERE / "splits.json")
    custody.verify_indices(current, previous)
    current[new]["indices"][task][0] = previous[old]["indices"][task][0]
    with pytest.raises(ValueError, match="Reused"):
        custody.verify_indices(current, previous)


def test_archived_manifest() -> None:
    prior = custody.archive(HERE)
    assert prior["key"] != custody.key(HERE)
    assert len(prior["captures"]) == 12
    assert sum(map(len, prior["files"].values())) == 66
    assert custody.state(HERE).name == "upstream_v2"


def test_cli_replay(tmp_path: Path) -> None:
    root = HERE.parents[2]
    study = tmp_path / HERE.relative_to(root)
    for folder in [HERE, *(root / p for p in custody.PACKAGES)]:
        shutil.copytree(
            folder,
            tmp_path / folder.relative_to(root),
            ignore=shutil.ignore_patterns(".*", "__pycache__", "heldout*"),
        )

    def run(*args: str, ok: bool = True) -> str:
        proc = subprocess.run(
            [sys.executable, "-B", "-E", "-S", "score_frozen.py", *args],
            check=False,
            cwd=study,
            text=True,
            capture_output=True,
        )
        assert (proc.returncode == 0) == ok, proc.stderr
        return proc.stdout

    assert run() == "Development freeze verified. Stage 2 remains sealed.\n"
    decisions = custody.verify(study)["decisions"]
    export = {
        "claim": {
            "key": custody.key(study),
            "binding": digest(study / "scorer_binding.json"),
            "authorization": "human:" + str(uuid4()),
            "call": "fc-test",
            "task": "ta-test",
            "input": "in-test",
        },
        "decisions": decisions,
        "scores": {
            label: {
                task: {"score": 0.5}
                for task, status in row.items()
                if status == "eligible"
            }
            for label, row in decisions.items()
        },
    }
    out = study / "results/heldout.json"
    out.write_bytes(encode(export))
    sha = commitment(export)
    assert not run(ok=False)
    assert run("--registry-commitment", sha) == "Held-out replay verified.\n"
    pin = study / "results/heldout_commitment.sha256"
    pin.write_text(sha + "\n")
    assert run() == "Held-out replay verified.\n"
    assert not run("--registry-commitment", "0" * 64, ok=False)
    pin.rename(study / pin.name)
    assert run() == "Held-out replay verified.\n"
    out.write_bytes(encode(dict(export, scores={})))
    assert not run(ok=False)


@pytest.mark.parametrize("task", ["math_500", "gsm8k_cot"])
def test_stock_margin(task: str) -> None:
    for hits in range(17):
        score = hits / 16
        se = (score * (1 - score) / 32) ** 0.5
        floor = custody.reserved_floor(task, score, 32)
        assert 0 <= floor <= 0.65 * score
        assert floor <= max(0.0, score - 3.5 * se)


def test_gsm_filters() -> None:
    from cone_eval.harness import verify_samples

    rows = [
        {"filter": name, "doc_id": i}
        for name in ("strict-match", "flexible-extract")
        for i in (1, 3)
    ]
    verify_samples(rows, [3, 1])
    with pytest.raises(RuntimeError, match="subset"):
        verify_samples(rows[:-1] + [rows[0]], [3, 1])


def test_math_cache_is_private(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from cone_eval import harness

    source = tmp_path / "exports/2/base"
    source.mkdir(parents=True)
    for name in ("tokenizer.json", "model.safetensors"):
        (source / name).write_bytes(b"example")
    (source / "previous_cache").mkdir()
    expected = harness.inventory(source)

    def score(
        path: Path, task: str, indices: dict[str, list[int]], chat: bool, root: Path
    ) -> custody.Row:
        assert path != source and harness.inventory(path) == expected
        assert not (path / "previous_cache").exists()
        (path / "cache").mkdir()
        return {"scratch": path}

    monkeypatch.setattr(harness, "math_score", score)
    row = harness.evaluate(source, "math_500", {"math_500": [1]}, False, tmp_path)
    assert not row["scratch"].exists()
    assert not (source / "cache").exists()
    assert row["source"] == str(source)


def test_math_details() -> None:
    from cone_eval.harness import verify_math_samples

    rows = [
        {"query": "Question A", "fewshot_samples": [1, 2, 3, 4]},
        {"query": "Question B", "fewshot_samples": [1, 2, 3, 4]},
    ]
    items = [{"problem": "B"}, {"problem": "A"}]
    verify_math_samples(rows, items, 4)
    with pytest.raises(RuntimeError, match="details"):
        verify_math_samples(rows, items, 0)
    with pytest.raises(RuntimeError, match="problem"):
        verify_math_samples([rows[0], rows[0]], items, 4)


@pytest.mark.parametrize("split", ["open", "reserved"])
@pytest.mark.parametrize(
    "field", ["exact", "ngram", "verbatim50", "ast", "token", "dense", "lexical"]
)
def test_cross_version_contamination(split: str, field: str) -> None:
    from cone_eval.evidence import cross_version_passed

    row = read(HERE / "results/cross_version.json")
    current = digest(HERE / "splits.json")
    previous = digest(HERE / "upstream_v1/splits.json")
    assert cross_version_passed(row, current, previous)
    comparison = row["comparisons"][split]
    if field in ("dense", "lexical"):
        comparison[field]["max_sim"] = comparison[field]["tau_decontam"]
    elif field == "token":
        comparison["token_8gram_hits"]["11"] = 1
    else:
        comparison["lexical"][field + "_overlap_count"] = 1
    assert not cross_version_passed(row, current, previous)


def test_original_cross_screen_failed() -> None:
    from cone_eval.evidence import cross_version_passed

    old = HERE / "results/before_cross_screen.json"
    assert not cross_version_passed(
        read(HERE / "results/before_cross_version.json"),
        digest(old),
        digest(HERE / "upstream_v1/splits.json"),
    )
    assert read(old)["open"] == read(HERE / "splits.json")["open"]
