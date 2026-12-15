from panels import anchors, associations, domain
from planted import benchmark


def test_disjoint_panels():
    dev, test = associations(True), associations(False)
    assert (len(dev), len(test)) == (12, 56)
    assert len({item.subject for item in dev + test}) == 68
    assert not set(dev[0].templates) & set(test[0].templates)
    assert len(set(anchors(True)) | set(anchors(False))) == 96
    for name in "AB":
        splits = [domain(name, split) for split in ("train", "dev", "test")]
        assert len({row for split in splits for row in split}) == sum(map(len, splits))


def test_planted_capacity():
    for row in benchmark():
        expected = 4 / row["size"] if row["method"] == "SingleBlock" else 1
        assert row["batch_flip_rate"] == expected
        assert row["loeo_causal_flip_rate"] == expected
        assert row["anchor_drift"] < 1e-4


def test_paired_resampling_and_pooled_perplexity():
    from scoring import summarize

    panel = {
        "flips": [1, 0],
        "causal": [1, 0],
        "paraphrase": [0.5, 0.0],
        "nll": [1.0, 5.0],
        "tokens": [1, 2],
        "interference": [0.0, 0.0],
    }
    result = summarize(panel, panel, 100, 1)
    import math

    assert math.isclose(result["anchor_ppl"]["estimate"], math.exp(2))
    for metric in result.values():
        assert metric["difference_ci"] == [0, 0]


def test_download_guard_rejects_large_or_low_space():
    import pytest
    from run import guard

    with pytest.raises(RuntimeError):
        guard(2**31, 100 * 2**30)
    with pytest.raises(RuntimeError):
        guard(0, 24 * 2**30)


def test_frozen_results_and_conditional_necessity():
    import hashlib
    import json
    from pathlib import Path

    from scoring import summarize

    here = Path(__file__).resolve().parent
    sealed = (here / "frozen_track4_manifest.json").read_bytes()
    digest = hashlib.sha256(sealed).hexdigest()
    assert sealed == (here / "dev_freeze_manifest.json").read_bytes()
    for name in ("dev_freeze_manifest", "frozen_track4_manifest"):
        assert (here / f"{name}.sha256").read_text().split()[0] == digest
    manifest = json.loads(sealed)
    for path, expected in manifest["sources"].items():
        assert (
            hashlib.sha256((here.parents[2] / path).read_bytes()).hexdigest()
            == expected
        )
    for repo in manifest["models"]:
        result = json.loads((here / (repo.split("/")[1] + ".json")).read_text())
        assert result["freeze_sha256"] == digest
        assert result["repo"] == repo
        assert [r["arm"] for r in result["merges"]] == manifest["protocol"][
            "merge_arms"
        ]
        assert len(result["edits"]) == 15
        for n in (8, 16, 32):
            arms = [r for r in result["edits"] if r["size"] == n]
            assert [r["arm"] for r in arms] == manifest["protocol"]["edit_arms"]
            for row in arms:
                items = row["items"]
                assert len(items["nll"]) == len(items["tokens"]) == 64
                assert len(items["causal"]) == len(items["paraphrase"]) == n
                for miss, flip, causal, omitted in zip(
                    row["base_misses"],
                    items["flips"],
                    items["causal"],
                    items["omitted_hits"],
                    strict=True,
                ):
                    assert not flip or miss
                    assert causal == (miss and flip and not omitted)
                settings = manifest["settings"]
                calculated = summarize(
                    items,
                    arms[0]["items"],
                    settings["bootstrap_draws"],
                    settings["seed"] + n,
                )
                assert calculated == row["summary"]
