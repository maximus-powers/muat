"""Audit the scored records offline. No model loads or scoring entry points."""

import hashlib
import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean

import pytest

HERE = Path(__file__).resolve().parents[1]
RESULTS = HERE / "results"
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

DIGEST = "c4b4224612b631e78ce5620231fcd3ba2334132e346e4173dd486f2da4aad846"
DECLARATION = "55f2b3a2d6d6de2c196679b2805cf3890adfe6b554b6edbbb068f5a961638acf"
MODELS = ("EleutherAI/pythia-70m", "HuggingFaceTB/SmolLM2-135M")
PAIRS = {8: 56, 16: 224, 32: 896}


def read(name):
    return json.loads((RESULTS / name).read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def filename(repo, size):
    return f"eval_{repo.split('/')[-1]}_{size}.json"


def test_scoring_provenance():
    from stats_v3 import CONTRASTS, DRAWS

    manifest = read("dev_4c_freeze_manifest.json")
    assert sha(RESULTS / "dev_4c_freeze_manifest.json") == DIGEST
    assert len(manifest["files"]) == 13
    for name, digest in manifest["files"].items():
        assert sha(HERE / name) == digest
    declaration = read("pre_scoring_lead_comparison.json")
    receipt = read("unseal_4c_start_receipt.json")
    summary = read("eval_4c_summary.json")
    assert sha(RESULTS / "pre_scoring_lead_comparison.json") == DECLARATION
    assert summary["declaration_sha256"] == DECLARATION
    assert summary["start_receipt_sha256"] == sha(
        RESULTS / "unseal_4c_start_receipt.json"
    )
    assert (
        summary["start_receipt_sha256"]
        == "1c076cf93b597ae976ca0e7c9f71093c5629930e832884e49ad9f20e4848bc33"
    )
    assert (
        declaration["dev_freeze_commit"] == "ecfb2b4b6e2690f0a4940be2428d5ee951ca89c8"
    )
    declared = datetime.fromisoformat(declaration["declared_utc"])
    started = datetime.fromisoformat(receipt["started_utc"])
    assert declared.utcoffset() == started.utcoffset() == timedelta(0)
    assert declared < started
    assert receipt["manifest_sha256"] == declaration["manifest_sha256"] == DIGEST
    assert summary["manifest_sha256"] == DIGEST
    assert summary["study_version"] == declaration["study_version"] == "0.5.1"
    lead = declaration["lead_comparison"]
    assert lead == summary["lead_comparison"]
    assert (lead["size"], lead["contrast"], lead["metric"]) == (
        32,
        "route_bounded",
        "paraphrase",
    )
    assert lead["difference"] == "early_opt - late_opt"
    assert lead["per_model"] == list(MODELS)
    stats = manifest["statistics"]
    assert stats == declaration["statistics"] == summary["statistics"]
    assert stats["contrasts"] == CONTRASTS and len(CONTRASTS) == 7
    assert stats["draws"] == DRAWS == 10000
    assert stats["separate_sizes"] == list(PAIRS)
    assert set(summary["models"]) == set(MODELS)
    for batches in summary["models"].values():
        assert set(batches) == set(map(str, PAIRS))


def check_collateral(row, size):
    labels = row["labels"]
    cross = row["cross"]
    new = []
    for i, pair in enumerate(cross["pairs"]):
        assert (pair["i"], pair["target"]) == (i, labels[i])
        assert pair["j"] == [j for j, y in enumerate(labels) if y != labels[i]]
        full = [row["full_top1"][j] for j in pair["j"]]
        assert pair["full"]["top1"] == full
        new.extend(
            a == labels[i] and b != labels[i]
            for a, b in zip(full, pair["omit"]["top1"], strict=True)
        )
    assert len(cross["pairs"]) == size
    assert len(new) == cross["n"] == PAIRS[size]
    assert (cross["count"], cross["rate"]) == (sum(new), mean(new))
    controls = row["controls"]
    pairs = list(zip(controls["base"], controls["edited"], strict=True))
    assert len(pairs) == len(controls["kl"]) == controls["n"] == 32
    preserved = sum(a == b for a, b in pairs)
    assert (controls["preserved"], controls["preservation"]) == (
        preserved,
        preserved / 32,
    )
    intrusions = [a not in labels and b in labels for a, b in pairs]
    assert intrusions == controls["new"]
    assert (controls["count"], controls["rate"]) == (sum(intrusions), mean(intrusions))
    assert controls["mean_kl"] == pytest.approx(mean(controls["kl"]))


def ppl(row):
    return math.exp(sum(row["nll"]) / sum(row["tokens"]))


@pytest.mark.parametrize("repo", MODELS)
@pytest.mark.parametrize("size", PAIRS)
def test_batch(repo, size):
    from stats_v3 import contrasts

    name = filename(repo, size)
    data = read(name)
    summary = read("eval_4c_summary.json")["models"][repo][str(size)]
    assert summary["source"] == name and summary["sha256"] == sha(RESULTS / name)
    assert (data["repo"], data["size"], data["manifest_sha256"]) == (repo, size, DIGEST)
    assert data["primary"] is (size == 32)
    base = data["base_loss"]
    assert len(base["tokens"]) == len(base["nll"]) == 64
    assert summary["base_anchor_ppl"] == pytest.approx(ppl(base))
    arms = data["arms"]
    expected = set(read("dev_4c_freeze_manifest.json")["arms"]) | {"combined_050"}
    assert set(arms) == set(summary["arms"]) == expected
    misses = arms["early_opt"]["base_misses"]
    for key, row in arms.items():
        report = summary["arms"][key]
        assert row["tokens"] == base["tokens"]
        assert report["anchor_ppl"] == pytest.approx(ppl(row))
        assert row["causal"] == [
            miss and flip and not omitted
            for miss, flip, omitted in zip(
                misses, row["flips"], row["omitted_hits"], strict=True
            )
        ]
        assert report["strict_loeo"] == sum(row["causal"])
        assert report["exact_flips"] == sum(row["flips"])
        assert report["paraphrase_flips"] == 2 * sum(row["paraphrase"])
        hits = row.get("hit_counts", [2 * x for x in row["paraphrase"]])
        assert report["both"] == hits.count(2)
        assert report["any"] == size - hits.count(0)
        if key == "combined_050":
            continue
        assert row["base_misses"] == misses
        assert row["loeo"] == mean(row["causal"])
        assert row["flips"] == [
            a != y and b == y
            for a, b, y in zip(
                row["base_top1"], row["full_top1"], row["labels"], strict=True
            )
        ]
        assert [mean(pair) for pair in row["para_flips"]] == row["paraphrase"]
        assert row["hit_counts"] == [
            sum(x == y for x in row["para_top1"][2 * i : 2 * i + 2])
            for i, y in enumerate(row["labels"])
        ]
        assert row["para_flips"] == [
            [
                row["para_base"][j] != y and row["para_top1"][j] == y
                for j in (2 * i, 2 * i + 1)
            ]
            for i, y in enumerate(row["labels"])
        ]
        check_collateral(row, size)
        for field in ("cross", "controls"):
            assert report[field] == {k: row[field][k] for k in report[field]}
    # Replay only paired resampling from the saved predictions and losses.
    assert (
        data["contrasts"]
        == summary["contrasts"]
        == contrasts(arms, size, data["base_hit_counts"])
    )


def test_checksum_coverage():
    batches = {filename(repo, size) for repo in MODELS for size in PAIRS}
    assert {p.name for p in RESULTS.glob("eval_*.json")} == batches | {
        "eval_4c_summary.json"
    }
    files = set(read("dev_4c_freeze_manifest.json")["files"])
    files.update({"README.md", "tests/conftest.py", "tests/test_scored_4c_receipts.py"})
    files.update(
        f"results/{name}"
        for name in batches
        | {
            "dev_4c_freeze_manifest.json",
            "eval_4c_summary.json",
            "unseal_4c_start_receipt.json",
            "pre_scoring_lead_comparison.json",
        }
    )
    assert (HERE / "SHA256SUMS").read_text().splitlines() == [
        f"{sha(HERE / name)}  {(HERE / name).relative_to(ROOT)}"
        for name in sorted(files)
    ]
