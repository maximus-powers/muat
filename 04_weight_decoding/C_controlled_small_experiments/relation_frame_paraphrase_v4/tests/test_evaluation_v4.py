"""Audit saved records without fitting models or calling the scorer."""

import json
import subprocess
import sys
from datetime import UTC, datetime
from hashlib import sha256
from math import exp
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
RESULTS = HERE / "results"
MANIFEST = RESULTS / "dev_4d_freeze_manifest.json"
RECEIPT = RESULTS / "unseal_4d_start_receipt.json"
SUMMARY = RESULTS / "eval_4d_summary.json"
DIGEST = "126f578074f0d5ad5396c0e447d9e21e5f987448f7d78d0a73452212834a5f6a"
HISTORY = "7357b3450b585b4b2c59931bb1040557c9e3d903"
RECEIPT_SHA = "c84b8d8e13653192b82732a5d29a316c90eee7b466ee074586eb0ae58845f829"
PREFIX = "PrefixOnly-1Frame"
DIVERSE = "SuffixDiverse-6Frame"
MODELS = ("EleutherAI/pythia-70m", "HuggingFaceTB/SmolLM2-135M")
SIZES = {8: 56, 16: 224, 32: 896}


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def record(repo: str, size: int) -> Path:
    return RESULTS / f"eval_{repo.split('/')[1]}_{size}.json"


def arm_summary(row: dict) -> dict:
    return {
        "paraphrase_flips": row["para_count"],
        "paraphrase_rate": row["para_count"] / len(row["para_base"]),
        "exact_flips": sum(row["flips"]),
        "omitted_hits": sum(row["omitted_hits"]),
        "strict_loeo_flips": sum(row["causal"]),
        "strict_loeo_rate": row["loeo"],
        "anchor_ppl": row["anchor_ppl"],
        "controls": {
            k: row["controls"][k] for k in ("n", "preserved", "count", "mean_kl")
        },
        "cross": {k: v for k, v in row["cross"].items() if k != "pairs"},
        "feasible": row["feasible"],
    }


def batch_summary(path: Path) -> dict:
    data = json.loads(path.read_text())
    arms = data["arms"]
    return {
        "sha256": digest(path),
        "primary": data["primary"],
        "base_ppl": data["base_ppl"],
        "arms": {k: arm_summary(v) for k, v in arms.items()},
        "diverse_minus_prefix": data["contrasts"]["diverse_minus_prefix"],
        "prefix_matches_4c_early_opt": {
            k: v for k, v in arms[PREFIX].items() if k != "feasible"
        }
        == data["early_opt"],
    }


def summary() -> dict:
    return {
        "study_version": "0.5.2",
        "manifest_sha256": DIGEST,
        "receipt_sha256": digest(RECEIPT),
        "historical_commit": HISTORY,
        "statistics": json.loads(MANIFEST.read_text())["statistics"],
        "models": {
            repo: {str(n): batch_summary(record(repo, n)) for n in SIZES}
            for repo in MODELS
        },
    }


def test_frozen_inputs_and_receipt():
    assert digest(MANIFEST) == DIGEST
    manifest = json.loads(MANIFEST.read_text())
    assert manifest["study_version"] == "0.5.2"
    assert not manifest["evaluation_scored"]
    assert set(manifest["models"]) == set(MODELS)
    for name, expected in manifest["inputs_sha256"].items():
        assert digest(ROOT / name) == expected, name
    assert digest(RECEIPT) == RECEIPT_SHA
    receipt = json.loads(RECEIPT.read_text())
    assert receipt["manifest_sha256"] == DIGEST
    assert datetime.fromisoformat(receipt["started_utc"]).tzinfo == UTC
    assert list(RESULTS.glob("unseal*")) == [RECEIPT]


def check_arm(row: dict, n: int) -> None:
    assert len(row["relative_steps"]) == n + 1
    assert len(row["causal"]) == len(row["para_flips"]) == n
    assert row["causal"] == [
        hit and not omitted
        for hit, omitted in zip(row["flips"], row["omitted_hits"], strict=True)
    ]
    assert row["loeo"] == sum(row["causal"]) / n
    assert all(len(pair) == 2 for pair in row["para_flips"])
    assert row["paraphrase"] == [sum(pair) / 2 for pair in row["para_flips"]]
    assert row["para_count"] == sum(map(sum, row["para_flips"]))
    assert len(row["nll"]) == len(row["tokens"]) == 64
    assert row["anchor_ppl"] == pytest.approx(exp(sum(row["nll"]) / sum(row["tokens"])))
    controls = row["controls"]
    assert controls["n"] == len(controls["kl"]) == len(controls["new"]) == 32
    assert controls["count"] == sum(controls["new"])
    assert controls["preserved"] == sum(
        a == b for a, b in zip(controls["base"], controls["edited"], strict=True)
    )
    assert controls["mean_kl"] == pytest.approx(sum(controls["kl"]) / 32)
    cross = row["cross"]
    assert cross["n"] == sum(len(pair["j"]) for pair in cross["pairs"]) == SIZES[n]
    assert cross["count"] == sum(
        full == pair["target"] != omit
        for pair in cross["pairs"]
        for full, omit in zip(pair["full"]["top1"], pair["omit"]["top1"], strict=True)
    )


@pytest.mark.parametrize("repo", MODELS)
@pytest.mark.parametrize("n", SIZES)
def test_evaluation_and_replay(repo, n, monkeypatch):
    path = record(repo, n)
    data = json.loads(path.read_text())
    assert (data["repo"], data["size"], data["primary"]) == (repo, n, n == 32)
    assert data["manifest_sha256"] == DIGEST and data["historical_commit"] == HISTORY
    assert set(data["arms"]) == {PREFIX, DIVERSE}
    assert data["invariance"]["max_key_difference"] == 0
    assert data["invariance"]["max_budget_difference"] == 0
    for row in data["arms"].values():
        assert row["feasible"]
        check_arm(row, n)
    old_path = HERE.with_name("causal_subject_routing_v3") / "results" / path.name
    old = json.loads(
        subprocess.check_output(
            ["git", "show", f"{HISTORY}:{old_path.relative_to(ROOT)}"], cwd=ROOT
        )
    )
    for key in ("repo", "size", "base_loss", "base_hit_counts"):
        assert old[key] == data[key]
    control = data["arms"][PREFIX].copy()
    del control["feasible"]
    assert control == data["early_opt"] == old["arms"]["early_opt"]
    contrasts = data["contrasts"]
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.syspath_prepend(str(old_path.parents[1]))
    from stats_v3 import compare

    stats = json.loads(MANIFEST.read_text())["statistics"]
    expected = compare(
        [data["arms"][DIVERSE], control],
        [1, -1],
        data["base_hit_counts"],
        seed=stats["seed_plus_size"] + n,
        draws=stats["draws"],
    )
    assert contrasts["diverse_minus_prefix"] == expected
    assert contrasts[f"{DIVERSE}_minus_4c_early_opt"] == expected
    assert contrasts[f"{PREFIX}_minus_4c_early_opt"]["paraphrase"]["ci95"] == [0, 0]


def test_summary():
    expected = {record(repo, n) for repo in MODELS for n in SIZES}
    assert set(RESULTS.glob("eval_*")) == expected | {SUMMARY}
    assert json.loads(SUMMARY.read_text()) == summary()


def test_checksums():
    paths = (
        subprocess.check_output(
            ["git", "ls-files", "-z", "--", "."], cwd=HERE, text=True
        )
        .strip("\0")
        .split("\0")
    )
    expected = "".join(
        f"{digest(HERE / name)}  {name}\n"
        for name in sorted(paths)
        if name != "SHA256SUMS"
    )
    assert (HERE / "SHA256SUMS").read_text() == expected
