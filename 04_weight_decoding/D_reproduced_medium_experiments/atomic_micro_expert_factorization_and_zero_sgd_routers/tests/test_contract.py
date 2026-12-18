from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
import torch
from weight_decoding.resilient_stage2_custody import Authorization, publish_exclusive

from compile_arms import gate
from custody import TEST_TOKEN, TOKEN, bind, synthetic_worker
from freeze import WORKSPACE, grid
from metadata import check
from score_frozen import (
    RESERVED,
    SUITES,
    canonical,
    digest,
    read,
    separate_transcripts,
    validate,
    verify,
)
from smoke import fixture_files
from summarize import compute, stock_sanity

ROOT = Path(__file__).resolve().parents[1]


def make_fixture(tmp_path: Path) -> dict[str, Any]:
    for name in ("score_frozen.py", "custody.py"):
        shutil.copyfile(ROOT / name, tmp_path / name)
    fixture_files(tmp_path)
    return verify(tmp_path, fixture=True)


def test_scoped_authority(tmp_path: Path) -> None:
    make_fixture(tmp_path)
    binding = bind(tmp_path, True)
    grant = Authorization(
        binding.claim_key, sha256(TEST_TOKEN.encode()).hexdigest(), binding
    )
    grant.validate(TEST_TOKEN, binding.claim_key, binding)
    with pytest.raises(ValueError):
        grant.validate(TOKEN, binding.claim_key, binding)
    with pytest.raises(ValueError):
        grant.validate(TEST_TOKEN, binding.claim_key, bind(tmp_path, False))


def test_exclusive_mount(tmp_path: Path) -> None:
    mount = tmp_path / "mount"
    store = tmp_path / "real"
    store.mkdir()
    mount.symlink_to(store)
    publish_exclusive(mount, Path("nested/record"), b"a")
    with pytest.raises(FileExistsError):
        publish_exclusive(mount, Path("nested/record"), b"b")
    (store / "other").symlink_to(tmp_path)
    with pytest.raises(OSError):
        publish_exclusive(mount, Path("other/file"), b"x")
    assert (store / "nested/record").read_bytes() == b"a"


def test_git_free_replay(tmp_path: Path) -> None:
    m = make_fixture(tmp_path)
    binding = bind(tmp_path, True)
    key = sha256(canonical(asdict(binding))).hexdigest()
    results = {
        a + "/" + s: synthetic_worker(tmp_path, a + "/" + s, key)
        for a in m["finalists"]
        for s in (*SUITES, "guard")
    }
    export = tmp_path / "export.json"

    def run() -> subprocess.CompletedProcess[str]:
        export.write_bytes(
            canonical(
                dict(
                    manifest=binding.freeze_manifest_sha256,
                    binding=binding.scorer_binding_sha256,
                    synthetic=True,
                    outcomes=results,
                )
            )
        )
        return subprocess.run(
            [
                sys.executable,
                "-S",
                "score_frozen.py",
                "--synthetic",
                "export.json",
                digest(export),
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )

    success = run()
    assert (
        success.returncode == 0
        and success.stdout.strip() == "Held-out replay verified."
    )
    # The first plus outcome already fails. A forged base would leave the
    # binary score unchanged and gets a fresh export digest on each replay.
    for field, invalid in (("base", "invalid-status"), ("plus", None)):
        statuses = results["stock/humaneval"][field]
        saved = statuses[0]
        statuses[0] = invalid
        rejected = run()
        assert rejected.returncode == 1
        assert f"Invalid EvalPlus {field} status" in rejected.stderr
        statuses[0] = saved
    gsm = results["stock/gsm8k"]
    for key, invalid_value in (("max_new_tokens", 256), ("diagnostics", [])):
        saved = gsm[key]
        gsm[key] = invalid_value
        assert run().returncode == 1
        gsm[key] = saved
    row = gsm["diagnostics"][0]
    for key, bad in (
        ("generated_tokens", -1),
        ("generated_tokens", True),
        ("generated_tokens", 1537),
        ("finish_reason", "aborted"),
        ("completion_sha256", "x"),
        ("extracted_prediction", None),
        ("extracted_prediction", [1]),
    ):
        saved = row[key]
        row[key] = bad
        assert run().returncode == 1
        row[key] = saved
    gsm["transcripts"][0] = "changed"
    with pytest.raises(ValueError, match="Transcript digest"):
        separate_transcripts(dict(gsm), "gsm8k", 64)
    results["stock/math"]["scores"][0] = False
    assert run().returncode == 1
    del results["stock/math"]
    assert run().returncode == 1
    with pytest.raises(ValueError):
        verify(tmp_path)


def test_drift(tmp_path: Path) -> None:
    make_fixture(tmp_path)
    (tmp_path / "custody.py").write_text("# changed")
    with pytest.raises(ValueError):
        verify(tmp_path, fixture=True)


def test_metadata(tmp_path: Path) -> None:
    from metadata import KEYS

    stock = tmp_path / "stock"
    target = tmp_path / "moe"
    stock.mkdir()
    target.mkdir()
    cfg = dict.fromkeys(KEYS, 1)
    cfg.update(rope_theta=1000000)
    (stock / "generation_config.json").write_text('{"eos_token_id":[151645,151643]}')
    for path in (stock, target):
        (path / "config.json").write_bytes(canonical(cfg))
    check(target, stock, restore=True)
    check(target, stock)
    for key in KEYS:
        (target / "config.json").write_bytes(
            canonical({k: v for k, v in cfg.items() if k != key})
        )
        with pytest.raises((ValueError, KeyError)):
            check(target, stock)
    (target / "config.json").write_bytes(canonical(dict(cfg, rope_theta=10000)))
    with pytest.raises(ValueError):
        check(target, stock, restore=True)


def test_design() -> None:
    assert len(set(grid())) == 36
    assert digest(ROOT / "packages.json") == WORKSPACE
    assert len(read(ROOT / "packages.json")) == 108
    model = read(ROOT / "sources.json")["models"]
    assert all(len(m["sha"]) == 40 and m["weights"] for m in model)
    data = read(ROOT / "eligibility.json")
    accepted = []
    for i, item in data.items():
        assert item["claims"] == 0 and item["model"] == model[int(i)]
        assert set(item["screen"]) == set(SUITES)
        for row in item["screen"].values():
            assert row["quarantine"] == (row["gap"] > 2)
        if i != "0" and not any(row["quarantine"] for row in item["screen"].values()):
            accepted.append(i)
    assert set(accepted) == {str(i) for i in range(2, 23) if i != 17}
    audit = read(ROOT / "panels.json")
    assert max(audit["max_tfidf"], audit["max_minilm"]) < 0.5
    for s in SUITES:
        a, b = [audit["panels"][p][s] for p in ("open", "held")]
        assert (
            len(a) == 24
            and len(b) == RESERVED[s]
            and len(set(a + b + audit["canaries"][s])) == 40 + RESERVED[s]
        )


@pytest.mark.parametrize("kind", ["cosine", "lda", "ridge", "peer", "shuffled"])
def test_native_gate(kind: str) -> None:
    gen = torch.Generator().manual_seed(43)
    weights = gate(
        kind,
        torch.randn((128, 24), generator=gen),
        torch.rand((128, 64), generator=gen),
    )
    assert weights.shape == (72, 24) and not weights[-8:].count_nonzero()
    assert weights.isfinite().all() and weights[:64].count_nonzero()


def test_evalplus_items() -> None:
    row = dict(
        indices=[1, 4, 8],
        scores=[1, 0, 0],
        base=["pass", "fail", "pass"],
        plus=["pass", "fail", "fail"],
    )
    validate(row, "mbpp", [1, 4, 8], 3)
    with pytest.raises(ValueError):
        validate(dict(row, scores=[1, 0, 1]), "mbpp", [1, 4, 8], 3)


@pytest.mark.parametrize("bad", ["invalid-status", "Pass", 1, None, [], {}])
@pytest.mark.parametrize("field", ["base", "plus"])
def test_evalplus_vocabulary(bad: Any, field: str) -> None:
    row: dict[str, Any] = dict(indices=[5], scores=[0], base=["timeout"], plus=["fail"])
    validate(row, "mbpp", [5], 1)
    for value in ([bad], "pass", [], None):
        with pytest.raises(ValueError, match="Invalid EvalPlus"):
            validate({**row, field: value}, "mbpp", [5], 1)


def test_cost_and_sanity() -> None:
    c = compute("arm", dict(experts=64, width=256))
    assert c["active_expert_bytes"] == 8 * 3 * 1536 * 256 * 2
    assert c["linear_flops"] < compute("mergekit", {})["linear_flops"]
    with pytest.raises(ValueError):
        stock_sanity({s: dict(scores=[0] * 24) for s in SUITES})


def test_discordant_pairs() -> None:
    from paired import contrast

    arm = {"s": {"scores": [1, 1, 1, 1]}}
    stock = {"s": {"scores": [0, 0, 0, 0]}}
    assert contrast(arm, stock, ("s",))["p"] == 0.125
    assert contrast(stock, stock, ("s",))["p"] == 1.0


def test_matched_active_width() -> None:
    baseline = compute("mergekit", {})
    matched = compute("full_width", {})
    assert matched["active_expert_bytes"] == baseline["active_expert_bytes"]
    assert matched["linear_flops"] - baseline["linear_flops"] == 2 * 28 * 1536 * (
        99 - 4
    )
