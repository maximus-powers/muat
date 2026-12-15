"""Exercise the joint gate without opening the study or extraction directories."""

import json
from pathlib import Path

import dev_2b_analyzer as dev
import joint_unseal_verifier as gate
import numpy as np
import pytest
import score_reserved_families as score
from channels import features, responses
from protocol import FREEZE, START, digest, first_freeze
from synthetic import inputs, rewrite


@pytest.fixture(scope="module")
def study():
    with inputs() as data:
        yield data


def test_first_freeze(study, monkeypatch):
    first = first_freeze()
    assert len(first["cohorts"]["full"]["representatives"]) == 122
    missing = study.output / "missing.json"
    monkeypatch.setattr("protocol.FIRST", missing)
    with pytest.raises(FileNotFoundError):
        first_freeze()
    rewrite(missing, first | {"cohorts": {"full": {}}})
    with pytest.raises(ValueError, match="digest"):
        first_freeze()


def test_feature_hygiene(study):
    i = first_freeze()["cohorts"]["full"]["allowed_indices"][0]
    with np.load(study.root / f"{i:03d}.npz") as z:
        row = dict(z)
    row["last_drift_valid"][:] = False
    x = features(row)
    for key in ("target", "greedy_ids", "fixed_ids", "replay_ids", "last_drift"):
        row[key][:] = 999
    for name, part in features(row).items():
        np.testing.assert_equal(part, x[name])
    row["last_drift_valid"][0] = True
    assert not np.array_equal(x["internal"], features(row)["internal"])
    y = responses(np.stack([row["target"]]))
    assert y["open_items"].shape == (1, 32)
    np.testing.assert_allclose(y["open_relative"], 0)


@pytest.fixture(scope="module")
def frozen(study):
    allowed = first_freeze()["cohorts"]["full"]["allowed_indices"]
    seen = set()
    original = Path.open
    original_load = study.load

    def spy(path, *args, **kwargs):
        if path.parent == study.root and path.stem.isdigit():
            assert int(path.stem) in allowed
            seen.add(int(path.stem))
        return original(path, *args, **kwargs)

    def load(rows):
        assert [r["index"] for r in rows] == allowed
        return original_load(rows)

    class DevRows(dict):
        def __getitem__(self, key):
            assert key in allowed
            return super().__getitem__(key)

        def __iter__(self):
            raise AssertionError("Do not enumerate the reserved metadata")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study, "rows", DevRows(study.rows))
        patch.setattr(Path, "open", spy)
        patch.setattr(study, "load", load)
        dev.develop(study)
    assert seen == set(allowed)
    path = study.output / FREEZE
    assert path.with_suffix(".sha256").read_text().split()[0] == digest(path)
    return study


def test_dev_only(frozen):
    second = json.loads((frozen.output / FREEZE).read_bytes())
    for key, cohort in second["cohorts"].items():
        first = first_freeze()["cohorts"][key]
        assert cohort["allowed_indices"] == first["allowed_indices"]
        assert cohort["representatives"] == first["representatives"]
        for name in (
            "open_items",
            "open_relative",
            "open_domain",
            "T1_accuracy_8d",
            "T3_item_contrasts_768d",
        ):
            target = cohort["targets"][name]
            assert target["winner"] in target["ladder"]
            assert 0 < target["permutations"]["nested"]["p"] <= 1


@pytest.mark.parametrize(
    "fault",
    [
        "partial",
        "npz",
        "tensor",
        "embedded",
        "shape",
        "ledger",
        "source",
        "choices",
        "indices",
        "winner",
        "schema",
    ],
)
def test_rejected_before_start(frozen, fault):
    root, out = frozen.root, frozen.output
    changes = {}

    def edit(path, value):
        changes[path] = path.read_bytes()
        rewrite(path, value)

    complete = root / "complete_2b.json"
    proof = json.loads(complete.read_bytes())
    manifest = out / FREEZE
    data = json.loads(manifest.read_bytes())
    receipt = root / next(iter(proof["receipts"]))
    try:
        if fault == "partial":
            proof["receipts"].popitem()
        elif fault == "npz":
            edit(receipt.with_suffix(".npz"), {})
        elif fault in ("embedded", "shape"):
            path = receipt.with_suffix(".npz")
            changes[path] = path.read_bytes()
            with np.load(path) as archive:
                arrays = dict(archive)
            if fault == "embedded":
                arrays["identity"] = "{}"
            else:
                arrays["observation"] = arrays["observation"][:1]
            np.savez_compressed(path, **arrays)
            record = json.loads(receipt.read_bytes())
            edit(receipt, record | {"npz_sha256": digest(path)})
            proof["receipts"][receipt.name] = digest(receipt)
        elif fault == "tensor":
            record = json.loads(receipt.read_bytes())
            record["identity"]["weights_sha256"] = "0" * 64
            edit(receipt, record)
            proof["receipts"][receipt.name] = digest(receipt)
        elif fault == "ledger":
            path = root / "transfers_2b.json"
            ledger = json.loads(path.read_bytes())
            ledger["total"] = proof["transfer_bytes"] = 80_530_636_801
            edit(path, ledger)
            proof["ledger_sha256"] = digest(path)
        elif fault == "source":
            proof["sources"]["multichannel_probes.py"] = "a" * 64
        elif fault == "schema":
            proof["schema_version"] = 2
        elif fault == "choices":
            data["cohorts"] = {"full": "pending"}
        elif fault == "indices":
            data["cohorts"]["full"]["allowed_indices"][0] = -1
        else:
            data["cohorts"]["full"]["targets"]["open_items"]["winner"] = "pending"
        edit(complete, proof)
        data["protocol"]["complete_sha256"] = digest(complete)
        edit(manifest, data)
        side = manifest.with_suffix(".sha256")
        changes[side] = side.read_bytes()
        side.write_text(f"{digest(manifest)}  {manifest.name}\n")
        with pytest.raises(ValueError):
            gate.start(frozen)
        assert not (out / START).exists()
    finally:
        for path, raw in changes.items():
            path.write_bytes(raw)


def test_joint_once(frozen):
    out = frozen.output
    with pytest.raises(FileNotFoundError):
        score.score(frozen)
    gate.start(frozen)
    with pytest.raises(FileExistsError):
        gate.start(frozen)
    manifest = out / FREEZE
    side = manifest.with_suffix(".sha256")
    raw, checksum = manifest.read_bytes(), side.read_bytes()
    manifest.write_bytes(raw + b" ")
    side.write_text(f"{digest(manifest)}  {manifest.name}\n")
    with pytest.raises(ValueError):
        score.score(frozen)
    manifest.write_bytes(raw)
    side.write_bytes(checksum)
    result = score.score(frozen)
    for key, n in (("full", 37), ("parent_deduplicated", 20)):
        cohort = result["cohorts"][key]
        assert len(cohort["reserved_indices"]) == n
        for arms in cohort["targets"].values():
            assert set(arms) == {"col0", "wave2a", "wave2b"}
            for metrics in arms.values():
                assert len(metrics["by_family"]) == 4
                assert 0 < metrics["permutation"]["p"] <= 1
                assert np.isfinite(metrics["pooled"]["r2"])
    with pytest.raises(FileExistsError):
        score.score(frozen)
