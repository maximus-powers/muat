"""Exercise the joint gate without opening the study or extraction directories."""

import functools
import json
import operator
from pathlib import Path

import dev_2b_analyzer as dev
import joint_unseal_verifier as gate
import numpy as np
import pytest
import score_reserved_families as score
from channels import CONTROL, PRIMARY, SENSITIVITY, features, responses, supports
from protocol import FREEZE, START, digest, extractor, first_freeze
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
    i = next(k for k in study.rows if k >= 30)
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
    analysis = second["protocol"]["analysis"]
    assert analysis == {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}
    assert second["protocol"]["analysis_sha256"] == extractor.canonical(analysis)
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
        "missing_winner",
        "unknown_reason",
        "wrong_support_reason",
        "analysis",
        "schema",
        "sidecar",
        "support",
        "wrong_v1",
        "wrong_v2",
        "original_json",
        "original_npz",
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
    receipt = root / "030.json"
    try:
        if fault == "sidecar":
            edit(extractor.side_path(root, 0), {})
        elif fault == "support":
            data["cohorts"]["full"]["open_support"][PRIMARY]["N_eligible"] -= 1
        elif fault in ("wrong_v1", "wrong_v2"):
            i = 0 if fault == "wrong_v1" else 30
            rec = root / f"{i:03d}.json"
            obj = json.loads(rec.read_bytes())
            obj["identity"]["sources"] = frozen.sources["2" if i == 0 else "1"]
            edit(rec, obj)
            proof["receipts"][rec.name] = digest(rec)
            from archives import authenticate

            with pytest.raises(ValueError, match="source"):
                authenticate(frozen, proof, i)
        elif fault.startswith("original_"):
            edit(root / ("001." + fault.split("_")[1]), {})
        elif fault == "partial":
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
            proof["sources"]["2"]["multichannel_probes.py"] = "a" * 64
        elif fault == "analysis":
            data["protocol"]["analysis"]["grouped.py"] = "0" * 64
        elif fault == "missing_winner":
            data["cohorts"]["full"]["targets"]["open_items"]["winner"] = None
        elif fault in ("unknown_reason", "wrong_support_reason"):
            data["cohorts"]["full"]["targets"]["open_items"] = {
                "available": False,
                "winner": None,
                "reason": "empty_eligible_support"
                if fault == "wrong_support_reason"
                else "other",
            }
        elif fault == "schema":
            proof["schema_version"] = 1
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
            gate.verify(frozen)
        assert not (out / START).exists()
    finally:
        for path, raw in changes.items():
            path.write_bytes(raw)


def test_before_complete_and_freeze(study, tmp_path):
    from dataclasses import replace

    for root in (tmp_path, study.root):
        with pytest.raises(FileNotFoundError):
            score.score(replace(study, root=root, output=tmp_path))
        assert not (tmp_path / START).exists()


def test_joint_once(frozen):
    out = frozen.output
    before = {p: p.stat().st_mtime_ns for p in out.rglob("*")}
    assert gate.verify(frozen) == gate.verify(frozen)
    assert before == {p: p.stat().st_mtime_ns for p in out.rglob("*")}
    assert not (out / START).exists()
    result = score.score(frozen)
    assert (out / START).exists()
    for key, n in (("full", 37), ("parent_deduplicated", 20)):
        cohort = result["cohorts"][key]
        assert len(cohort["reserved_indices"]) == n
        for arms in cohort["targets"].values():
            assert set(arms) == {"col0", "wave2a", "wave2b", CONTROL}
            for metrics in arms.values():
                assert len(metrics["by_family"]) == 4
                assert 0 < metrics["permutation"]["p"] <= 1
                assert np.isfinite(metrics["pooled"]["r2"])
    with pytest.raises(FileExistsError):
        score.score(frozen)


def test_ordered_ledger(study):
    from archives import completion, ledger

    proof, _ = completion(study)
    path = study.root / "transfers_2b.json"
    original = path.read_bytes()
    rows = list(study.rows.values())
    plan = extractor.schedule(rows)
    assert len(plan) == 229 and plan[28]["index"] == plan[57]["index"] == 30
    try:
        for fault in ("order", "duplicate", "missing", "cap", "late"):
            book = json.loads(original)
            charges = book["attempts"]
            if fault == "order":
                charges[0], charges[1] = charges[1], charges[0]
            elif fault == "duplicate":
                charges.append(charges[-1])
            elif fault == "missing":
                charges.pop(29)
            elif fault == "late":
                charges[-1], charges[-2] = charges[-2], charges[-1]
            book["total"] = sum(x["charged_bytes"] for x in charges)
            if fault == "cap":
                book["total"] = extractor.TRANSFER_CAP + 1
            rewrite(path, book)
            with pytest.raises(ValueError):
                extractor.read_ledger(path, rows)
            with pytest.raises(ValueError):
                ledger(
                    study,
                    proof
                    | {"ledger_sha256": digest(path), "transfer_bytes": book["total"]},
                )
        expensive = [
            dict(c, charged_bytes=extractor.TRANSFER_CAP + 1) for c in plan[:1]
        ]
        with pytest.raises(ValueError):
            extractor.validate_book(
                {
                    "cap": extractor.TRANSFER_CAP,
                    "total": extractor.TRANSFER_CAP + 1,
                    "attempts": expensive,
                },
                expensive,
            )
    finally:
        path.write_bytes(original)


def test_support_rebuilds_lineages(study):
    from synthetic import metadata

    ids = sorted(study.rows)
    meta = {i: metadata() | {"legacy_verified": i != 0} for i in ids}
    meta[30]["target_valid"][1] = False
    meta[30]["reasons"]["target"][1] = "contains_unk_token"
    result = supports(study.rows, meta, ids)
    assert result[PRIMARY]["N_eligible"] == 198
    assert result[SENSITIVITY]["N_eligible"] == 199
    for scope in result.values():
        assert scope["excluded"]["30"] == ["contains_unk_token"]
        assert 30 not in scope["allowed_indices"]
        assert (
            sorted(functools.reduce(operator.iadd, scope["strata"], []))
            == scope["representatives"]
        )
    assert supports(study.rows, meta, [0, 30])[PRIMARY]["status"] == "unavailable"


def test_recovery_rehearsal(study, monkeypatch):
    from dataclasses import replace

    from archives import completion, decode, ledger

    rows = list(study.rows.values())
    root = study.root.parent / "rehearsal"
    root.mkdir()
    spec = root / "amendment.json"
    spec.write_text(json.dumps(study.spec, sort_keys=True, separators=(",", ":")))
    monkeypatch.setattr(extractor, "AMENDMENT", spec)
    monkeypatch.setattr(extractor, "amendment", lambda: study.spec)
    from types import SimpleNamespace

    cpu_stub = SimpleNamespace(mps=SimpleNamespace(empty_cache=lambda: None))
    monkeypatch.setattr(extractor, "torch", cpu_stub)
    original, _ = completion(study)
    for i in study.rows:
        if i < 30:
            for ext in ("npz", "json"):
                name = f"{i:03d}.{ext}"
                (root / name).write_bytes((study.root / name).read_bytes())
    archive = root.parent / "overnight/track2b/stop_01_archive"
    book = root / "transfers_2b.json"
    book.write_bytes((archive / "transfers_2b_prefix29.json").read_bytes())
    visits = []

    def side(row, destination):
        assert json.loads(book.read_bytes())["attempts"][-1] == extractor.charge(
            row, True
        )
        visits.append(row["index"])
        return json.loads(extractor.side_path(study.root, row["index"]).read_bytes())

    def collect(row, destination):
        i = row["index"]
        assert json.loads(book.read_bytes())["attempts"][-1] == extractor.charge(row)
        visits.append(i)
        with np.load(study.root / f"{i:03d}.npz") as z:
            arrays = {k: z[k] for k in extractor.SCHEMA}
        return arrays, json.loads((study.root / f"{i:03d}.json").read_bytes())[
            "eligibility"
        ]

    monkeypatch.setattr(extractor, "legacy", side)
    monkeypatch.setattr(extractor, "collect", collect)
    extractor.run(root, rows)
    extractor.run(root, rows)
    assert visits == sorted(study.rows)
    recovered = replace(study, root=root)
    proof, _ = completion(recovered)
    ledger(recovered, proof)
    for i in study.rows:
        a, b = decode(study, original, i), decode(recovered, proof, i)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])


def test_constant_dev_target_does_not_disable_siblings(study, tmp_path, monkeypatch):
    from dataclasses import replace

    import protocol

    monkeypatch.setattr(protocol, "DRAWS", 3)
    first = first_freeze()["cohorts"]["full"]
    allowed = set(first["allowed_indices"])
    reps = set(first["representatives"])

    def load(rows):
        loss = study.load(rows).copy()
        items = np.arange(768).reshape(8, 96)[:, 64:].ravel()
        for j, row in enumerate(rows):
            if row["index"] in allowed:
                loss[j, items] += 1.0
                loss[j, items, items % 4] -= 1.0
                if row["index"] in reps:
                    loss[j, items, items % 4] = 0.125
        return loss

    data = replace(study, output=tmp_path, load=load)
    frozen = dev.develop(data)
    targets = frozen["cohorts"]["full"]["targets"]
    unavailable = {
        "available": False,
        "winner": None,
        "reason": "undefined_pooled_dev_objective",
    }
    assert targets[protocol.T1] == unavailable
    assert targets[protocol.T2]["winner"] in targets[protocol.T2]["ladder"]
    assert targets[protocol.T2]["permutations"]["nested"]["p_value"] is None
    assert np.isfinite(targets[protocol.T2]["nested"]["pooled_grouped_r2"])
    gate.verify(data)
    result = score.score(data)["cohorts"]["full"]["targets"]
    assert result[protocol.T1] == unavailable
    assert np.isfinite(result[protocol.T2]["wave2b"]["pooled"]["r2"])


def test_preflight_failure_never_calls_start(study, tmp_path, monkeypatch):
    from dataclasses import replace

    def unexpected(*args, **kwargs):
        pytest.fail("Preflight must finish before start")

    monkeypatch.setattr(score, "start", unexpected)
    with pytest.raises(FileNotFoundError):
        score.score(replace(study, output=tmp_path))
    assert not (tmp_path / START).exists()
