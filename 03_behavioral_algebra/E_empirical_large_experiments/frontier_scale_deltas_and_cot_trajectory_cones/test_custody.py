"""Synthetic volume faults after a successful reservation."""

from pathlib import Path
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import modal
import pytest

from cone_eval import custody, jobs
from cone_eval.custody import HERE, digest, read
from cone_eval.harness import inventory


@pytest.mark.parametrize(
    "target",
    [
        *(f"captures/{i}.pt" for i in range(2, 14)),
        "exports/2/base/model.safetensors",
        "lock.json",
    ],
)
@pytest.mark.parametrize("delete", [True, False])
def test_reloaded_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, target: str, delete: bool
) -> None:
    root = tmp_path / "volume"
    study = tmp_path / "example"
    study.mkdir()
    binding_path = study / "scorer_binding.json"
    binding_path.write_bytes(b"fixture")
    binding = digest(binding_path)
    auth = "human:" + str(uuid4())
    frozen: dict[str, Any] = {"captures": {}, "files": {}, "stage2_eligible": True}
    for i in range(2, 14):
        p = root / "captures" / f"{i}.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(bytes([i]))
        frozen["captures"][p.name] = digest(p)
    for label in custody.layout(study):
        path = root / "exports" / label
        path.mkdir(parents=True)
        for file in ("tokenizer.json", "model.safetensors"):
            (path / file).write_bytes(b"a")
        frozen["files"][label] = inventory(path)
    k = custody.key(study)
    values: dict[str, Any] = {
        k + ":approval": {"binding": binding, "authorization": auth}
    }

    class Registry:
        def get(self, key: str) -> Any:
            return values.get(key)

        def contains(self, key: str) -> bool:
            return key in values

        def put(self, key: str, value: Any, *, skip_if_exists: bool) -> bool:
            assert skip_if_exists and key not in values
            values[key] = value
            return True

    class Volume:
        committed = False

        def commit(self) -> None:
            assert k in values
            self.committed = True

        def reload(self) -> None:
            assert self.committed
            assert set(read(root / "lock.json")) == {
                "owner_id",
                "binding_sha256",
                "authorization_sha256",
                "claim_sha256",
            }
            p = root / target
            if delete:
                p.unlink()
            else:
                p.write_bytes(b"z")

    for module in (jobs, custody):
        monkeypatch.setattr(module, "state", lambda _: root)
    monkeypatch.setattr(jobs, "verify", lambda _: frozen)
    monkeypatch.setattr(modal, "current_function_call_id", lambda: "fc-test")
    monkeypatch.setattr(modal, "current_input_id", lambda: "in-test")
    monkeypatch.setenv("MODAL_TASK_ID", "ta-test")
    evaluator = Mock(side_effect=AssertionError("Evaluator reached"))
    monkeypatch.setattr(jobs, "evaluate", evaluator)
    with pytest.raises(
        (FileNotFoundError, ValueError),
        match="lock.json|capture|checkpoint|Incomplete export|Lock reload",
    ):
        jobs.reserved(study, Registry(), Volume(), binding, auth)
    evaluator.assert_not_called()
    assert k in values and not (root / "heldout").exists()


def test_semantic_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    from behavioral_fingerprinting.decontamination import scan_overlap

    from cone_eval.evidence import semantic_passed

    report = scan_overlap(
        {"left": ["five sheep"]},
        {"right": ["a flock of lambs"]},
        embed=lambda _: [0.4, 0.8],
    )
    assert report.max_sim > 0.99 and not report.passed
    cert = read(HERE / "results/semantic.json")
    assert not semantic_passed(cert, digest(HERE / "splits.json"))
    monkeypatch.setattr(jobs, "verify", lambda _: {"stage2_eligible": False})
    with pytest.raises(ValueError, match="Screening failed"):
        jobs.reserved(HERE, None, None, digest(HERE / "scorer_binding.json"), "")


def test_mink() -> None:
    from dataclasses import asdict

    from behavioral_fingerprinting.decontamination import (
        per_benchmark_mink_eligibility_matrix,
    )

    from cone_eval.evidence import mink_passed

    row = read(HERE / "results/mink.json")
    matrix = per_benchmark_mink_eligibility_matrix(row["pairs"])
    for i, columns in row["matrix"].items():
        for name, cell in columns.items():
            assert asdict(matrix[i][name]) == cell
    sha = digest(HERE / "models.json")
    assert mink_passed(row, sha) == all(
        c["eligible"] for r in row["matrix"].values() for c in r.values()
    )
    row["matrix"]["11"]["math_500"]["gap"] += 1
    with pytest.raises(ValueError, match="Min-K"):
        mink_passed(row, sha)


def test_math_inherits_upstream_behavior() -> None:
    import ast

    task = ast.parse((HERE / "cone_eval/math_subset.py").read_text())
    overrides = [
        node
        for node in ast.walk(task)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "replace"
    ]
    (config,) = overrides
    assert ast.unparse(config.args[0]) == "math_500"
    fields = {kw.arg: kw.value for kw in config.keywords}
    assert set(fields) == {
        "name",
        "hf_repo",
        "generation_size",
        "few_shots_split",
        "few_shots_select",
    }
    assert ast.literal_eval(fields["generation_size"]) >= 1536
