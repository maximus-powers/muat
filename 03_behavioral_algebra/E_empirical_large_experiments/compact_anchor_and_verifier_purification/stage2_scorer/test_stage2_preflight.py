from pathlib import Path

import pytest

from score_frozen import check_files
from stage2_scorer.evaluate_heldout import authorize


def test_closed_by_default() -> None:
    with pytest.raises(PermissionError):
        authorize(None, "a" * 64)
    with pytest.raises(PermissionError):
        authorize("a" * 64, "b" * 64)


def test_tamper(tmp_path: Path) -> None:
    f = tmp_path / "record"
    f.write_text("edited")
    with pytest.raises(ValueError):
        check_files(tmp_path, {"record": "0" * 64})


def test_scoring_import_graph_excludes_execution_and_training() -> None:
    import ast

    from resources import HERE

    pending = [HERE / "analysis_run.py", HERE / "stage2_scorer/evaluate_heldout.py"]
    visited = set()
    while pending:
        file = pending.pop()
        if file in visited:
            continue
        visited.add(file)
        tree = ast.parse(file.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                assert getattr(node.func, "id", "") not in {
                    "verify",
                    "compile_pairs",
                    "fit_native",
                    "exec",
                    "eval",
                }
                assert getattr(node.func, "attr", "") not in {
                    "verify",
                    "compile_pairs",
                    "fit_native",
                }
            modules = []
            if isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            elif isinstance(node, ast.Import):
                modules = [mod.name for mod in node.names]
            for module in modules:
                assert module not in {"verify_fit", "training", "sqlite3"}
                path = HERE / f"{module}.py"
                if path.is_file():
                    pending.append(path)


def test_controls_required() -> None:
    from score_frozen import require_controls

    with pytest.raises(ValueError, match="pure_scale_delta_transport"):
        require_controls({"matched_lora_rft", "unfiltered_self_distillation"})


def test_frozen_native_agreement() -> None:
    import json

    from resources import HERE
    from score_frozen import require_controls

    root = HERE / "results"
    data = json.loads((root / "validation.json").read_text())
    audit = json.loads((root / "validation_native.json").read_text())
    require_controls(set(data["metrics"]))
    assert set(audit) == set(data["native"])
    for name, entry in audit.items():
        assert entry["max_byte_score_error"] < 1e-4
        assert abs(entry["full_vocab_ppl"] - data["native"][name]["ppl"]) < 0.001
        assert 0 < data["native"][name]["ppl_ratio"] <= 1.01
    assert min(data["predictions"]["small"]["counts"]) > 0
