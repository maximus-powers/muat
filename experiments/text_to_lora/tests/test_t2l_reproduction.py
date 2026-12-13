"""Released-checkpoint pins, head-order binding, labels, and runner defaults.

All stdlib: the vendored loader, vLLM, and torch are never imported here.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

EXPERIMENT_ROOT = Path(__file__).resolve().parent.parent
RELEASED_KEYS = (
    "heads.v_proj.weight",
    "heads.v_proj.bias",
    "heads.q_proj.weight",
    "heads.q_proj.bias",
    "mean_recon_target.A.v_proj",
    "mean_recon_target.A.q_proj",
    "AB_offset.B.v_proj",
    "AB_offset.B.q_proj",
    "layer_type_encoder.weight",
)


def test_module_order_is_bound_from_checkpoint_keys() -> None:
    from muat.released_checkpoint import (
        RELEASED_MODULE_TO_INT,
        bind_module_order,
        checkpoint_module_order,
    )

    # Real released hypermod.pt has heads.* in [v_proj, q_proj] and AB_offset.*
    # in [q_proj, v_proj]; heads.* alone defines module_to_int while auxiliary
    # prefixes must match the module set.
    real_layout_keys = (
        "heads.v_proj.weight",
        "heads.v_proj.bias",
        "heads.q_proj.weight",
        "heads.q_proj.bias",
        "mean_recon_target.A.v_proj",
        "mean_recon_target.A.q_proj",
        "AB_offset.B.q_proj",
        "AB_offset.B.v_proj",
        "layer_type_encoder.weight",
    )
    assert checkpoint_module_order(real_layout_keys) == ["v_proj", "q_proj"]
    hypermod = SimpleNamespace(module_to_int={"q_proj": 0, "v_proj": 1})
    receipt = bind_module_order(
        hypermod, list(real_layout_keys), expected=RELEASED_MODULE_TO_INT
    )
    assert hypermod.module_to_int == {"v_proj": 0, "q_proj": 1}
    assert receipt["rebound"] is True


def test_module_order_disagreement_and_unexpected_order_fail() -> None:
    from muat.released_checkpoint import bind_module_order, checkpoint_module_order

    bad_set = [
        "heads.v_proj.weight",
        "heads.q_proj.weight",
        "AB_offset.B.k_proj",
        "AB_offset.B.v_proj",
    ]
    for call in (
        lambda: checkpoint_module_order(bad_set),
        lambda: checkpoint_module_order(["layer_type_encoder.weight"]),
        lambda: bind_module_order(
            SimpleNamespace(module_to_int={}),
            ["heads.q_proj.w", "heads.v_proj.w"],
            expected={"v_proj": 0, "q_proj": 1},
        ),
    ):
        try:
            call()
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def test_released_digest_is_pinned(tmp_path: Path) -> None:
    from muat.released_checkpoint import (
        RELEASED_HYPERMOD_SHA256,
        RELEASED_REVISION,
        verify_released_digest,
    )

    assert RELEASED_REVISION == "6e571eda2188b216f027263cd28c99c0fdcf2fa3"
    assert RELEASED_HYPERMOD_SHA256.startswith("0d9a0862b1dc")
    blob = tmp_path / "hypermod.pt"
    blob.write_bytes(b"not the release")
    try:
        verify_released_digest(blob)
        raise AssertionError("a different file must be refused")
    except ValueError:
        pass
    own = hashlib.sha256(b"not the release").hexdigest()
    assert verify_released_digest(blob, expected=own) == own


def test_reproduction_labels_and_benchmark_filter() -> None:
    from muat.benchmark_eval import parse_benchmarks
    from muat.eval import BENCHMARK_ORDER
    from muat.recon_report import reproduction_label

    assert reproduction_label("vllm", 0) == "Exact Upstream Repro"
    assert reproduction_label("hf_peft", 0) == "HF/PEFT Port"
    assert reproduction_label("hf_peft", 100) == "HF/PEFT Port (Subsample)"
    assert parse_benchmarks("all") == BENCHMARK_ORDER
    assert parse_benchmarks("openbookqa") == ("openbookqa",)
    assert parse_benchmarks("mbpp,gsm8k") == ("gsm8k", "mbpp")
    try:
        parse_benchmarks("gsm8k,unknown")
        raise AssertionError("unknown benchmark must be refused")
    except ValueError:
        pass


def test_upstream_eval_results_average_eval_descs(tmp_path: Path) -> None:
    from muat.benchmark_eval import parse_upstream_eval_results

    rows = [
        {"split": "eval_descs", "results": {"acc": 0.75}},
        {"split": "eval_descs", "results": {"acc": 0.73}},
        {"split": "eval_descs", "results": {"acc": 0.77}},
        {"split": "random_descs", "results": {"acc": 0.10}},
    ]
    (tmp_path / "eval_results").mkdir()
    path = tmp_path / "eval_results" / "openbookqa_eval_results.json"
    path.write_text(json.dumps({"openbookqa": rows}), encoding="utf-8")
    out = parse_upstream_eval_results(tmp_path, ["openbookqa"])
    assert abs(out["scores"]["openbookqa"] - 75.0) < 1e-9
    assert "avg" not in out["scores"]
    assert out["n_loras_per_benchmark"] == {"openbookqa": 3}

    from muat.recon_report import build_recon_comparison_table

    sub_table = build_recon_comparison_table(
        official_repro=out["scores"],
        official_label="Exact Upstream Repro",
        benchmarks=["openbookqa"],
    )
    assert [r["benchmark"] for r in sub_table["rows"]] == ["openbookqa"]
    assert "| AVG |" not in sub_table["markdown"]
    assert sub_table["includes_full_suite_avg"] is False

    full_table = build_recon_comparison_table()
    assert full_table["includes_full_suite_avg"] is True
    assert full_table["rows"][-1]["benchmark"] == "avg"


def _main_defaults() -> dict[str, object]:
    tree = ast.parse((EXPERIMENT_ROOT / "muat" / "modal_runner.py").read_text())
    main = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    consts = {
        t.id: ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    names = [a.arg for a in main.args.args]
    values = [
        consts[d.id] if isinstance(d, ast.Name) else ast.literal_eval(d)
        for d in main.args.defaults
    ]
    return dict(zip(names[len(names) - len(values) :], values, strict=True))


def test_runner_defaults_to_official_full_split_eval() -> None:
    from muat import modal_runner

    defaults = _main_defaults()
    assert defaults["eval_limit"] == 0
    assert defaults["backend"] == "vllm"
    assert defaults["benchmarks"] == "all"
    assert defaults["split_mode"] == "clean_family_disjoint"
    assert "vllm==0.5.4" in modal_runner.VLLM_PIP_PINS
    assert "transformers==4.46.2" in modal_runner.VLLM_PIP_PINS
    assert "peft==0.15.2" in modal_runner.VLLM_PIP_PINS
    assert "pyarrow==20.0.0" in modal_runner.VLLM_PIP_PINS
    assert "setuptools==80.3.1" in modal_runner.VLLM_PIP_PINS
    assert "pyairports-2.1.1" in modal_runner.PYAIRPORTS_PIN
    assert modal_runner.VLLM_PYTHON_VERSION == "3.11"
    src = (EXPERIMENT_ROOT / "muat" / "modal_runner.py").read_text()
    assert "image=eval_vllm_image" in src


def test_readme_documents_rslora_scale_difference() -> None:
    text = (EXPERIMENT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "use_rslora" in text and "16 / 8" in text and "16 / sqrt(8)" in text
