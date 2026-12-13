"""Static checks on the Modal runner and package hygiene (stdlib only)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
BANNED_NAME_PARTS = ("lane", "stage1", "flagship", "astra", "carbon", "tutor", "prereg")


def _modal_functions() -> dict[str, dict[str, str]]:
    tree = ast.parse((PKG / "modal_app.py").read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute)
                        and dec.func.attr == "function"):
                    kws = {kw.arg: ast.unparse(kw.value) for kw in dec.keywords}
                    kws["_gen"] = str(any(isinstance(n, ast.Yield | ast.YieldFrom)
                                          for n in ast.walk(node)))
                    out[node.name] = kws
    return out


def test_modal_functions_pin_resources_and_retries() -> None:
    funcs = _modal_functions()
    assert {"code_judge", "cpu_preflight", "run_gpu"} <= set(funcs)
    for name, kw in funcs.items():
        if kw["_gen"] == "True":
            assert "retries" not in kw, name
        else:
            assert kw.get("retries") == "0", name
        for res in ("cpu", "memory"):
            a, b = kw[res].strip("()").split(", ")
            assert a == b, (name, res)


def test_code_judge_is_isolated() -> None:
    judge = _modal_functions()["code_judge"]
    assert judge["block_network"] == "True"
    assert judge["secrets"] == "[]" and judge["volumes"] == "{}"
    assert judge["gpu"] == "None"


def test_gpu_run_requires_explicit_flag_and_no_uploads() -> None:
    src = (PKG / "modal_app.py").read_text()
    assert "if not confirm_gpu_run:" in src
    banned = ("push_to_hub(", "upload_file(", "upload_folder(", "create_repo(",
              "create_commit(")
    for path in PKG.rglob("*.py"):
        if path.parent.name != "tests":
            text = path.read_text()
            assert not any(b in text for b in banned), path


def test_vol_paths_are_resolved_strictly() -> None:
    src = (PKG / "modal_app.py").read_text()
    assert 'Path("/vol").resolve(strict=True)' in src


def test_no_process_jargon_in_names() -> None:
    for path in PKG.rglob("*"):
        if "__pycache__" in path.parts:
            continue
        assert not any(b in path.name.lower() for b in BANNED_NAME_PARTS), path
        if path.suffix != ".py":
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            name = getattr(node, "name", None) or getattr(node, "id", None)
            if isinstance(name, str):
                hit = any(b in name.lower() for b in BANNED_NAME_PARTS)
                assert not hit, (path, name)


def test_markdown_has_no_local_links() -> None:
    for path in PKG.glob("*.md"):
        text = path.read_text()
        assert "file://" not in text and "sidecar://" not in text, path


def test_python_files_are_small_and_within_88_columns() -> None:
    for path in PKG.rglob("*.py"):
        lines = path.read_text().splitlines()
        assert len(lines) <= 500, (path, len(lines))
        long = [i + 1 for i, line in enumerate(lines) if len(line) > 88]
        assert not long, (path, long[:5])
        assert not [i for i, line in enumerate(lines) if line != line.rstrip()], path


def test_every_module_has_a_docstring() -> None:
    for path in PKG.glob("*.py"):
        tree = ast.parse(path.read_text())
        assert ast.get_docstring(tree), path
        assert re.search(r"\w", ast.get_docstring(tree) or "")


def _load_driver():
    import importlib.util
    import sys
    import types

    class _FakeImage:
        def uv_pip_install(self, *_a, **_k):
            return self

        def add_local_dir(self, *_a, **_k):
            return self

    class _FakeApp:
        app_id = "ap-mock"

        def function(self, **_k):
            return lambda fn: types.SimpleNamespace(
                fn=fn, remote=None, remote_gen=None
            )

        def local_entrypoint(self):
            return lambda fn: fn

    fake_modal = types.SimpleNamespace(
        Image=types.SimpleNamespace(debian_slim=lambda **_k: _FakeImage()),
        Volume=types.SimpleNamespace(
            from_name=lambda *_a, **_k: types.SimpleNamespace(read_only=object)
        ),
        Secret=types.SimpleNamespace(from_name=lambda *_a, **_k: object()),
        App=lambda *_a, **_k: _FakeApp(),
    )
    prev = sys.modules.get("modal")
    sys.modules["modal"] = fake_modal
    try:
        spec = importlib.util.spec_from_file_location(
            "_modal_driver_audit", PKG / "modal_app.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if prev is None:
            sys.modules.pop("modal", None)
        else:
            sys.modules["modal"] = prev

    return mod


def test_stop_before_test_skips_judge_reservation() -> None:
    mod = _load_driver()

    def run_case(stop_flag: bool) -> tuple[list[str], list[tuple[object, bool]]]:
        reserved: list[str] = []
        finalized: list[tuple[object, bool]] = []
        judge_calls: list[object] = []
        mod.audit_driver_source = lambda: {"ok": True}
        mod._guard = lambda: ("guard", 14.5)
        mod._write_local = lambda name, _doc: Path(name)
        mod.code_judge.remote_gen = lambda w: judge_calls.append(w)
        mod.run_gpu.remote = lambda *_a: {
            "elapsed_s": 1.0,
            "judge_elapsed_s": [],
            "status": "stopped_before_test" if stop_flag else "completed",
            "frozen": None,
            "iut": None,
        }

        def fake_reserve(_g, _c, stage, *_rest):
            reserved.append(stage)
            return f"entry_{stage}"

        def fake_finalize(_g, entry, **kw):
            if entry is not None:
                finalized.append((entry, bool(kw.get("succeeded"))))

        mod._reserve = fake_reserve
        mod._finalize = fake_finalize
        mod.main(
            mode="run-gpu",
            confirm_gpu_run=True,
            run_id="mock_run",
            stop_before_test=stop_flag,
        )
        assert not judge_calls
        return reserved, finalized

    dev_res, dev_fin = run_case(True)
    assert dev_res == ["gpu_run"]
    assert dev_fin == [("entry_gpu_run", True)]

    full_res, full_fin = run_case(False)
    assert full_res == ["gpu_run", "code_judge"]
    assert full_fin == [("entry_gpu_run", True), ("entry_code_judge", True)]


def test_saved_analysis_is_read_only_and_reserves_only_one_cpu_worker():
    mod = _load_driver()
    assert mod.audit_driver_source()["ok"]
    settings = _modal_functions()["analyze_saved_banks"]
    assert settings["volumes"] == "{'/vol': volume.read_only()}"
    assert settings["secrets"] == "[]" and "gpu" not in settings
    assert settings["cpu"] == "(PREFLIGHT_CPU, PREFLIGHT_CPU)"
    assert settings["memory"] == "(PREFLIGHT_MEM_MB, PREFLIGHT_MEM_MB)"
    assert settings["timeout"] == "PREFLIGHT_TIMEOUT"
    reserved, finalized, writes = [], [], []
    mod._guard = lambda: ("guard", 10)
    mod._reserve = lambda *args: reserved.append(args) or "entry"
    mod._finalize = lambda *args, **kw: finalized.append((args, kw))
    mod._write_local = lambda name, doc: writes.append((name, doc))
    mod.analyze_saved_banks.remote = lambda *args: {"ids": args, "elapsed_s": 3}
    mod.main(mode="analyze-saved-banks", run_id="run", baseline_run_id="old")
    rate = mod.rate_per_hour(mod.PREFLIGHT_CPU, mod.PREFLIGHT_MEM_MB)
    assert reserved == [
        ("guard", 10, "analyze_saved_banks", mod.PREFLIGHT_TIMEOUT, 1, rate)
    ]
    assert finalized == [
        (("guard", "entry"), {"succeeded": True, "worker_elapsed_secs": [3]})
    ]
    assert len(writes) == 1
    assert writes[0][0].startswith("saved_analysis_run_")
    assert writes[0][1] == {"ids": ("run", "old"), "elapsed_s": 3}


def test_replay_does_not_open_benchmarks_or_mutate_artifacts():
    forbidden = {
        "ready", "finish", "build_prompt_sets", "load_dataset", "load_benchmark",
        "score_panel", "run_gpu", "code_judge", "write_text", "write_bytes",
        "commit", "unlink", "mkdir", "save", "cuda",
    }
    for path in [*PKG.glob("saved_*.py"), PKG / "development.py"]:
        for call in ast.walk(ast.parse(path.read_text())):
            if not isinstance(call, ast.Call):
                continue
            name = getattr(call.func, "id", None) or getattr(call.func, "attr", "")
            assert name not in forbidden, (path, name)
