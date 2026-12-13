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
