"""Stdlib-only AST check for the Modal runner's resource and upload invariants.

Kept free of third-party and relative imports so it can be loaded by file path
on a laptop, in CI, and inside the Modal container alike.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

FORBIDDEN_HUB_UPLOAD_CALLS: frozenset[str] = frozenset(
    {
        "create_commit",
        "create_repo",
        "push_to_hub",
        "upload_file",
        "upload_folder",
        "upload_large_folder",
    }
)


def verify_runner_ast(runner_path: Path | None = None) -> dict[str, Any]:
    """AST-verify retries=0, hard resource tuples, 7B gate, and zero Hub uploads."""
    path = runner_path or Path(__file__).resolve().with_name("modal_runner.py")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    consts: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name):
                try:
                    consts[tgt.id] = ast.literal_eval(node.value)
                except ValueError:
                    continue

    def _eval(expr: ast.expr) -> Any:
        if isinstance(expr, ast.Name) and expr.id in consts:
            return consts[expr.id]
        if isinstance(expr, ast.Tuple):
            return tuple(_eval(e) for e in expr.elts)
        if isinstance(expr, ast.List) and not expr.elts:
            return []
        if isinstance(expr, ast.Constant):
            return expr.value
        return ast.unparse(expr)

    funcs: dict[str, dict[str, Any]] = {}
    main_src = ""
    upload_hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name in FORBIDDEN_HUB_UPLOAD_CALLS:
                upload_hits.append(f"{path.name}:{node.lineno}:{name}")

    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name == "main":
            main_src = ast.unparse(node)
        for dec in node.decorator_list:
            if (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and dec.func.attr == "function"
            ):
                kws = {k.arg: _eval(k.value) for k in dec.keywords if k.arg}
                funcs[node.name] = kws

    problems: list[str] = []
    if not funcs:
        problems.append("No @app.function definitions found.")
    for name, kw in sorted(funcs.items()):
        if name == "run_diagnose_sft_bank_remote":
            if kw.get("gpu", "missing") is not None or kw.get("secrets") != []:
                problems.append(f"{name}: require CPU only and no secrets")
            mount = "{'/vol': run_volume.read_only()}"
            if kw.get("volumes") not in (
                mount, f"{mount} if run_volume is not None else {{}}"
            ):
                problems.append(f"{name}: /vol must be read-only")
        if kw.get("retries") != 0:
            problems.append(f"{name}: retries must be 0")
        for res in ("cpu", "memory"):
            val = kw.get(res)
            if not (isinstance(val, tuple) and len(val) == 2 and val[0] == val[1]):
                problems.append(f"{name}: {res} must be a hard (x, x) tuple")
        if not isinstance(kw.get("timeout"), int):
            problems.append(f"{name}: integer timeout required")
    if "approve_7b" not in main_src:
        problems.append("main must gate 7B GPU runs on approve_7b")
    if upload_hits:
        problems.append(f"forbidden Hub uploads: {upload_hits}")
    if problems:
        raise RuntimeError("Runner AST check failed: " + "; ".join(problems))
    return {
        "functions": sorted(funcs),
        "retries_all_zero": True,
        "hub_upload_calls": 0,
        "timeouts": {k: int(v["timeout"]) for k, v in sorted(funcs.items())},
    }


def verify_runner_hygiene() -> dict[str, Any]:
    """Check the shared resource budget and the hash seed in both images."""
    info = verify_runner_ast()
    timeouts = info["timeouts"]
    if timeouts["run_train_sft_remote"] != timeouts["run_train_recon_remote"]:
        raise ValueError("Training workers require equal reservations.")
    images = Path(__file__).with_name("runner_images.py")
    tree = ast.parse(images.read_text())
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name.startswith("build_"):
            configs = [
                ast.literal_eval(call.args[0])
                for call in ast.walk(fn)
                if isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "env"
            ]
            if not configs or configs[-1].get("PYTHONHASHSEED") != "0":
                raise ValueError(f"Missing deterministic hash seed in {fn.name}.")
    return info
