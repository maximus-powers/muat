"""Bounded, text-only matrix interchange for the local inspector."""

import csv
import io
import json
import math
import re
from typing import Any

LIMIT = 256 * 1024
MAX_ROWS = 256
MAX_WIDTH = 128
BOUND = 1_000_000
Matrix = list[list[float]]
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len(pairs) != 2 or {k for k, _ in pairs} != {"A", "B"}:
        raise ValueError("Expected exactly A and B")
    return dict(pairs)


def _matrix(rows: Any) -> Matrix:
    if not isinstance(rows, list) or not 2 <= len(rows) <= MAX_ROWS:
        raise ValueError("Expected 2 to 256 rows")
    clean = []
    for row in rows:
        if not isinstance(row, list) or not 1 <= len(row) <= MAX_WIDTH:
            raise ValueError("Expected 1 to 128 features")
        if len(row) != len(rows[0]):
            raise ValueError("Ragged matrix")
        if any(
            type(x) not in (int, float) or abs(x) > BOUND or not math.isfinite(x)
            for x in row
        ):
            raise ValueError("Expected finite numbers with magnitude at most 1e6")
        clean.append([float(x) for x in row])
    return clean


def _csv(text: str) -> dict[str, Matrix]:
    rows = csv.reader(io.StringIO(text), strict=True)
    header = next(rows, [])
    n = header.count("B0")
    if n != 1 or len(header) > 2 * MAX_WIDTH:
        raise ValueError("Expected A0,...,B0,... header")
    split = header.index("B0")
    expected = [f"A{i}" for i in range(split)]
    expected += [f"B{i}" for i in range(len(header) - split)]
    if header != expected or not 1 <= split <= MAX_WIDTH:
        raise ValueError("Expected consecutive A and B columns")
    a, b = [], []
    for row in rows:
        if len(a) >= MAX_ROWS or len(row) != len(header):
            raise ValueError("Invalid CSV dimensions")
        if not all(len(s) <= 64 and NUMBER.fullmatch(s) for s in row):
            raise ValueError("Only numeric CSV cells are allowed")
        a.append([float(s) for s in row[:split]])
        b.append([float(s) for s in row[split:]])
    return {"A": a, "B": b}


def parse(text: str, kind: str) -> tuple[Matrix, Matrix]:
    if not isinstance(text, str) or len(text) > LIMIT or len(text.encode()) > LIMIT:
        raise ValueError("Limit is 256 KiB")
    try:
        if kind == "JSON":
            data = json.loads(text, object_pairs_hook=_object)
        elif kind == "CSV":
            data = _csv(text)
        else:
            raise ValueError("Choose CSV or JSON")
    except (csv.Error, RecursionError, OverflowError, ValueError) as exc:
        raise ValueError("Invalid matrix input") from exc
    if not isinstance(data, dict):
        raise ValueError("Expected a paired matrix object")
    a, b = _matrix(data["A"]), _matrix(data["B"])
    if len(a) != len(b):
        raise ValueError("Unequal anchor counts")
    return a, b


def inspect_pair(text: str, kind: str) -> dict[str, Any]:
    import numpy as np

    left, right = parse(text, kind)
    x, y = np.asarray(left), np.asarray(right)
    a, b = x - x.mean(0), y - y.mean(0)
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    ridge = max(float(s @ s) * 0.0025, 1e-12)
    w = ((b.T @ u) * (s / (s**2 + ridge))) @ vt
    sv = np.linalg.svd(w, compute_uv=False)
    norm = max(float(np.linalg.norm(b)), 1e-12)
    return {
        "anchors": len(a), "operator_shape": list(w.shape),
        "singular_values": sv[:32].tolist(),
        "centered_support_residual": float(np.linalg.norm(a @ w.T - b)) / norm,
        "ridge": ridge,
    }
