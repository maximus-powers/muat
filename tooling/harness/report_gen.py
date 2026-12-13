"""Programmatic JSON-to-Markdown Report Generator & Cell-Parity Verifier.

Eliminates manual Markdown table transcription drift (like the W1/W2 errata) by
binding every displayed table cell directly to a dotted path inside an immutable
JSON receipt and verifying round-trip numeric parity + repo Markdown hygiene.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class JsonBoundColumn:
    """Specification binding a Markdown table column to a JSON field path."""

    header: str
    dotted_path: str
    fmt: str = "{}"
    scale: float = 1.0
    none_str: str = "null"


def resolve_dotted_path(record: dict[str, Any], dotted_path: str) -> Any:
    """Resolve a dotted dictionary/list path inside a parsed JSON structure."""
    cur: Any = record
    for part in dotted_path.split("."):
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif isinstance(cur, dict):
            if part not in cur:
                raise KeyError(f"Missing JSON key '{part}' in path '{dotted_path}'")
            cur = cur[part]
        else:
            raise TypeError(f"Cannot traverse '{part}' on {type(cur).__name__}")
    return cur


def format_bound_cell(record: dict[str, Any], col: JsonBoundColumn) -> str:
    """Format one JSON-bound value deterministically."""
    raw = resolve_dotted_path(record, col.dotted_path)
    if raw is None:
        return col.none_str
    if isinstance(raw, bool):
        return "PASS" if raw else "FAIL"
    if isinstance(raw, (int, float)) and col.scale != 1.0:
        raw = float(raw) * col.scale
    return col.fmt.format(raw)


def render_json_bound_markdown_table(
    records: Sequence[dict[str, Any]],
    columns: Sequence[JsonBoundColumn],
) -> str:
    """Render a deterministic GitHub-Flavored Markdown table from JSON records."""
    if not columns:
        raise ValueError("At least one JsonBoundColumn is required.")
    for col in columns:
        if "|" in col.header:
            raise ValueError(f"Unescaped pipe '|' forbidden in table header: {col.header}")
    header_line = "| " + " | ".join(c.header for c in columns) + " |"
    sep_line = "|" + "|".join("---" for _ in columns) + "|"
    body_lines = [
        "| " + " | ".join(format_bound_cell(rec, c) for c in columns) + " |"
        for rec in records
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def verify_markdown_table_against_json(
    markdown_table: str,
    records: Sequence[dict[str, Any]],
    columns: Sequence[JsonBoundColumn],
    display_unit_tol: float = 1.0001,
) -> dict[str, int]:
    """Verify every row and numeric/string cell of a Markdown table against JSON."""
    lines = [
        ln.strip()
        for ln in markdown_table.strip().splitlines()
        if ln.strip().startswith("|")
    ]
    if len(lines) != len(records) + 2:
        raise ValueError(
            f"Row count mismatch: table has {len(lines) - 2} data rows vs "
            f"{len(records)} JSON records"
        )
    checked = 0
    for row_idx, (line, rec) in enumerate(zip(lines[2:], records)):
        cells = [c.strip().strip("`") for c in line.strip("|").split("|")]
        if len(cells) != len(columns):
            raise ValueError(f"Row {row_idx} has {len(cells)} cols vs {len(columns)}")
        for col_idx, (cell_txt, col) in enumerate(zip(cells, columns)):
            expected_txt = format_bound_cell(rec, col).strip("`")
            checked += 1
            if cell_txt == expected_txt:
                continue
            raw_val = resolve_dotted_path(rec, col.dotted_path)
            if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                scaled = float(raw_val) * col.scale
                clean_num = cell_txt.rstrip("%x")
                parsed = float(clean_num)
                decimals = (
                    len(clean_num.split(".")[1]) if "." in clean_num else 0
                )
                tol = (10.0 ** (-decimals)) * display_unit_tol
                if abs(parsed - scaled) <= tol:
                    continue
            raise ValueError(
                f"Table mismatch at row {row_idx}, col {col_idx} ({col.header}): "
                f"displayed '{cell_txt}' vs JSON '{expected_txt}'"
            )
    return {"rows_verified": len(records), "cells_verified": checked}


def verify_markdown_repo_hygiene(
    markdown_paths: Sequence[Path],
    handoff_path: Path | None = None,
    handoff_max_lines: int = 100,
) -> dict[str, int]:
    """Enforce zero file:/// links across repo Markdown and <100-line HANDOFF.md."""
    for mp in markdown_paths:
        txt = mp.read_text(encoding="utf-8")
        if "file:///" in txt:
            raise ValueError(f"Forbidden file:/// URI found in {mp}")
    handoff_lines = 0
    if handoff_path is not None and handoff_path.exists():
        handoff_lines = len(handoff_path.read_text(encoding="utf-8").splitlines())
        if handoff_lines >= handoff_max_lines:
            raise ValueError(
                f"{handoff_path} has {handoff_lines} lines (must be < {handoff_max_lines})"
            )
    return {
        "markdown_files_checked": len(markdown_paths),
        "handoff_lines": handoff_lines,
    }
