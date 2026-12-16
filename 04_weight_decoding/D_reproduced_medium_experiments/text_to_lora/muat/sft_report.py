"""Commit the development decision before allowing benchmark access."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

from .recon_report import LABEL_EXACT_UPSTREAM, load_official_repro_receipt
from .runtime import write_json_atomic


def finish_sft(
    run_dir: Path, summary: dict, receipt: Mapping, *, stop_before_benchmarks: bool,
    official_repro_receipt: Path | None, score: Callable | None,
    on_commit: Callable | None, **score_kwargs,
) -> dict:
    path = run_dir / "sft_dev_gate_receipts.json"
    summary["receipts_sha256"] = write_json_atomic(path, receipt)
    summary["receipts_path"] = str(path)
    output = run_dir / "train_sft_summary.json"
    write_json_atomic(output, summary)
    if on_commit:
        on_commit()
    medium = summary["gate_medium"]
    if stop_before_benchmarks or score is None or not summary["gate_passed"][medium]:
        return summary
    official, label = load_official_repro_receipt(official_repro_receipt)
    if not official or label != LABEL_EXACT_UPSTREAM:
        raise ValueError("An official vLLM reproduction receipt is required.")
    summary["benchmarks_opened"] = True
    summary["official_repro_receipt"] = str(official_repro_receipt)
    write_json_atomic(output, summary)
    if on_commit:
        on_commit()
    summary["benchmark_scores"] = score(**score_kwargs)
    write_json_atomic(output, summary)
    if on_commit:
        on_commit()
    return summary
