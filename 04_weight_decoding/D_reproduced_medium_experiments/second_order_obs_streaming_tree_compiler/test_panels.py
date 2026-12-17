"""Cross-version checks on the selected prompts, without benchmarking either model."""

from __future__ import annotations

import itertools
import os
from importlib import import_module
from pathlib import Path

import pytest
import score_frozen as frozen
from stage2_cli import configure


def test_cross_version_indices() -> None:
    old = frozen.read(frozen.PRIOR)["splits"]
    new = frozen.read(frozen.ROOT / "splits.json")["splits"]
    panels = [
        {(task, i) for task, ids in splits[phase]["ids"].items() for i in ids}
        for splits in (old, new)
        for phase in ("open", "reserved")
    ]
    for left, right in itertools.combinations(panels, 2):
        assert left.isdisjoint(right)
    # ARC-Easy also contains the prior open question under a different ID.
    assert ("arc_easy", 317) in panels[0]
    assert ("arc_easy", 1201) not in panels[2] | panels[3]


def test_blinded_cross_version_screen() -> None:
    """Rebuild both reference banks independently from the pinned question cache."""
    cache = os.environ.get("MUAT_QUESTION_CACHE")
    if not cache:
        pytest.skip("Set MUAT_QUESTION_CACHE to the prompt-only panel cache")
    configure()
    from behavioral_fingerprinting import decontamination as dc

    screen = import_module("screen")
    source = screen.texts(Path(cache))
    assert source["arc_easy"][317] == source["arc_easy"][1201]
    old = frozen.read(frozen.PRIOR)["splits"]
    spec = frozen.read(frozen.ROOT / "splits.json")
    new = spec["splits"]

    def texts(panel: frozen.Row, order: tuple[str, ...]) -> list[str]:
        docs = [source[task][i] for task in order for i in panel["ids"].get(task, [])]
        assert screen.digest(docs) == panel["text_sha256"]
        return docs

    prior_order = ("arc_easy", "arc_challenge", "dialogue")
    order = ("arc_challenge", "arc_easy", "dialogue")
    banks = {
        "fit": texts(old["fit"], prior_order),
        "cal": texts(old["cal"], prior_order),
        "v1_open": texts(old["open"], prior_order),
        "v1_reserved": texts(old["reserved"], prior_order),
    }
    for phase, key in (("open", "open_screen"), ("reserved", "screen")):
        docs = texts(new[phase], order)
        report = dc.blinded_preclaim_cpu_decontamination_check(
            banks, {phase: docs}, claims=spec["claims"]
        )
        assert report.exact_overlap_count == 0
        assert report.ngram_overlap_count == 0
        assert report.verbatim50_overlap_count == 0
        assert report.ast_overlap_count == 0
        assert report.max_sim < 0.50
        assert report.max_sim == pytest.approx(spec[key]["max_sim"], abs=1e-12)
        banks["v2_" + phase] = docs
