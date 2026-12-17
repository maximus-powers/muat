"""Cross-version checks on blinded prompts, without benchmarking either model."""

from __future__ import annotations

import itertools
import os
import subprocess
import sys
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
    assert ("arc_easy", 317) in panels[0]
    assert ("arc_easy", 1201) not in panels[2] | panels[3]


def test_all_exposures_excluded() -> None:
    spec = frozen.read(frozen.ROOT / "splits.json")
    frozen.check_panels(spec)
    earlier = frozen.read(frozen.ROOT / "earlier_open.json")
    other = frozen.read(frozen.ROOT / "other_panel_ids.json")["all"]
    old = frozen.read(frozen.PRIOR)["splits"]
    prior = [*old.values(), earlier, spec["splits"]["open"]]
    reserved = spec["splits"]["reserved"]["ids"]
    assert len(prior) == 6
    for task, ids in reserved.items():
        assert set(ids).isdisjoint(other[task])
        for panel in prior:
            assert set(ids).isdisjoint(panel["ids"].get(task, []))
    assert set(reserved["arc_challenge"]).isdisjoint(
        {147, 344, 352, 391, 776, 806, 821, 837, 903, 1025}
    )
    assert 5965 not in reserved["dialogue"]
    assert spec["lexical_survivors"] == {"arc_challenge": 38, "arc_easy": 162}
    assert spec["screen"]["max_sim"] < 0.50
    assert max(spec["minilm"].values()) < 0.85
    assert max(spec["minilm"][k] for k in ("v1_fit", "v1_cal")) < 0.50
    assert round(max(spec["open_minilm"].values()), 6) == 0.855173
    reserved["dialogue"][0] = 5965
    reserved["dialogue"].sort()
    with pytest.raises(ValueError, match="overlap"):
        frozen.check_panels(spec)


@pytest.mark.parametrize(
    "bank,limit",
    [
        ("v1_fit", 0.50),
        ("v1_cal", 0.50),
        ("earlier_open", 0.85),
        ("measured_open", 0.85),
    ],
)
def test_strict_dense_limit(bank: str, limit: float) -> None:
    spec = frozen.read(frozen.ROOT / "splits.json")
    spec["minilm"][bank] = limit
    with pytest.raises(ValueError, match="MiniLM"):
        frozen.check_panels(spec)


def test_blinded_cross_version_screen() -> None:
    """Independently reconstruct all six banks from the pinned question cache."""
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
    tk = screen.AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])

    def texts(panel: frozen.Row, order: tuple[str, ...]) -> list[str]:
        docs = [source[task][i] for task in order for i in panel["ids"].get(task, [])]
        assert screen.digest(docs) == panel["text_sha256"]
        return docs

    prior_order = ("arc_easy", "arc_challenge", "dialogue")
    order = ("arc_challenge", "arc_easy", "dialogue")
    banks = {name: texts(panel, prior_order) for name, panel in old.items()}
    for phase, key in (("open", "open_screen"), ("reserved", "screen")):
        if phase == "reserved":
            earlier = frozen.read(frozen.ROOT / "earlier_open.json")
            banks["earlier_open"] = texts(earlier, order)
            assert [dc._normalize(s) for s in banks["earlier_open"]] == [
                s for task in order for s in earlier["normalized_texts"][task]
            ]
            assert len(banks) == 6
        docs = texts(new[phase], order)
        report = dc.blinded_preclaim_cpu_decontamination_check(
            banks, {phase: docs}, claims=spec["claims"]
        )
        assert report.passed
        assert report.max_sim < 0.50
        assert round(report.max_sim, 9) == spec[key]["max_sim"]
        tokens = set().union(
            *(screen.grams(tk, s) for bank in banks.values() for s in bank)
        )
        assert all(tokens.isdisjoint(screen.grams(tk, s)) for s in docs)
        banks["measured_open"] = docs


@pytest.mark.parametrize("core", ["Haswell", "SkylakeX"])
def test_blinded_regeneration(core: str, sealed_study: Path) -> None:
    """Exercise both BLAS kernels in fresh interpreters without Git or Modal."""
    if not os.environ.get("MUAT_QUESTION_CACHE"):
        pytest.skip("Set MUAT_QUESTION_CACHE to the prompt-only panel cache")
    target = sealed_study / "splits.json"
    expected = target.read_bytes()
    target.unlink()
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
from pathlib import Path
from panels import check_panels, regenerate, serialize
spec = regenerate(Path(os.environ['MUAT_QUESTION_CACHE']), claims=0)
check_panels(spec)
Path('splits.json').write_text(serialize(spec))
""",
        ],
        cwd=sealed_study,
        check=True,
        env={**os.environ, "OPENBLAS_CORETYPE": core, "HF_HUB_OFFLINE": "1"},
    )
    assert target.read_bytes() == expected
