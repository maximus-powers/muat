"""Check the counting argument independently of the experiment summaries."""

import subprocess
import sys
from hashlib import sha256
from itertools import product
from pathlib import Path
from unittest import TestCase

from evidence import HERE, agreement_bounds, correct, read_summary, render


def test_agreement_extremes_with_three_labels() -> None:
    # Rename the correct class to 0 separately on every example.
    for n in range(1, 5):
        possible: dict[tuple[int, int], set[int]] = {}
        predictions = list(product(range(3), repeat=n))
        for a, b in product(predictions, repeat=2):
            key = a.count(0), b.count(0)
            possible.setdefault(key, set()).add(
                sum(x == y for x, y in zip(a, b, strict=True))
            )
        for (t, s), counts in possible.items():
            assert agreement_bounds(t, s, n) == (min(counts), max(counts))


def test_summary_integrity() -> None:
    with TestCase().assertRaisesRegex(ValueError, "summary changed"):
        read_summary(HERE / "evidence.tex", "changed")
    with TestCase().assertRaisesRegex(ValueError, "inconsistent"):
        correct(0.5637, 1000)
    with TestCase().assertRaisesRegex(ValueError, "Impossible"):
        agreement_bounds(0, 11, 10)


def test_replay() -> None:
    replay = render()
    assert replay == (HERE / "evidence.tex").read_text()
    assert r"\newcommand{\Disagreements}{2,297}" in replay
    assert r"\newcommand{\AgreeLow}{3,391}" in replay
    assert r"\newcommand{\AgreeHigh}{5,703}" in replay
    assert r"2 & 2 & 23.35" in replay


def test_verify_before_parsing(tmp_path: Path) -> None:
    file = tmp_path / "summary.json"
    file.write_bytes(b"{}")
    digest = sha256(file.read_bytes()).hexdigest()
    for tampered in (b"{}\n", b"invalid"):
        file.write_bytes(tampered)
        with TestCase().assertRaisesRegex(ValueError, "summary changed"):
            read_summary(file, digest)


def test_diagnostics() -> None:
    data = render()
    for fragment in (
        r"\PrefixTables}{128}",
        r"\PrefixPanels}{35}",
        r"\WorstWords}{2}",
        r"\TensorParity}{106/106}",
        r"\WideParams}{256,000,001}",
        r"\RuleTeacher}{25.13}",
        r"\RuleBase}{26.43}",
        "0.927 & 0.860 & 0.613 & 0.584 & 0.806 & 0.792",
        "0.918 & 0.887 & 0.610 & 0.663 & 0.805 & 0.831",
        "0.857 & 0.734 & 0.054 & 0.067 & 0.527 & 0.534",
        "0.919 & 0.813 & 0.613 & 0.584 & 0.806 & 0.792",
        "0.0424 & 93.13 & 0.9539 & 0.1651 & 0.9692",
        "4.6229 & 33.63",
        "3.4770 & 36.80",
        "1.0645 & 67.83",
        "0.0314 & 0.9973 & 0.9917",
        "0.0022 & 0.9997 & 0.9999",
        "0.835 & 36.54",
        "1.249 & 29.69",
        "1.389 & 50.37",
        "2.501",
        "0.874",
        "0.0078125",
        "1,906.89",
        "510.66",
        "142.36",
        "54.98",
        "99.85",
    ):
        assert fragment in data, fragment


def test_idempotent_check() -> None:
    path = HERE / "evidence.tex"
    before = path.stat()
    cmd = [sys.executable, str(HERE / "evidence.py"), "--check"]
    outputs = [subprocess.check_output(cmd, cwd=HERE) for _ in range(2)]
    assert outputs[0] == outputs[1]
    assert before.st_mtime_ns == path.stat().st_mtime_ns


def test_score_decomposition() -> None:
    from math import isclose

    from evidence import EXTRA, ROOT

    path, digest = EXTRA["replay"]
    replay = read_summary(ROOT / path, digest)
    profiles = replay["02_behavioral_fingerprinting"]["probe_relative_normalization_v3"]
    for name, n in (("full", 35), ("parent_deduplicated", 19)):
        cohort = profiles[name]
        assert cohort["reserved"] == n
        arms = cohort["arms"]
        baseline = arms["DirectDomainContrast"]
        assert baseline["pooled_r2"] > 0.7
        assert baseline["standardized_zscore_r2"] < 0.07
        for r in arms.values():
            assert isclose(
                r["standardized_zscore_r2"], 2 * r["row_cosine"] - 1, abs_tol=1e-12
            )
        for arm in ("ScaleNormalizedNLLOnly-OpenRidge", "RawNLLOnly-OpenRidge"):
            assert arms[arm]["standardized_zscore_r2"] > 0.58


def test_reported_endpoints() -> None:
    data = render()
    expected = {
        "Assignment": "1/40,320",
        "VisionTotal": "8,000",
        "TaskSize": "1,000",
        "AtlasCount": "63",
        "SatSample": "120",
        "SatParents": "142",
        "ChoiceRows": "37/20",
        "ReservedRows": "35/19",
        "Retrospective": "28",
        "Grouped": "-0.079/-0.096",
        "EntropyRanks": "5.06/4.28",
        "SplitHalf": "0.069/0.149",
        "Contrasts": "0.866/0.863",
        "OpenDomains": "0.998/0.994",
        "OpenItems": "0.994/0.987",
        "FailedRelative": "-0.994/-3.046",
        "Spread": "59.79 and 59.40",
        "StackWeights": "[1.243, 0, 0] and [1.332, 0, 0]",
        "MathCounts": "84/28",
        "CodeCounts": "12/4",
        "NumericalRank": "197",
        "WidePeak": "1,369.52",
        "WideRss": "4,856.47",
        "WideBoundary": "142.20",
        "WideStep": "1,062.17",
        "WideRate": "0.9415",
        "PilotRate": "0.9604",
        "PilotRss": "6,256.49",
        "RidgeTime": "1.60",
        "ValTime": "0.52",
        "Teachers": "440",
        "ScratchTasks": "8",
        "ScratchLayouts": "3",
        "ResidualKL": "2.096 vs 1.682",
        "ResidualAcc": r"13.14\% vs 10.00\%",
        "SupportWidth": "32",
        "SupportTeachers": "16",
        "Horizon": "6",
        "OwnExact": "5/256",
        "MeanExact": "6/256",
        "MeanExactPct": "2.34",
        "OriginalLoss": "7.007",
        "AbstainLoss": "2.141",
        "Abstentions": "6/8",
        "ComposedLinear": "2.951",
        "ComposedRefined": "2.668",
        "ComposedBase": "2.815",
        "SmallWins": "2/4",
        "LargeWins": "4/4",
        "WeakPass": "0/4",
        "StrongPass": "24/24",
        "WeakGain": "-59.0",
        "StrongGain": "+86.1",
        "SwapTokens": "3,203",
        "SwapDisagreements": "258",
        "SwapRate": "8.05",
        "SwapTop": "+2.13",
        "SwapKL": "-0.0014",
        "SwapCI": "[-0.0046,+0.0015]",
        "SwapDKL": "-0.0331",
        "SwapDCI": "[-0.0736,+0.0029]",
        "EvalSequences": "128",
        "EvalPerDomain": "32",
        "RidgeKL": "0.0430",
        "CrossKL": "4.623",
        "SiblingKL": "0.0413",
        "AnchorCount": "64",
        "SeenAudio": "157/160",
        "UnseenAudio": "0/40",
        "StrictHits": "29/32",
        "RouteStrict": r"21/32\to 29/32",
        "RouteFlips": r"11/64\to 15/64",
        "RouteAnyP": "0.289",
        "KeptCount": "32/32",
        "BleedCount": "0/896",
        "VerbP": "-4.69",
        "VerbS": "-6.25",
        "ScaleArms": "10",
        "NoHits": "0",
        "ExactStatus": "HOLD",
        "EditStatus": "HOLD",
    }
    for key, value in expected.items():
        assert rf"\newcommand{{\{key}}}{{{value}}}" in data
    for line in (
        "DirectEmulator (shared reference) & 0.666 & 43.65 & 0.904 & 42.55",
        "Pythia-410M (4 writes) & 30/19 & 27/24 & 28/30 & 0/0 & 0/0",
        "Pythia-410M (2 writes) & 24/24 & 27/27 & 29/29 & 0/0 & 0/0",
        "SmolLM2-360M (8 writes) & 26/25 & 26/26 & 29/30 & 0/0 & 2/0",
        "OwnProbe locked Top4Refined & 10 & 1.607 & 45.60 & 5/256",
        "Direct pair teacher & n/a & 1.566 & 51.00 & 2/256",
        "Pythia-70M & Hard & 1,906.94 & 27 & 2.3979",
        "SmolLM2-135M & Hard & 501.90 & 21 & 2.4824",
    ):
        assert line in data


def test_stale_output_is_rejected(tmp_path: Path) -> None:
    from evidence import check_output

    path = tmp_path / "evidence.tex"
    path.write_text("stale")
    with TestCase().assertRaisesRegex(SystemExit, "Stale evidence.tex"):
        check_output(path, render())
    assert path.read_text() == "stale"
