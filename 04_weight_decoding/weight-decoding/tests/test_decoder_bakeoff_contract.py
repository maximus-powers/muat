from __future__ import annotations

import itertools
from dataclasses import replace
from random import Random

import pytest
import torch
from weight_decoding.decoder_bakeoff_contract import (
    BakeoffSplitManifest,
    CompilationSchedule,
    DecodingParadigm,
    SplitRecord,
    TargetMode,
    TreeSearch,
    complete_probe_basis,
    exact_integer_paired_family_lower_bound,
    unique_integer_hungarian_gap,
    verify_subspace_rank_floor,
    verify_vram_budget,
    verify_zero_edit_identity,
)


def test_frozen_controls() -> None:
    assert (len(DecodingParadigm), len(CompilationSchedule), len(TargetMode)) == (
        5,
        3,
        2,
    )
    search = TreeSearch()
    assert (search.beam_width, search.candidates_per_layer) == (4, 8)
    search.verify_inputs("P_fit", ("G_cal", "P_select"), 1.007)
    with pytest.raises(ValueError):
        search.verify_inputs("P_fit", ("G_heldout", "P_select"), 1.0)
    with pytest.raises(ValueError):
        search.verify_inputs("P_select", ("G_cal", "P_select"), 1.0)
    with pytest.raises(ValueError):
        search.verify_inputs("P_fit", ("G_cal", "P_select"), 1.008)
    assert search.synthesis_split == "P_fit"
    assert search.scoring_splits == ("P_select", "G_cal")
    assert search.controls == {
        "matched_flop_multi_sweep_s1": 4,
        "matched_flop_best_of_b_s1": 4,
    }
    assert set(TreeSearch(8).controls.values()) == {8}
    with pytest.raises(ValueError):
        TreeSearch(5)
    controls = {name: (1.0, 120) for name in search.controls}
    assert search.wins(2, 120, controls)
    assert not search.wins(1, 120, controls)
    with pytest.raises(ValueError):
        search.wins(2, 121, controls)
    with pytest.raises(ValueError):
        search.wins(2, 120, {})


def _manifest() -> BakeoffSplitManifest:
    return BakeoffSplitManifest(
        *((SplitRecord.from_text(s, s * 12),) for s in "abcdefg")
    )


def test_disjoint_partition() -> None:
    splits = _manifest()
    for left, right in itertools.combinations(
        ("P_core", "P_fit", "P_select", "G_cov", "G_cal", "G_heldout", "X_heldout"), 2
    ):
        with pytest.raises(ValueError, match="overlap"):
            replace(splits, **{right: getattr(splits, left)})
    for record in (
        SplitRecord.from_text("b", "distinct"),
        SplitRecord.from_text("other", " " + "B" * 12 + "  "),
        replace(splits.G_cal[0], sha256=splits.P_fit[0].sha256),
    ):
        with pytest.raises(ValueError, match="overlap"):
            replace(splits, G_cal=(record,))
    with pytest.raises(ValueError):
        replace(splits, X_heldout=())


def test_limits() -> None:
    splits = _manifest()
    splits.verify_search(1.007)
    splits.verify_retention(1.010)
    with pytest.raises(ValueError):
        splits.verify_search(1.007001)
    with pytest.raises(ValueError):
        splits.verify_retention(1.010001)
    verify_vram_budget(1_999_999_999)
    for invalid in (-1, 2_000_000_000):
        with pytest.raises(ValueError):
            verify_vram_budget(invalid)


def test_sample_floor_and_completion() -> None:
    assert verify_subspace_rank_floor(["a", "b"], 2, 4) == 4
    with pytest.raises(ValueError):
        verify_subspace_rank_floor(["a"], 2, 4)
    for x in (
        torch.tensor([[1.0, 2.0, 3.0, 4.0], [4.0, 2.0, 3.0, 1.0]]),
        torch.ones(6, 4),
    ):
        q = complete_probe_basis(x)
        assert torch.equal(q, complete_probe_basis(x))
        torch.testing.assert_close(q.T @ q, torch.eye(4))
        rank = int(torch.linalg.matrix_rank(x))
        torch.testing.assert_close(x @ q[:, rank:], torch.zeros(len(x), 4 - rank))


@pytest.mark.parametrize(
    ("dtype", "limit"), [(torch.float32, 1e-6), (torch.float64, 1e-12)]
)
def test_zero_edit(dtype: torch.dtype, limit: float) -> None:
    base = torch.zeros(2, dtype=dtype)
    verify_zero_edit_identity(base, base + limit / 2)
    for bad in (base + limit, base + float("nan"), base[:1]):
        with pytest.raises(ValueError):
            verify_zero_edit_identity(base, bad)


def test_integer_ties_never_pass() -> None:
    # With two families the median bootstrap sum is exactly zero.
    assert exact_integer_paired_family_lower_bound([1, -1], draws=1001, rank=500) == 0
    assert exact_integer_paired_family_lower_bound([0] * 48) == 0
    assert exact_integer_paired_family_lower_bound([2**60] * 3) == 3 * 2**60
    with pytest.raises(ValueError):
        exact_integer_paired_family_lower_bound([True])
    with pytest.raises(ValueError):
        exact_integer_paired_family_lower_bound([1], draws=1, rank=1)


def test_domain_only_tie() -> None:
    cost = [[float(i % 8 != j % 8) for j in range(64)] for i in range(64)]
    report = unique_integer_hungarian_gap(cost)
    assert not report.unique_global and report.min_global_gap == 0
    assert report.strict_row_preferences == 0
    assert report.block_gaps == (0,) * 8
    assert not report.unique_within_domain and report.min_block_gap == 0


def test_rounding_and_exact_costs() -> None:
    assert not unique_integer_hungarian_gap([[0, 1e-12], [1e-12, 0]]).unique_global
    n = 10**18
    result = unique_integer_hungarian_gap(
        [[n, n + 1], [n + 1, n]], scale=1, domain_ids=[0, 0]
    )
    assert result.unique_global and result.cost == 2 * n and result.min_global_gap == 2
    assert result.strict_row_preferences == 2 and result.block_gaps == (2,)
    with pytest.raises(ValueError):
        unique_integer_hungarian_gap([[0, float("nan")], [0, 1]])


def test_assignment_matches_exhaustive_permutations() -> None:
    rng = Random(174)
    for n in range(2, 7):
        for _ in range(8):
            costs = [[rng.randrange(-10, 10) for _ in range(n)] for _ in range(n)]
            totals = sorted(
                sum(costs[i][j] for i, j in enumerate(order))
                for order in itertools.permutations(range(n))
            )
            report = unique_integer_hungarian_gap(costs, 1)
            assert (
                report.cost
                == sum(costs[i][j] for i, j in enumerate(report.assignment))
                == totals[0]
            )
            assert report.min_global_gap == totals[1] - totals[0]


def test_global_and_domain_identification_are_separate() -> None:
    # A unique cycle between domains leaves the two diagonal blocks tied.
    costs = [[0 if (i + 2) % 4 == j else 1 for j in range(4)] for i in range(4)]
    report = unique_integer_hungarian_gap(costs, domain_ids=(0, 0, 1, 1))
    assert report.unique_global and not report.unique_within_domain
    assert report.assignment == (2, 3, 0, 1)


@pytest.mark.parametrize("fragment", [" of the ", " answer:", " a)cedar"])
def test_common_text_is_not_a_word_shingle(fragment: str) -> None:
    a = SplitRecord.from_text("a", "north" + fragment + "pine")
    b = SplitRecord.from_text("b", "south" + fragment + "oak")
    assert not (a.ngram8_hashes or b.ngram13_hashes or a.verbatim50_hashes)
    replace(_manifest(), P_core=(a,), P_fit=(b,))


@pytest.mark.parametrize("width", [8, 13, 50])
def test_split_fingerprints(width: int) -> None:
    shared = "x" * width if width == 50 else " ".join(map(str, range(width)))
    record = SplitRecord.from_text("left", shared)
    assert len(record.ngram8_hashes) == (0 if width == 50 else width - 7)
    assert len(record.ngram13_hashes) == int(width == 13)
    assert len(record.verbatim50_hashes) == int(width == 50)
    other = SplitRecord.from_text(
        "right", "before " + shared.replace(" ", ", ") + " after"
    )
    with pytest.raises(ValueError, match="overlap"):
        replace(_manifest(), P_core=(record,), P_select=(other,))


@pytest.mark.parametrize(
    "left,right",
    [
        (
            "def square(x):\n    return x * x",
            "Answer:\n```python\ndef product(value):\n    return value*value\n```",
        ),
        ("Solve $x^{2} + y^2 = z^2$", "a**2 + b**2 == c**2"),
        (r"Find $\frac{x}{y} + x$", "u / v + u"),
    ],
)
def test_structural_leak(left: str, right: str) -> None:
    a = SplitRecord.from_text("source", left)
    b = SplitRecord.from_text("target", right)
    assert a.normalized_sha256 != b.normalized_sha256
    assert not (
        a.ngram8_hashes & b.ngram8_hashes
        or a.ngram13_hashes & b.ngram13_hashes
        or a.verbatim50_hashes & b.verbatim50_hashes
    )
    assert a.structural_hashes & b.structural_hashes
    with pytest.raises(ValueError, match="overlap"):
        replace(_manifest(), P_fit=(a,), X_heldout=(b,))
    with pytest.raises(ValueError, match="SHA-256"):
        replace(
            _manifest(), G_cal=(replace(a, structural_hashes=frozenset({"invalid"})),)
        )


def test_distinct_variable_reuse_is_preserved() -> None:
    a = SplitRecord.from_text("source", "x*x + 1")
    b = SplitRecord.from_text("target", "a*b + 1")
    replace(_manifest(), P_fit=(a,), G_heldout=(b,))


def test_keyword_parameter_renaming() -> None:
    a = SplitRecord.from_text("source", "def f(x): return x\nf(x=1)")
    b = SplitRecord.from_text("target", "def g(y): return y\ng(y=1)")
    assert a.structural_hashes and a.structural_hashes == b.structural_hashes
    with pytest.raises(ValueError, match="overlap"):
        replace(_manifest(), P_fit=(a,), X_heldout=(b,))

    a = SplitRecord.from_text("source", "def f(x): return x + 1\nf(x=1)")
    b = SplitRecord.from_text("target", "def g(y): return y * 2\ng(y=1)")
    assert a.structural_hashes.isdisjoint(b.structural_hashes)
    replace(_manifest(), P_fit=(a,), X_heldout=(b,))


def test_external_keywords_preserve_meaning() -> None:
    a = SplitRecord.from_text("source", "def f(end): print(1, end=end)")
    b = SplitRecord.from_text("target", "def g(sep): print(1, sep=sep)")
    assert a.structural_hashes.isdisjoint(b.structural_hashes)


@pytest.mark.parametrize(
    "left,right",
    [
        (
            "def f(x):\n    def f(z): return z\n    return f(z=x)\nf(x=1)",
            "def g(y):\n    def g(w): return w\n    return g(w=y)\ng(y=1)",
        ),
        (
            "def f(x):\n    def f(z):\n        def f(v): return v\n        return f(v=z)\n    return f(z=x)\nf(x=1)",
            "def g(y):\n    def g(w):\n        def g(u): return u\n        return g(u=w)\n    return g(w=y)\ng(y=1)",
        ),
        (
            "async def f(x):\n    async def f(z): return z\n    return await f(z=x)\nf(x=1)",
            "async def g(y):\n    async def g(w): return w\n    return await g(w=y)\ng(y=1)",
        ),
        (
            "def f(x): return x\ndef make(t):\n    @f(x=t)\n    def f(z=f(x=t), *, k=f(x=t)): return z\n    return lambda: f(z=t)",
            "def g(y): return y\ndef make(t):\n    @g(y=t)\n    def g(w=g(y=t), *, k=g(y=t)): return w\n    return lambda: g(w=t)",
        ),
        (
            "def f(x): return x\nclass C:\n    def f(self,z): return f(x=z)\n    a=f(z=1)\nf(x=2)",
            "def g(y): return y\nclass C:\n    def g(self,w): return g(y=w)\n    a=g(w=1)\ng(y=2)",
        ),
        (
            "def f(x): return x\n(lambda f=f(x=1): f(x=2))(f)",
            "def g(y): return y\n(lambda g=g(y=1): g(x=2))(g)",
        ),
        (
            "def f(x): return x\n[f(x=1) for f in f(x=2)]\nf(x=3)",
            "def g(y): return y\n[g(x=1) for g in g(y=2)]\ng(y=3)",
        ),
        (
            "def make():\n    def call(): return f(x=1)\n    def f(x): return x\n    return call",
            "def make():\n    def call(): return g(y=1)\n    def g(y): return y\n    return call",
        ),
        (
            "def f(x): return x\ndef make():\n    f = lambda z: z\n    return f(z=1)\nf(x=2)",
            "def g(y): return y\ndef make():\n    g = lambda w: w\n    return g(w=1)\ng(y=2)",
        ),
    ],
)
def test_scoped_keyword_renaming(left: str, right: str) -> None:
    a = SplitRecord.from_text("source", left)
    b = SplitRecord.from_text("target", right)
    assert a.structural_hashes and a.structural_hashes == b.structural_hashes
    with pytest.raises(ValueError, match="overlap"):
        replace(_manifest(), P_fit=(a,), X_heldout=(b,))


def test_distinct_nested_body() -> None:
    a = SplitRecord.from_text(
        "source", "def f(x):\n    def f(z): return z\n    return f(z=x)\nf(x=1)"
    )
    b = SplitRecord.from_text(
        "target", "def f(x):\n    def h(z): return z + 1\n    return h(z=x)\nf(x=1)"
    )
    assert a.structural_hashes.isdisjoint(b.structural_hashes)


def test_attribute_keywords_ignore_local_signatures() -> None:
    a = SplitRecord.from_text("source", "def f(x): return x\nobj.f(x=1)")
    b = SplitRecord.from_text("target", "def f(y): return y\nobj.f(y=1)")
    assert a.structural_hashes.isdisjoint(b.structural_hashes)
