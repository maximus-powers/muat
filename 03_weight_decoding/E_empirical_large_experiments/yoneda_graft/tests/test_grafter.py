"""Double precision symmetries, controls and training isolation."""

import math
import unittest

import torch
from torch import Tensor

from yoneda_graft.geometry_ladder import (
    AUDIO,
    DINO,
    META_SOURCES,
    folds,
    local_indices,
    measure,
    permutation_gate,
    retrieval,
    train,
)
from yoneda_graft.grafter import (
    ARMS,
    SEED,
    CoordinateAblation,
    SpectralAnchorGrafter,
    Spectrum,
    comparisons,
    procrustes,
    ridge,
    spectra,
)
from yoneda_graft.splits import assignments


def normal(n: int, d: int) -> Tensor:
    return torch.randn(n, d, dtype=torch.float64)


def orthogonal(d: int) -> Tensor:
    return torch.linalg.qr(normal(d, d)).Q


class GraftTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(SEED)
        self.model = SpectralAnchorGrafter()
        # Exercise a nonconstant multiplier as it would appear after training.
        torch.nn.init.normal_(self.model.net[-1].weight)

    def test_equivariance(self) -> None:
        for n, p, q in ((12, 5, 7), (8, 14, 11), (20, 8, 8)):
            x, y, z = normal(n, p), normal(n, q), normal(10, p)
            a, b = orthogonal(p), orthogonal(q)
            fit = self.model(x, y)
            changed = self.model(x @ a, y @ b)
            for delta in (
                changed.weight - b.T @ fit.weight @ a,
                changed.bias - fit.bias @ b, changed(z @ a) - fit(z) @ b,
            ):
                self.assertLess(float(delta.detach().abs().max()), 1e-10)

    def test_rotational_gauge(self) -> None:
        mirror = torch.diag(torch.tensor([3.0, 3.0, 1.0], dtype=torch.float64))
        x = torch.cat((mirror, -mirror))
        a, b = spectra(x, normal(6, 5))
        self.assertEqual(a.sigma[0], a.sigma[1])
        self.assertGreater(a.sigma[1], a.sigma[2])
        w = self.model.assemble(a, b).weight
        for _ in range(8):
            signs = torch.randint(0, 2, (3,)).double() * 2 - 1
            rot = torch.eye(3, dtype=torch.float64)
            rot[:2, :2] = orthogonal(2)
            rot *= signs
            changed = self.model.assemble(
                a._replace(u=a.u @ rot, v=a.v @ rot),
                b._replace(u=b.u * signs, v=b.v * signs),
            )
            self.assertLess(float((changed.weight - w).detach().abs().max()), 1e-12)

    def test_null_input(self) -> None:
        x, y = torch.ones(12, 7), normal(12, 5)
        fit = self.model(x, y)
        self.assertTrue(torch.equal(fit.weight, torch.zeros_like(fit.weight)))
        torch.testing.assert_close(fit(x), y.mean(0).expand_as(y))

    def test_arms(self) -> None:
        x, y = normal(16, 7), normal(16, 5)
        arms = comparisons(self.model, CoordinateAblation(), x, y)
        self.assertEqual(tuple(arms), ARMS)
        for arm in arms.values():
            self.assertEqual(tuple(arm.weight.shape), (5, 7))
            torch.testing.assert_close(arm(x).mean(0), y.mean(0))
        torch.testing.assert_close(arms[ARMS[-1]](x), y.mean(0).expand_as(y))
        torch.testing.assert_close(arms[ARMS[0]].weight.norm(),
                                   arms[ARMS[5]].weight.norm())

    def test_partial_polar(self) -> None:
        basis = torch.eye(6, dtype=torch.float64)
        side = torch.eye(3, dtype=torch.float64)
        s = side.new_tensor([3, 2, 1])
        a = Spectrum(s * 0, basis[:, :3], s, side, s.norm())
        b = a._replace(u=basis[:, [0, 3, 4]])
        w = procrustes(a, b).weight
        self.assertGreater(w[0, 0], 0)
        self.assertEqual(torch.count_nonzero(w[:, 1:]), 0)
        self.assertEqual(torch.count_nonzero(w[1:, :]), 0)
        rotated = torch.block_diag(side[:1, :1], orthogonal(2))
        changed = procrustes(
            a._replace(v=a.v @ rotated), b._replace(v=b.v @ rotated.T)
        )
        torch.testing.assert_close(changed.weight, w, atol=0, rtol=0)
        zero = procrustes(a, b._replace(u=basis[:, 3:]))
        self.assertEqual(torch.count_nonzero(zero.weight), 0)

    def test_assignment_reuse(self) -> None:
        perms = torch.tensor(list(assignments(999)))
        views = []
        for support, test in folds():
            targets = torch.full_like(perms, -1)
            for ids in (support, test):
                targets[:, ids] = ids[local_indices(ids, perms)]
            views.append(targets)
        self.assertTrue(all(torch.equal(view, perms) for view in views))
        x, y = normal(128, 4), normal(128, 6)
        arms = comparisons(self.model, CoordinateAblation(), x, y)
        ref = self.model(x, y[perms[1]])
        torch.testing.assert_close(arms[ARMS[4]].weight, ref.weight)

    @torch.no_grad()
    def test_draw_one_matches_direct_refits(self) -> None:
        x, y = normal(128, 7), normal(128, 9)
        result = permutation_gate(x, y, draws=1)
        model = SpectralAnchorGrafter()
        _, perm = assignments(1)
        shuffled = y[perm]
        cosines, hits = [], []
        for support, test in folds():
            mapping = model(x[support], shuffled[support])
            pred = mapping(x[test])
            truth = shuffled[test]
            cosines.append(torch.cosine_similarity(pred, truth))
            hits.append(retrieval(pred, truth))
        mean_cosine = float(torch.cat(cosines).mean())
        self.assertAlmostEqual(result["cosine_control"], mean_cosine)
        self.assertEqual(result["r1_control"], float(torch.cat(hits).mean()))

    def test_leave_one_out(self) -> None:
        x, y = normal(12, 4), normal(12, 6)
        scale = (x - x.mean(0)).square().sum() / len(x)
        grid = torch.logspace(-6, 1, 15, dtype=x.dtype) * scale

        def solve(a: Tensor, b: Tensor, penalty: Tensor) -> Tensor:
            z = a - a.mean(0)
            gram = z.T @ z + penalty * torch.eye(4, dtype=z.dtype)
            return torch.linalg.solve(gram, z.T @ (b - b.mean(0))).T

        losses = []
        for penalty in grid:
            loss = 0.0
            for i in range(len(x)):
                keep = torch.arange(len(x)) != i
                w = solve(x[keep], y[keep], penalty)
                pred = w @ (x[i] - x[keep].mean(0)) + y[keep].mean(0)
                loss += float((pred - y[i]).square().sum())
            losses.append(loss)
        best = grid[losses.index(min(losses))]
        torch.testing.assert_close(ridge(x, y).weight, solve(x, y, best))

    def test_matched_training(self) -> None:
        x = normal(32, 7)
        sources = {name: x for name in META_SOURCES}
        learned, ablation = train(sources, x, torch.arange(32), steps=3)
        changed = x.clone()
        changed[16:] += 1000
        small, _ = train(sources, x, torch.arange(16), steps=2)
        other, _ = train(sources, changed, torch.arange(16), steps=2)
        for left, right in zip(small.parameters(), other.parameters(), strict=True):
            torch.testing.assert_close(left, right)
        self.assertFalse(torch.equal(learned(x, x).weight, ablation(x, x).weight))

    def test_permutation(self) -> None:
        x = normal(128, 12)
        result = permutation_gate(x, x, draws=199)
        self.assertEqual(result["r1"], 1.0)
        self.assertLess(result["cosine_p"], 0.01)
        self.assertTrue(result["passed"])
        self.assertEqual(result["failed_conditions"], [])

    def test_corpus_only_null(self) -> None:
        x = torch.zeros(128, 5, dtype=torch.float64)
        x[::2, 0], x[1::2, 0] = 1, -1
        report = permutation_gate(x, x.clone(), draws=199)
        self.assertFalse(report["passed"])
        self.assertTrue(report["failed_conditions"])
        self.assertEqual(set(report["per_corpus"]), {"minds14", "speech_commands"})
        for row in (report, *report["per_corpus"].values()):
            self.assertEqual(row["cosine_p"], 1.0)
            self.assertEqual(row["r1_p"], 1.0)
            self.assertEqual(row["r1"], 1 / 16)
            self.assertEqual(row["cosine_hits"], 200)
            self.assertEqual(row["r1_hits"], 200)

    def test_splits_and_geometry(self) -> None:
        self.assertFalse(set(META_SOURCES) & {*AUDIO, DINO})
        x = normal(128, 6)
        with self.assertRaises(ValueError):
            train({DINO: x}, x, torch.arange(16))
        tests = []
        for support, test in folds():
            self.assertFalse(torch.isin(test, support).any())
            tests.extend(test.tolist())
            baseline = measure(self.model, 1, x, x, support, test, ARMS[1])
            self.assertEqual(baseline["arm"], ARMS[1])
            w = ridge(x[support], x[support]).weight
            s = torch.linalg.svdvals(w)
            torch.testing.assert_close(
                torch.tensor(baseline["spectrum"], dtype=s.dtype), s / s.norm()
            )
            for tier in range(1, 5):
                row = measure(self.model, tier, x, x, support, test)
                self.assertEqual(row["identity_departure_frob"] is None, tier != 1)
                if tier == 1:
                    w = self.model(x[support], x[support]).weight
                    value = (w - torch.eye(6)).norm() / math.sqrt(6)
                    self.assertAlmostEqual(row["identity_departure_frob"],
                                           float(value.detach()))
        self.assertEqual(sorted(tests), list(range(128)))
        targets = torch.eye(3)
        self.assertEqual(retrieval(targets.roll(1, 0), targets).sum(), 0)
