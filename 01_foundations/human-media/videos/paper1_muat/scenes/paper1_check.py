"""Numeric self-check for the film of "A Meta Universal Approximation Theorem".

Tests the functions in `paper1_kit.py` against the statements of the paper
(`05_papers/paper1_muat/main.tex`): the spline lemma, both bounds of the theorem
and every counterexample of the necessity section. Run it with

    modal run render_app.py --selfcheck

It prints one line per check and exits non-zero on the first failure.
"""
import sys

from paper1_kit import *

TOL = 1e-12
MESHES = (1, 2, 3, 4, 8, 16, 32, 64)
passed = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global passed
    print(f"{'ok  ' if ok else 'FAIL'} {name}  {detail}")
    if not ok:
        sys.exit(1)
    passed += 1


def lemma() -> None:
    for m in MESHES:
        bound = 1 / (4 * m * m)
        s = np.linspace(-1, 2, 6 * 64 * 3 + 1)
        gap = square_spline(m)(s) - s * s
        check(f"square spline m={m}", gap.min() >= -TOL and gap.max() <= bound + TOL,
              f"gap in [{gap.min():.2e}, {gap.max():.6f}], bound {bound:.6f}")
        r = np.linspace(1, 2, 6 * 64 + 1)
        val = recip_spline(m)(r)
        gap = val - 1 / r
        check(f"reciprocal spline m={m}",
              gap.min() >= -TOL and gap.max() <= bound + TOL
              and val.min() >= 0.5 - TOL and val.max() <= 1 + TOL,
              f"gap max {gap.max():.6f}, values in [{val.min():.3f}, {val.max():.3f}]")
        g = np.linspace(0, 1, 8 * m + 1)   # eight points per cell, at every mesh
        err = np.abs(mul_spline(m, g[:, None], g[None, :]) - g[:, None] * g[None, :])
        check(f"product spline m={m}", err.max() <= 1 / (16 * m * m) + TOL,
              f"max {err.max():.6f}, bound {1 / (16 * m * m):.6f}")


def theorem() -> None:
    for m in MESHES:
        for eta in (0.0, 0.05, 0.2):
            got, bound = ray_worst_error(m, eta), eta + 5 / (4 * m * m)
            check(f"two rays m={m} eta={eta}", got <= bound + TOL,
                  f"worst {got:.6f} <= {bound:.6f}")
            got, bound = bil_worst_error(m, eta), 2 * eta + 1 / (8 * m * m)
            check(f"bilinear m={m} eta={eta}", got <= bound + TOL,
                  f"worst {got:.6f} <= {bound:.6f}")
    # Ray 1 is matched exactly, for any second reading.
    x = np.linspace(0, 1, 41)
    for m in (1, 2, 5):
        for q in (0.0, 0.37, 1.0):
            a, b = ray_decoder(m, 0.6, q)
            exact = np.max(np.abs(ray_receiver(a, b, x, 0 * x) - ray_subject(q, 0.6, x, 0 * x)))
            check(f"ray 1 exact m={m} q={q}", exact <= TOL)
    # Protected inputs (second row of X empty): error at most eta.
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(4000):
        u, v, q = rng.uniform(0, 1, 3)
        eta = 0.2
        w = bil_decoder(3, v + rng.uniform(-eta, eta), q)
        xin = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), 0.0, 0.0])
        t = rng.uniform(-1, 1)
        worst = max(worst, abs(bil_value(w, xin, t) - bil_value(bil_coeffs(u, v), xin, t)))
    check("bilinear protected inputs, eta=0.2", worst <= 0.2 + TOL, f"worst {worst:.4f}")
    # Copy: both readings within eta, request taken from the first reading.
    worst = 0.0
    for _ in range(4000):
        u, v = rng.uniform(0, 1, 2)
        eta, m = 0.1, 4
        q = float(clip01(u + rng.uniform(-eta, eta)))
        w = bil_decoder(m, v + rng.uniform(-eta, eta), q)
        xin, t = rng.choice([-1.0, 1.0], 4), rng.choice([0.0, 1.0])
        worst = max(worst, abs(bil_value(w, xin, t) - bil_value(bil_coeffs(u, v), xin, t)))
    check("bilinear copy, eta=0.1 m=4", worst <= 4 * 0.1 + 1 / (8 * 16) + TOL,
          f"worst {worst:.4f} <= {4 * 0.1 + 1 / 128:.4f}")


def necessity() -> None:
    e01, e10, e11 = np.array([0, 1.0, 0, 0]), np.array([0, 0, 1.0, 0]), np.array([0, 0, 0, 1.0])
    e00 = np.array([1.0, 0, 0, 0])
    for m in (1, 3, 8):
        w = bil_decoder(m, 0.0, float(clip01(0.0)))
        check(f"copy loses the first reading, m={m}",
              bil_value(w, e10, 0) == 0 and bil_value(bil_coeffs(1, 0), e10, 0) == 1)
        w = bil_decoder(m, 1.0, 0.0)
        check(f"unbounded input, m={m}",
              all(abs(bil_value(w, t * e01, 0) - t) < TOL for t in (0.5, 3.0, 40.0))
              and bil_value(bil_coeffs(0, 0), 40 * e01, 0) == 0)
        a, b = ray_decoder(m, 0.3, -1.0)
        check(f"singular request q=-1, m={m}",
              ray_receiver(a, b, 0, 1) == 0 and ray_subject(-1, 1, 0, 1) == 1)
        w = bil_decoder(m, 2.0, 0.0)
        check(f"clipped subject v=2, m={m}",
              bil_value(w, e01, 0) == 1 and bil_value(bil_coeffs(0, 2), e01, 0) == 2)
    check("lost second coordinate", ray_subject(0, 0, 0, 1) == 0 and ray_subject(0, 1, 0, 1) == 1
          and min(max(abs(y), abs(y - 1)) for y in np.linspace(-1, 2, 301)) >= 0.5 - TOL)
    plus, minus = np.array([1.0, 1, 1, 1]), np.array([1.0, 1, 1, -1])
    check("interaction sign",
          bil_value(plus, e11, 0) == 1 and bil_value(minus, e11, 0) == 0
          and all(bil_value(plus, p, 0) == bil_value(minus, p, 0) for p in (e10, e01))
          and bil_value(plus, e00 + e11, 0) == 2 and bil_value(minus, e00 + e11, 0) == 0)
    vee = [bil_value(bil_coeffs(0.4, 0.7), np.zeros(4), t) for t in (-1.0, 0.0, 1.0)]
    check("one unit: the target on X = 0 is a V", vee == [0.5, 0.0, 0.5], str(vee))
    # Any monotone triple misses (1/2, 0, 1/2) by at least 1/4 somewhere.
    rng = np.random.default_rng(1)
    best = 1.0
    for _ in range(20000):
        c, amp, n, b = rng.normal(0, 1, 4)
        g = [c + amp * relu(n * t + b) for t in (-1.0, 0.0, 1.0)]
        best = min(best, max(abs(g[0] - 0.5), abs(g[1]), abs(g[2] - 0.5)))
    check("one unit: error at least 1/4", best >= 0.25 - TOL, f"best found {best:.4f}")
    check("discrete weights", ray_subject(0, 0, 1, 0) == 0 and ray_subject(1, 0, 1, 0) == 1)


def table() -> None:
    print("\n m   two rays worst   bound 5/(4m^2)   bilinear worst   bound 1/(8m^2)")
    for m in (1, 2, 4, 8, 16, 32, 64):
        print(f"{m:3d}   {ray_worst_error(m):.3e}        {5 / (4 * m * m):.3e}"
              f"        {bil_worst_error(m):.3e}        {1 / (8 * m * m):.3e}")


if __name__ == "__main__":
    lemma()
    theorem()
    necessity()
    table()
    print(f"\n{passed} checks passed")
