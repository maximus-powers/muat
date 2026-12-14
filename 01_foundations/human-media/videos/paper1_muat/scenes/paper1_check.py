"""Numeric self-check for the film of "A Meta Universal Approximation Theorem".

Tests the functions in `paper1_math.py` against the statements of the paper
(`05_papers/paper1_muat`): the spline lemma and the bounds of the two-probe theorem,
the two-probe recovery formulas for the smooth units and for softmax pooling, the
coverage bound and its counterexamples, the extremal extensions and the sharp
criterion, the symmetry examples, the one-unit obstruction and its three-feature
bypass, saturation, rounding, editing and the two-stage bound, the conditioning of a
small receiver and its minimum-norm fit, the bit, dimension and gate counts, and the
counterexamples of the selection section. It also tests the helpers of
`paper1_speech.py` that cut a narration line into pieces, time its words and compare
a transcript with the script. Run it with

    modal run render_app.py --selfcheck

It prints one line per check and exits non-zero on the first failure.
"""
import sys

from paper1_math import *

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
        limit = 1 / (4 * m * m)
        s = np.linspace(-1, 2, 6 * 64 * 3 + 1)
        gap = square_spline(m)(s) - s * s
        check(f"square spline m={m}", gap.min() >= -TOL and gap.max() <= limit + TOL,
              f"gap in [{gap.min():.2e}, {gap.max():.6f}], bound {limit:.6f}")
        r = np.linspace(1, 2, 6 * 64 + 1)
        val = recip_spline(m)(r)
        gap = val - 1 / r
        check(f"reciprocal spline m={m}",
              gap.min() >= -TOL and gap.max() <= limit + TOL
              and val.min() >= 0.5 - TOL and val.max() <= 1 + TOL,
              f"gap max {gap.max():.6f}, values in [{val.min():.3f}, {val.max():.3f}]")
        g = np.linspace(0, 1, 8 * m + 1)   # eight points per cell, at every mesh
        err = np.abs(mul_spline(m, g[:, None], g[None, :]) - g[:, None] * g[None, :])
        check(f"product spline m={m}", err.max() <= 1 / (16 * m * m) + TOL,
              f"max {err.max():.6f}, bound {1 / (16 * m * m):.6f}")
    # The film says the largest gap of the square spline falls by exactly four.
    r = np.linspace(-1, 2, 96 * 8 + 1)
    for m in (1, 2, 4, 8):
        gap = float(np.max(square_spline(m)(r) - r * r))
        check(f"square gap is 1/(4 m^2), m={m}", abs(gap - 1 / (4 * m * m)) < 1e-9,
              f"{gap:.6f}")


def theorem() -> None:
    for m in MESHES:
        for eta in (0.0, 0.05, 0.2):
            got, limit = ray_worst_error(m, eta), eta + 5 / (4 * m * m)
            check(f"two rays m={m} eta={eta}", got <= limit + TOL,
                  f"worst {got:.6f} <= {limit:.6f}")
            got, limit = bil_worst_error(m, eta), 2 * eta + 1 / (8 * m * m)
            check(f"bilinear m={m} eta={eta}", got <= limit + TOL,
                  f"worst {got:.6f} <= {limit:.6f}")
    # Ray 1 is matched exactly, for any second reading.
    x = np.linspace(0, 1, 41)
    for m in (1, 2, 5):
        for q in (0.0, 0.37, 1.0):
            a, b = ray_decoder(m, 0.6, q)
            exact = np.max(np.abs(ray_receiver(a, b, x, 0 * x) - ray_subject(q, 0.6, x, 0 * x)))
            check(f"ray 1 exact m={m} q={q}", exact <= TOL)
    # The error the film prints for one subject and request agrees with a direct scan.
    rng = np.random.default_rng(2)
    worst = 0.0
    for _ in range(300):
        m, (v, q) = int(rng.choice([1, 2, 4, 8])), rng.uniform(0, 1, 2)
        a, b = ray_decoder(m, v, q)
        scan = max(np.max(np.abs(ray_receiver(a, b, x, 0 * x) - ray_subject(q, v, x, 0 * x))),
                   np.max(np.abs(ray_receiver(a, b, 0 * x, x) - ray_subject(q, v, 0 * x, x))))
        worst = max(worst, abs(scan - ray_error(m, v, q)))
        if ray_error(m, v, q) > 5 / (4 * m * m) + TOL:
            check("error on screen under the bound", False)
    check("error on screen equals a scan of both rays", worst <= 1e-9, f"gap {worst:.1e}")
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
    # A copy: the request is the clipped first reading, and both readings are off by
    # at most eta.
    worst, m, eta = 0.0, 3, 0.1
    for _ in range(4000):
        u, v = rng.uniform(0, 1, 2)
        q = float(clip01(u + rng.choice([-eta, eta])))
        w = bil_decoder(m, v + rng.choice([-eta, eta]), q)
        xin, t = rng.choice([-1.0, 1.0], 4), rng.choice([0.0, 1.0])
        worst = max(worst, abs(bil_value(w, xin, t) - bil_value(bil_coeffs(u, v), xin, t)))
    limit = 4 * eta + 1 / (8 * m * m)
    check("bilinear copy, eta=0.1", worst <= limit + TOL, f"worst {worst:.4f} <= {limit:.4f}")


def smooth() -> None:
    """Two probes recover the two weights of a smooth unit a * act(b x)."""
    grid = (0.3, 0.8, 1.0, 1.7, 2.5)
    worst = 0.0
    for a, b in itertools.product(grid, grid):
        got = tanh_weights(a * math.tanh(b), a * math.tanh(2 * b))
        worst = max(worst, abs(got[0] - a), abs(got[1] - b))
    check("tanh: readings at 1 and 2 give back (a, b), a, b > 0", worst < 1e-9,
          f"largest gap {worst:.1e}")
    signed = tuple(sign * g for g in grid for sign in (1.0, -1.0))
    for name, act, recover in (("SiLU", silu, silu_weights), ("GELU", gelu, gelu_weights)):
        worst = 0.0
        for a, b in itertools.product(signed, signed):
            y_plus, y_minus = (float(scaled_unit(act, a, b, x)) for x in (1.0, -1.0))
            product_gap = abs((y_plus - y_minus) - a * b)
            got = recover(y_plus, y_minus)
            worst = max(worst, product_gap, abs(got[0] - a), abs(got[1] - b))
        check(f"{name}: readings at 1 and -1 give back (a, b), a b != 0", worst < 1e-8,
              f"largest gap {worst:.1e}")
    # tanh cannot tell (a, b) from (-a, -b): the positive branch is a choice.
    x = np.linspace(-3, 3, 61)
    check("tanh: (a, b) and (-a, -b) are one function",
          np.max(np.abs(scaled_unit(np.tanh, 1.3, 0.7, x)
                        - scaled_unit(np.tanh, -1.3, -0.7, x))) < TOL)


def probes() -> None:
    # Coverage: slope at most L, agreement within e at the probes, gap at most e + 2Lh.
    rng = np.random.default_rng(3)
    grid = np.linspace(0, 1, 2001)
    for n in (3, 6, 12, 24):
        p = (np.arange(n) + 0.5) / n
        h = fill_distance(p, 0, 1)
        check(f"fill distance of {n} even probes", abs(h - 0.5 / n) < TOL, f"h = {h:.4f}")
        for slope, e in ((2.5, 0.0), (1.0, 0.1)):
            y = rng.uniform(0, 0.2, n) * slope / n      # readings a slope-limited f allows
            lower, upper = lipschitz_envelope(p, y, slope)
            lo2, up2 = lipschitz_envelope(p, y + rng.uniform(-e, e, n), slope)
            gap = max(np.max(up2(grid) - lower(grid)), np.max(upper(grid) - lo2(grid)))
            check(f"coverage bound n={n} L={slope} e={e}", gap <= e + 2 * slope * h + 1e-9,
                  f"largest gap {gap:.4f} <= {e + 2 * slope * h:.4f}")
            check(f"envelope meets the readings n={n} L={slope}",
                  np.allclose(lower(p), y) and np.allclose(upper(p), y))
    # Probes on one line: (1, 0) and (2, 0) read z = (0, 0) and z = (0, 1) alike.
    z1, z2 = np.array([0.0, 0.0]), np.array([0.0, 1.0])
    line = (np.array([1.0, 0.0]), np.array([2.0, 0.0]))
    check("collinear probes", all(z1 @ x == z2 @ x for x in line)
          and z1 @ np.array([0.0, 1.0]) != z2 @ np.array([0.0, 1.0]))
    # A point that was not queried: the zero function and an indicator agree on probes.
    probes_at, x_star = (np.arange(8) + 0.5) / 8, 0.5

    def indicator(x):
        return float(x == x_star)

    check("unqueried point", all(indicator(x) == 0 for x in probes_at)
          and indicator(0.5) == 1, "zero at all 8 probes, one at the point between them")
    # A distance panel: d(x, y) = sup_p |s_p(x) - s_p(y)|, and d <= delta + 2h.
    for h in (0.25, 1.0, 2.6):
        same = landmark_readings(-h, [0.0]) == landmark_readings(h, [0.0])
        check(f"one landmark, two subjects at distance h={h}", bool(same.all()),
              f"equal readings, {2 * h:g} apart")
    worst = 0.0
    for _ in range(2000):
        x, y = rng.uniform(-3, 3, 2)
        panel = rng.uniform(-3, 3, 5)
        h = float(np.min(np.abs(x - panel)))
        delta = float(np.max(np.abs(landmark_readings(x, panel) - landmark_readings(y, panel))))
        full = float(np.max(np.abs(landmark_readings(x, [x, y]) - landmark_readings(y, [x, y]))))
        if abs(x - y) > delta + 2 * h + 1e-9 or abs(full - abs(x - y)) > 1e-9:
            check("distance panel", False)
        worst = max(worst, abs(x - y) - delta - 2 * h)
    check("distance panel", True, f"2000 random panels, largest d - (delta + 2h) = {worst:.3f}")


def symmetries() -> None:
    zero = np.zeros(4)
    for u, v in ((0.5, 0.5), (0.0, 1.0), (0.3, 0.8)):
        c = bil_coeffs(u, v)
        mean_c, mean_last = mean_of_orderings(c)
        check(f"mean of the two orderings, z=({u}, {v})",
              np.allclose(mean_c, c) and mean_last == 0.0
              and bil_value(c, zero, 1.0) == 0.5 and bil_value(mean_c, zero, 1.0, mean_last) == 0,
              "target 1/2, mean 0 at the zero matrix and t = 1")
    x = np.linspace(-1, 1, 41)
    for s in (0.25, 1.0, 3.0, 40.0):
        check(f"rescaled unit s={s}",
              np.allclose(rescaled_unit(s, x), relu(x))
              and abs(balanced_energy(s, 0.0, 1 / s) - 1) < 1e-9
              and abs(raw_size(s) - (s * s + 1 / (s * s))) < TOL,
              f"raw size {raw_size(s):.3f}, balanced energy 1")
    check("raw size is unbounded", raw_size(1e3) > 1e5)


def activations() -> None:
    x = np.linspace(-4, 4, 161)
    check("tanh layer: the sign flip keeps every output",
          np.max(np.abs(tanh_layer(-1.0, -1.0, x) - tanh_layer(1.0, 1.0, x))) < TOL
          and np.all(tanh_layer(0.0, 0.0, x) == 0) and tanh_layer(1.0, 1.0, 1.0) != 0,
          "the midpoint (0, 0) realizes zero")
    t = math.tanh(1.0)
    check("tanh has no positive rescaling",
          abs(math.tanh(2.0) - 2 * t / (1 + t * t)) < TOL and math.tanh(2.0) < 2 * t,
          f"tanh(2) = {math.tanh(2.0):.4f}, 2 tanh(1) = {2 * t:.4f}")
    check("sigmoid unit: s(2) > 2 s(1)", silu(2.0) > 2 * silu(1.0),
          f"{float(silu(2.0)):.4f} > {float(2 * silu(1.0)):.4f}")
    check("Gaussian unit: g(2) > 2 g(1)", gelu(2.0) > 2 * gelu(1.0),
          f"{float(gelu(2.0)):.4f} > {float(2 * gelu(1.0)):.4f}")
    check("Gaussian unit matches x Phi(x) at 1", abs(float(gelu(1.0)) - 0.8413447460685429) < 1e-12)
    for a in (0.25, 0.5, 2.0, 3.0, 10.0):
        xs = np.linspace(0, 60, 6001)
        slack = tail_envelope(a, xs) - rescale_gap(silu, a, xs)
        check(f"sigmoid unit: gap under the envelope, a={a}", slack.min() >= 0,
              f"largest gap {rescale_gap(silu, a, xs).max():.4f}")
        xs = xs[(xs >= 2) & (a * xs >= 2)]
        slack = tail_envelope(a, xs) - rescale_gap(gelu, a, xs)
        check(f"Gaussian unit: gap under the envelope, a={a}", slack.min() >= 0,
              f"largest gap {rescale_gap(gelu, a, xs).max():.4f}")
    for act, name in ((silu, "sigmoid"), (gelu, "Gaussian")):
        gap = rescale_gap(act, 2.0, np.array([2.0, 3.0, 4.0, 5.0, 6.0]))
        check(f"{name} unit: the gap dies off",
              bool(np.all(np.diff(gap) < 0)) and gap[-1] < gap[0] / 10,
              f"{gap[0]:.4f} at 2, {gap[-1]:.1e} at 6")
    rng = np.random.default_rng(6)
    for _ in range(100):
        w_q, w_k, m = rng.normal(0, 1, (3, 4, 4))
        q, k = rng.normal(0, 1, (2, 4))
        if abs(np.linalg.det(m)) < 0.05:
            continue
        new_q, new_k = change_basis(w_q, w_k, m)
        before, after = attention_logit(q, k, w_q, w_k), attention_logit(q, k, new_q, new_k)
        if abs(before - after) > 1e-8 * (1 + abs(before)):
            check("attention: change of basis keeps the logit", False)
    check("attention: change of basis keeps the logit", True, "100 random bases")
    turn, eye = np.array([[0.0, -1.0], [1.0, 0.0]]), np.eye(2)
    new_q, new_k = change_basis(eye, eye, np.diag([2.0, 1.0]))
    e1, e2 = eye
    check("attention: a matrix in between can break it",
          attention_logit(e1, e2, eye, eye, turn) == -1
          and attention_logit(e1, e2, new_q, new_k, turn) == -2, "logit -1 becomes -2")


def stability() -> None:
    w = np.array([0.25, -0.25])
    check("(1/4, -1/4) rounds to zero", np.all(round_to_grid(w) == 0))
    check("probe (1, 1) sees no change", observed_error(w, [1.0, 1.0]) == 0)
    check("probe (1, -1) sees 1/2", abs(observed_error(w, [1.0, -1.0]) - 0.5) < TOL)
    rng = np.random.default_rng(4)
    for _ in range(200):          # the identity |E H^T|^2 = sum E (H^T H) E
        wm, hm = rng.normal(0, 1, (3, 4)), rng.normal(0, 1, (5, 4))
        e = round_to_grid(wm, 0.5) - wm
        lhs = np.sum((e @ hm.T) ** 2)
        rhs = np.einsum("ij,jk,ik->", e, hm.T @ hm, e)
        if abs(lhs - rhs) > 1e-9 or np.max(np.abs(e)) > 0.25 + TOL:
            check("probe Gram identity", False)
    check("probe Gram identity", True, "200 random matrices")
    start = np.zeros(2)
    check("A then B", np.array_equal(edit_shear(edit_shift(start)), [1.0, 1.0]))
    check("B then A", np.array_equal(edit_shift(edit_shear(start)), [1.0, 0.0]))
    for deg in (90, 75, 45, 17, 5):
        a = np.deg2rad(deg)
        u, v = np.array([np.cos(a), np.sin(a), 0.0]), np.array([1.0, 0.0, 0.0])
        c, delta = float(u @ v), 1.0
        edit = min_norm_edit(u, v, delta)
        ok = (abs(edit @ v) < 1e-9 and abs(edit @ u - delta) < 1e-9
              and abs(edit @ edit - protection_cost(c, delta)) < 1e-6 * protection_cost(c))
        for _ in range(50):       # in three dimensions other edits meet both conditions
            other = edit + rng.normal() * np.cross(u, v)
            ok = (ok and abs(other @ v) < 1e-9 and abs(other @ u - delta) < 1e-9
                  and other @ other >= edit @ edit - 1e-9)
        check(f"smallest protected edit, angle {deg}", ok,
              f"overlap {c:.3f}, cost {protection_cost(c):.3f}")


def subspace() -> None:
    rng = np.random.default_rng(5)
    for n, k in ((2, 1), (5, 2), (12, 3), (12, 11)):
        worst = 1.0
        for _ in range(300):
            res = basis_residuals(rng.normal(0, 1, (n, k)))
            worst = min(worst, float(res.max()))
            if abs(res.sum() - (n - k)) > 1e-8:
                check("residuals sum to N - K", False)
        check(f"subspace floor N={n} K={k}", worst >= 1 - k / n - 1e-9,
              f"smallest largest residual {worst:.4f} >= {1 - k / n:.4f}")
    for deg in (0, 25, 45, 72, 90):
        a = np.deg2rad(deg)
        res = basis_residuals(np.array([[np.cos(a)], [np.sin(a)]]))
        check(f"line at {deg} degrees", abs(res.sum() - 1) < 1e-9 and res.max() >= 0.5 - 1e-9,
              f"misses {res[0]:.3f} and {res[1]:.3f}")
    # f_theta(t) = (sum of theta) t: any number of weights, one slope.
    t = np.linspace(0, 1, 101)
    for count in (1, 4, 64, 4096):
        theta, other = rng.dirichlet(np.ones(count)) * rng.uniform(0, 1, 2)[:, None]
        gap = float(np.max(np.abs(sum_slope(theta) * t - sum_slope(other) * t)))
        check(f"sum of {count} weights: distance is the slope difference",
              abs(gap - abs(sum_slope(theta) - sum_slope(other))) < TOL
              and abs(sum_slope(theta) * 1.0 - theta.sum()) < TOL,
              "one evaluation at t = 1 returns the slope")
    for eps, cells, bits in ((0.25, 2, 1), (0.125, 4, 2), (0.0625, 8, 3), (0.1, 5, 3),
                             (0.4, 2, 1), (0.03125, 16, 4)):
        centers = slope_centers(eps)
        slopes = np.linspace(0, 1, 2001)
        reach = float(np.max(np.min(np.abs(slopes[:, None] - centers), axis=1)))
        check(f"bits for the slope at eps={eps:g}",      # one cell fewer cannot cover [0, 1]
              slope_cells(eps) == cells and slope_bits(eps) == bits and reach <= eps + TOL
              and (cells - 1) * 2 * eps < 1 and 2 ** (bits - 1) < cells <= 2 ** bits,
              f"{cells} cells, {bits} bits, farthest slope {reach:.4f} from a center")


def extensions() -> None:
    ends, readings = (0.0, 2.0), (0.0, 1.0)     # the example of the paper's second figure
    middle, radius = minimax_prediction(ends, readings, 1.0, 1.0)
    check("extremal extensions: the interval at x = 1 is [0, 1]",
          abs(middle - 0.5) < TOL and abs(radius - 0.5) < TOL,
          f"midpoint {middle:.2f}, radius {radius:.2f}")
    lower, upper = lipschitz_envelope(ends, readings, 1.0)
    xs = np.linspace(0, 2, 401)
    step = xs[1] - xs[0]
    check("extremal extensions: both fit the readings with slope at most 1",
          all(abs(g(p) - y) < TOL for g in (lower, upper) for p, y in zip(ends, readings))
          and all(np.max(np.abs(np.diff(g(xs)))) <= step + TOL for g in (lower, upper)))
    check("extremal extensions: the radius is at most the distance to a probe",
          bool(np.all((upper(xs) - lower(xs)) / 2 <= np.minimum(xs, 2 - xs) + TOL)))
    rng = np.random.default_rng(17)
    inside = True
    for _ in range(300):        # slopes in [-1, 1] whose mean is 1/2, so f(0)=0 and f(2)=1
        slopes = rng.uniform(-1, 1, len(xs) - 1)
        mean = float(slopes.mean())
        toward = 1.0 if mean <= 0.5 else -1.0
        slopes += (0.5 - mean) / (toward - mean) * (toward - slopes)
        fit = np.concatenate([[0.0], np.cumsum(slopes) * step])
        inside = inside and bool(np.all(np.abs(slopes) <= 1 + 1e-12)
                                 and abs(fit[-1] - 1) < 1e-9
                                 and np.all(fit >= lower(xs) - 1e-9)
                                 and np.all(fit <= upper(xs) + 1e-9))
    check("extremal extensions: every admissible fit lies between them", inside,
          "300 random fits of slope at most 1")
    observations = [(0.0, 1.0), (0.0, 1.0), (0.5, 0.5), (0.0, 1.0)]
    targets = [(0.0, 0.0), (1.0, 0.4), (3.0, 3.0), (0.2, 0.9)]
    floor = fiber_floor(observations, targets)
    best = min(max(float(np.max(np.abs(np.subtract(guess, targets[j])))) for j in (0, 1, 3))
               for guess in ((a, b) for a in np.linspace(0, 1, 51)
                             for b in np.linspace(0, 1, 51)))
    check("sharp criterion: half the widest fiber is the floor", abs(floor - 0.5) < TOL
          and abs(best - floor) < TOL, f"floor {floor:.2f}, best answer found {best:.2f}")


def receivers() -> None:
    rng = np.random.default_rng(19)
    worst = closed = 0.0
    for _ in range(500):
        alpha = float(rng.uniform(-3, 3))
        v = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.2, 3))
        back = pool_weights(*pool_readings(alpha, v))
        worst = max(worst, abs(back[0] - alpha), abs(back[1] - v))
        q0, k, x1, x2 = rng.uniform(-2, 2, 4)
        form = v * (x2 + (x1 - x2) * float(logistic(q0 * k * (x1 - x2))))
        closed = max(closed, abs(softmax_pool(q0, k, v, x1, x2) - form))
    check("softmax pooling: two readings give back (alpha, v), v != 0", worst < 1e-9,
          f"500 random units, largest gap {worst:.1e}")
    check("softmax pooling: v (x2 + (x1 - x2) s(alpha (x1 - x2)))", closed < 1e-12,
          f"largest gap {closed:.1e}")
    y1, y2 = pool_readings(0.7, -1.3)
    check("softmax pooling: the readings are (v, v s(alpha))",
          abs(y1 + 1.3) < TOL and abs(y2 + 1.3 * float(logistic(0.7))) < TOL)


def selection() -> None:
    rng = np.random.default_rng(23)
    check("quadratic unit: the loop of readings closes on opposite weights",
          np.allclose(half_angle(2 * np.pi), -half_angle(0.0))
          and np.allclose(quad_readings(half_angle(2 * np.pi)), quad_readings(half_angle(0.0))))
    worst = 0.0
    for _ in range(400):
        w, x = rng.normal(0, 1, 2), rng.normal(0, 1, 2)
        fit = three_feature_value(three_feature_weights(quad_readings(w)), x)
        worst = max(worst, abs(fit - quad_unit(w, x)))
    check("quadratic unit: three features reproduce it from three readings", worst < 1e-9,
          f"400 random units, largest gap {worst:.1e}")
    thetas = np.linspace(0, 2 * np.pi, 721)
    circle = [np.array([np.cos(t), np.sin(t)]) for t in np.linspace(0, 2 * np.pi, 721)]
    decoders = {
        "a fixed weight": lambda s: np.array([1.0, 0.0]),
        "the zero weight": lambda s: np.zeros(2),
        "square roots of two readings": lambda s: np.sqrt(np.maximum(s[:2], 0.0)),
        "a linear map of the readings": lambda s: np.array([s[0] - s[1], s[2] - 1.0]),
    }
    for name, decoder in decoders.items():
        gap = max(abs(quad_unit(decoder(quad_readings(half_angle(t))), x)
                      - quad_unit(half_angle(t), x)) for t in thetas for x in circle)
        check(f"quadratic unit: {name} errs by at least 1", gap >= 1 - 1e-4, f"worst {gap:.4f}")


def noise() -> None:
    for b in (0.5, 1.0, 2.0, 4.0, 8.0):
        for p in (0.5, 1.0, 2.0):
            gap, limit = tanh_probe_gap(b, p), saturation_bound(b, p)
            check(f"saturation: b={b:g}, p={p:g}", 0 <= gap <= limit,
                  f"{gap:.2e} <= {limit:.2e}")
        check(f"saturation: the functions differ at 1/b, b={b:g}",
              abs(tanh_probe_gap(b, 1 / b) - (np.tanh(2) - np.tanh(1))) < 1e-12)
    check("tanh 2 - tanh 1 > 1/5", np.tanh(2) - np.tanh(1) > 0.2,
          f"{np.tanh(2) - np.tanh(1):.4f}")
    for eps1, eps2, slope in ((0.1, 0.05, 2.0), (0.0, 0.2, 3.0), (0.3, 0.0, 0.5)):
        x = np.linspace(-1, 1, 21)          # f(x) = x, g(y) = L y, each off by a constant
        got = np.max(np.abs((slope * (x + eps1) + eps2) - slope * x))
        check(f"two stages: the bound {eps2:g} + {slope:g} x {eps1:g} is attained",
              abs(got - two_stage_error(eps1, eps2, slope)) < TOL)


def recovery() -> None:
    rng = np.random.default_rng(29)
    for c in (0.0, 0.2, 0.5, 0.9):
        lam = row_sum_norm(np.linalg.inv(np.array([[1.0, c], [c, 1.0]])))
        check(f"two features that overlap by {c:g}: Lambda = 1 / (1 - c)",
              abs(lam - 1 / (1 - c)) < 1e-9, f"{lam:.3f}")
    worst = -1.0
    for _ in range(300):        # features bounded by 1 on a grid, readings at chosen points
        r = int(rng.integers(1, 4))
        grid = np.linspace(-1, 1, 201)
        phis = np.array([np.cos((j + 1) * grid + rng.uniform(0, 3)) for j in range(r)])
        coeffs = rng.uniform(-1, 1, r)
        e, eta = float(rng.uniform(0, 0.1)), float(rng.uniform(0, 0.1))
        f = coeffs @ phis + e * np.sin(7 * grid)
        at = rng.choice(len(grid), size=r + 2, replace=False)
        g = phis[:, at].T
        left = np.linalg.pinv(g)
        if np.linalg.matrix_rank(g) < r:
            continue
        y = f[at] + rng.uniform(-eta, eta, len(at))
        err = float(np.max(np.abs((left @ y) @ phis - f)))
        worst = max(worst, err - recovery_bound(e, eta, r, 1.0, row_sum_norm(left)))
    check("small receiver: error at most e + r M Lambda (eta + e)", worst <= 1e-9,
          f"300 random panels, largest error minus bound {worst:.3f}")
    for _ in range(200):
        rows, size = int(rng.integers(1, 4)), int(rng.integers(4, 9))
        g, y = rng.normal(0, 1, (rows, size)), rng.normal(0, 1, rows)
        w0 = min_norm_fit(g, y)
        null = np.linalg.svd(g)[2][rows:]
        w = w0 + rng.normal(0, 1, len(null)) @ null
        if not (np.allclose(g @ w0, y) and np.allclose(g @ w, y)
                and abs(w @ w - w0 @ w0 - (w - w0) @ (w - w0)) < 1e-8):
            check("minimum-norm fit", False)
    check("minimum-norm fit: any other fit is longer, by Pythagoras", True, "200 random fits")


def resources() -> None:
    check("gates per block: 2 + (m - 1) + 2 (3m - 1) = 7m - 1",
          all(block_gates(m) == 7 * m - 1 for m in range(1, 200)))
    for blocks, eps in ((1, 0.5), (4, 0.1), (4, 0.01), (16, 0.05), (64, 0.001)):
        m = block_mesh(blocks, eps)
        slots = blocks * block_gates(m)
        limit = 7 * blocks * (2 + np.sqrt(5 * blocks / (2 * eps)))
        check(f"blocks: B={blocks}, eps={eps:g}",
              block_error(blocks, m, 0.0) <= eps / 2 and slots <= limit,
              f"m={m}, error {block_error(blocks, m, 0.0):.2e}, "
              f"{slots} gates <= {limit:.0f}")
    check("dimension count: K / N >= 1 - (eps / alpha)^2",
          abs(dimension_floor(0.5, 1.0) - 0.75) < TOL and dimension_floor(1.0, 1.0) == 0.0)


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
    # One reading (the sum of the coordinates): (0, 1) and (1, 0) share it, at distance one.
    za, zb = np.array([0.0, 1.0]), np.array([1.0, 0.0])
    check("one scalar reading", za.sum() == zb.sum() and np.max(np.abs(za - zb)) == 1
          and bil_value(bil_coeffs(*za), e10, 0) == 0 and bil_value(bil_coeffs(*zb), e10, 0) == 1)
    plus, minus = np.array([1.0, 1, 1, 1]), np.array([1.0, 1, 1, -1])
    check("interaction sign",
          bil_value(plus, e11, 0) == 1 and bil_value(minus, e11, 0) == 0
          and all(bil_value(plus, p, 0) == bil_value(minus, p, 0) for p in (e10, e01))
          and bil_value(plus, e00 + e11, 0) == 2 and bil_value(minus, e00 + e11, 0) == 0)
    vee = [bil_value(bil_coeffs(0.5, 0.5), np.zeros(4), t) for t in (-1.0, 0.0, 1.0)]
    check("one unit: the target on the zero matrix is a V", vee == [0.5, 0.0, 0.5], str(vee))
    shown = [0.25 + 0.25 * relu(t) for t in (-1.0, 0.0, 1.0)]
    check("one unit: the candidate on screen is off by 1/4",
          max(abs(a - b) for a, b in zip(shown, vee)) == 0.25)
    rng = np.random.default_rng(1)       # any monotone triple misses the V by 1/4 somewhere
    best = 1.0
    for _ in range(20000):
        c, amp, n, b = rng.normal(0, 1, 4)
        g = [c + amp * relu(n * t + b) for t in (-1.0, 0.0, 1.0)]
        best = min(best, max(abs(g[0] - 0.5), abs(g[1]), abs(g[2] - 0.5)))
    check("one unit: error at least 1/4", best >= 0.25 - TOL, f"best found {best:.4f}")


def speech() -> None:
    import paper1_speech as sp

    line = ("One fixed decoder reads two probe activations. It writes the weights of a new "
            "network, and that network stays within the tolerance you chose, for every "
            "subject, every request and every input of the family, as the theorem states.")
    parts = sp.chunks(line)
    sizes = [len(part.split()) for part in parts]
    check("narration pieces: none shorter than six words", len(parts) > 1 and min(sizes) >= 6,
          str(sizes))
    check("narration pieces: the line is kept whole", " ".join(parts) == line)
    times = sp.word_times(line, 20.0, [(part, 6.0) for part in parts])
    starts = [start for _, start in times]
    check("word times: one per word, in order",
          len(times) == len(line.split()) and starts == sorted(starts))
    gap = sp.SENTENCE_GAP if parts[0][-1] in ".?!" else sp.CLAUSE_GAP
    begins = times[sp.find_cue(times, " ".join(parts[1].split()[:3]))][1]
    check("word times: a piece begins where it was recorded", abs(begins - (6.0 + gap)) < TOL)
    check("word times: words that are not in the line", sp.find_cue(times, "no such words") == -1)

    rate = 24_000
    tone = (0.3 * np.sin(2 * np.pi * 220 * np.arange(rate) / rate)).astype(np.float32)

    def spaced(seconds: float) -> np.ndarray:
        return np.concatenate([tone, np.zeros(int(seconds * rate), np.float32), tone])

    long = sp.pauses(sp.tightened(spaced(1.2), rate), rate)
    check("a long pause is shortened", len(long) == 1 and abs(long[0] - sp.LONGEST_PAUSE) <= 0.04,
          str(long))
    check("a short pause is kept", len(sp.tightened(spaced(0.3), rate)) == len(spaced(0.3)))
    check("transcript: digits and a name Whisper respells",
          sp.compare("Yoneda's lemma is one hundred percent exact in 1954.",
                     "Yonada's lemma is 100% exact in 1954.")[0] == 1.0)
    check("transcript: a number said with and without 'and'",
          sp.compare("one hundred and five named results", "105 named results")[0] == 1.0)
    check("transcript: a section number and a difference written with signs",
          sp.compare("Section four point one has seven m minus one gates per block.",
                     "Section 4.1 has 7M-1 gates per block.")[0] == 1.0)
    check("transcript: SiLU and GELU as Whisper writes them",
          sp.compare("built on SiLU or GELU", "built on Silloo or jell-u")[0] == 1.0
          and sp.compare("built on SiLU or GELU", "built on silo or jello")[0] < 1.0)
    said = "b ɪ l t ɔ n s ɪ l uː ɔːɹ dʒ ɛ l uː"
    check("sounds: listed words said as listed", sp.unheard("built on SiLU or GELU", said) == [])
    check("sounds: another vowel and a hard g are caught",
          sp.unheard("built on SiLU or GELU", "b ɪ l t ɔ n s iː l uː ɔːɹ ɡ ɛ l uː")
          == ["SiLU", "GELU"])
    check("sounds: a line without a listed word is not checked",
          sp.listed("built on hyperbolic tangent") == []
          and sp.unheard("built on hyperbolic tangent", "") == [])
    check("the voice is handed respelled words",
          sp.spoken("Cybenko, SiLU and GELU", "zac") == "Cy-benko, Sill-oo and Jell-oo")
    check("transcript: a wrong word is caught",
          sp.compare("the Yoneda square", "the Canada square")[0] < 1.0)


def table() -> None:
    print("\n m   two rays worst   bound 5/(4m^2)   bilinear worst   bound 1/(8m^2)")
    for m in (1, 2, 4, 8, 16, 32, 64):
        print(f"{m:3d}   {ray_worst_error(m):.3e}        {5 / (4 * m * m):.3e}"
              f"        {bil_worst_error(m):.3e}        {1 / (8 * m * m):.3e}")


if __name__ == "__main__":
    lemma()
    theorem()
    smooth()
    probes()
    symmetries()
    activations()
    stability()
    subspace()
    necessity()
    extensions()
    receivers()
    selection()
    noise()
    recovery()
    resources()
    speech()
    table()
    print(f"\n{passed} checks passed")
