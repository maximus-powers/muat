"""The formulas of "A Meta Universal Approximation Theorem" as plain functions.

Everything the film draws or prints is computed here from the statements of the paper
(`05_papers/paper1_muat`). Nothing in this file imports Manim, so `paper1_check.py`
can test it on its own.
"""
import itertools
import math
from functools import cache
from statistics import NormalDist

import numpy as np


def relu(x):
    return np.maximum(0.0, x)


# ----------------------------------------------------------- the constructive theorem


def hinge_interpolant(f, r0: float, h: float, cells: int):
    """Linear interpolant of `f` on r0 + j*h, j = 0..cells, written as a sum of hinges."""
    knots = r0 + h * np.arange(cells + 1)
    slopes = np.diff(f(knots)) / h

    def interp(x):
        x = np.asarray(x, dtype=float)
        out = f(knots[0]) + slopes[0] * (x - knots[0])
        for j in range(1, cells):
            out = out + (slopes[j] - slopes[j - 1]) * relu(x - knots[j])
        return out

    return interp


@cache
def square_spline(m: int):
    """S_m: the interpolant of r^2 on [-1, 2] with mesh 1/m (3m - 1 interior hinges)."""
    return hinge_interpolant(lambda r: r * r, -1.0, 1.0 / m, 3 * m)


@cache
def recip_spline(m: int):
    """R_m: the interpolant of 1/r on [1, 2] with mesh 1/m (m - 1 interior hinges)."""
    return hinge_interpolant(lambda r: 1.0 / r, 1.0, 1.0 / m, m)


def recip_gap(m: int) -> float:
    """Largest distance between R_m and 1/r on [1, 2], on a fine grid."""
    r = np.linspace(1.0, 2.0, 64 * m + 1)
    return float(np.max(recip_spline(m)(r) - 1.0 / r))


def mul_spline(m: int, x, y):
    """M_m(x, y) = (S_m(x + y) - S_m(x - y)) / 4."""
    s = square_spline(m)
    return 0.25 * (s(np.add(x, y)) - s(np.subtract(x, y)))


def clip01(r):
    """c(r) = relu(r) - relu(r - 1), the clip to [0, 1]."""
    r = np.asarray(r, dtype=float)
    return relu(r) - relu(r - 1.0)


def ray_subject(u, v, x1, x2):
    """F_{u,v}(x) = relu((1 + u) x1 + (1 + v) x2 - 1)."""
    return relu((1 + u) * x1 + (1 + v) * x2 - 1)


def ray_receiver(a, b, x1, x2):
    """G_{a,b}(x) = relu(a (x1 + b x2) - 1)."""
    return relu(a * (x1 + b * x2) - 1)


def ray_decoder(m: int, s2, q):
    """The two-ray decoder: weights (a, b) from the second reading and the request."""
    a = 1.0 + np.asarray(q, dtype=float)
    d = recip_spline(m)(a)
    return a, d + mul_spline(m, clip01(s2), d)


def ray_error(m: int, v: float, q: float, s2: float | None = None) -> float:
    """Largest |G - F_{q,v}| on the two rays for one subject and request. The first ray
    is matched exactly and the difference on the second grows with the input, so the
    end of the second ray decides."""
    a, b = ray_decoder(m, v if s2 is None else s2, q)
    return float(abs(relu(a * b - 1) - relu((1 + v) - 1)))


def bil_coeffs(u, v) -> np.ndarray:
    """Coefficients of L_{u,v} on (X00, X01, X10, X11)."""
    return np.array([1.0, v, u, u * v])


def bil_decoder(m: int, s2, q) -> np.ndarray:
    """The bilinear decoder without its last entry: the four weights both rows share."""
    vh = float(clip01(s2))
    return np.array([1.0, vh, q, float(mul_spline(m, q, vh))])


def bil_value(c, x, t: float, last: float = 1.0) -> float:
    """(relu(c.x + last*t) + relu(c.x - last*t)) / 2: two rows (c, +last) and (c, -last)."""
    lin = float(np.dot(c, x))
    return 0.5 * (relu(lin + last * t) + relu(lin - last * t))


@cache
def ray_worst_error(m: int, eta: float = 0.0) -> float:
    """Largest |G - F_{q,v}| on the two rays over a grid of requests, subjects, inputs
    and second-reading errors of size up to eta."""
    q = np.linspace(0, 1, 8 * m + 1)[:, None, None, None]
    v = np.linspace(0, 1, 8 * m + 1)[None, :, None, None]
    d = np.array([-eta, 0.0, eta])[None, None, :, None]
    x = np.linspace(0, 1, 5)[None, None, None, :]
    a, b = ray_decoder(m, v + d, q)
    return float(np.max(np.abs(relu(a * b * x - 1) - relu((1 + v) * x - 1))))


@cache
def bil_worst_error(m: int, eta: float = 0.0) -> float:
    """Largest |N - B_{q,v}| found over a grid of requests, subjects and second-reading
    errors, at the corners of the input box and t in {0, 1}."""
    n = 8 * m + 1
    q = np.linspace(0, 1, n)[:, None, None]
    v = np.linspace(0, 1, n)[None, :, None]
    d = np.array([-eta, 0.0, eta])[None, None, :]
    vh = clip01(v + d)
    prod = mul_spline(m, q, vh)
    worst = 0.0
    for x in itertools.product((-1.0, 1.0), repeat=4):
        got = x[0] + vh * x[1] + q * x[2] + prod * x[3]
        want = x[0] + v * x[1] + q * x[2] + q * v * x[3]
        for t in (0.0, 1.0):
            diff = (relu(got + t) + relu(got - t)) - (relu(want + t) + relu(want - t))
            worst = max(worst, float(np.max(np.abs(diff))) / 2)
    return worst


# -------------------------------------------------------- what finite probes determine


def fill_distance(probes, lo: float, hi: float) -> float:
    """h: the largest distance from a point of [lo, hi] to its nearest probe."""
    p = np.sort(np.asarray(probes, dtype=float))
    gaps = np.diff(p) / 2
    return float(max(p[0] - lo, hi - p[-1], gaps.max() if len(gaps) else 0.0))


def lipschitz_envelope(probes, values, slope: float):
    """Lower and upper limits of every function with the given readings whose slope
    never exceeds `slope` in size. Returns (lower, upper) as functions of x."""
    p = np.asarray(probes, dtype=float)
    y = np.asarray(values, dtype=float)

    def lower(x):
        x = np.asarray(x, dtype=float)[..., None]
        return np.max(y - slope * np.abs(x - p), axis=-1)

    def upper(x):
        x = np.asarray(x, dtype=float)[..., None]
        return np.min(y + slope * np.abs(x - p), axis=-1)

    return lower, upper


def landmark_readings(x: float, landmarks) -> np.ndarray:
    """s_p(x) = |x - p|: the distance from a point of the line to each landmark."""
    return np.abs(float(x) - np.asarray(landmarks, dtype=float))


# ------------------------------------------------------ symmetries of the weight array


def mean_of_orderings(coeffs: np.ndarray) -> tuple[np.ndarray, float]:
    """Entrywise mean of the row pair ((c, +1), (c, -1)) and of the same pair listed in
    the other order. Both rows of the mean are (c, 0): returns (c, 0.0)."""
    first = np.array([[*coeffs, 1.0], [*coeffs, -1.0]])
    mean = 0.5 * (first + first[::-1])
    return mean[0, :-1], float(mean[0, -1])


def rescaled_unit(s: float, x):
    """One ReLU unit with incoming weight s and outgoing weight 1/s."""
    return (1.0 / s) * relu(s * np.asarray(x, dtype=float))


def raw_size(s: float) -> float:
    """Sum of the squared weights of that unit: s^2 + s^-2."""
    return s * s + 1.0 / (s * s)


def balanced_energy(a: float, b: float, c: float) -> float:
    """|c|^2 (|a|^2 + b^2) for incoming weight a, bias b and outgoing weight c."""
    return c * c * (a * a + b * b)


# ------------------------------------------------- other activations, and attention


def tanh_layer(v: float, w: float, x):
    """v * tanh(w * x): a bias-free layer with one hidden unit."""
    return v * np.tanh(w * np.asarray(x, dtype=float))


def silu(x):
    """The sigmoid linear unit s(x) = x / (1 + exp(-x))."""
    x = np.asarray(x, dtype=float)
    return x / (1.0 + np.exp(-x))


def gelu(x):
    """The Gaussian error linear unit g(x) = x * Phi(x), Phi the standard normal
    distribution function."""
    x = np.asarray(x, dtype=float)
    return x * 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def scaled_unit(act, a: float, b: float, x):
    """a * act(b * x): one unit with amplitude a and stretch b."""
    return a * act(b * np.asarray(x, dtype=float))


def tanh_weights(y1: float, y2: float) -> tuple[float, float]:
    """(a, b) with a, b > 0 from the readings a tanh(b) and a tanh(2b) at inputs 1, 2.

    With t = tanh(b) the double-angle identity gives y2 = 2 a t / (1 + t^2), so
    t^2 = (2 y1 - y2) / y2."""
    t = math.sqrt((2 * y1 - y2) / y2)
    return y1 / t, 0.5 * math.log((1 + t) / (1 - t))


def silu_weights(y_plus: float, y_minus: float) -> tuple[float, float]:
    """(a, b) with a b != 0 from the readings of a silu(b x) at inputs 1 and -1.

    Their difference is a b and minus their ratio is exp(b)."""
    b = math.log(-y_plus / y_minus)
    return (y_plus - y_minus) / b, b


def gelu_weights(y_plus: float, y_minus: float) -> tuple[float, float]:
    """(a, b) with a b != 0 from the readings of a gelu(b x) at inputs 1 and -1.

    Their difference d is a b, and y_plus / d = Phi(b)."""
    d = y_plus - y_minus
    b = NormalDist().inv_cdf(y_plus / d)
    return d / b, b


def rescale_gap(act, a: float, x):
    """|act(a x) / a - act(x)|: what a unit's output changes by when the weight going
    in is scaled by a and the weight coming out by 1/a."""
    x = np.asarray(x, dtype=float)
    return np.abs(act(a * x) / a - act(x))


def tail_envelope(a: float, x):
    """(4 / b) exp(-b x / 2) with b = min(a, 1): the paper's bound on `rescale_gap`
    (for the sigmoid unit when x >= 0, for the Gaussian unit when x and a x >= 2)."""
    b = min(a, 1.0)
    return 4.0 / b * np.exp(-b * np.asarray(x, dtype=float) / 2.0)


def attention_logit(q, k, w_q, w_k, between=None) -> float:
    """q^T W_Q J W_K^T k, with J the identity unless `between` is given."""
    w_q, w_k = np.asarray(w_q, dtype=float), np.asarray(w_k, dtype=float)
    j = np.eye(w_q.shape[1]) if between is None else np.asarray(between, dtype=float)
    return float(np.asarray(q, dtype=float) @ w_q @ j @ w_k.T @ np.asarray(k, dtype=float))


def change_basis(w_q, w_k, m) -> tuple[np.ndarray, np.ndarray]:
    """(W_Q M, W_K N^T) for the invertible matrix M and N = M^-1."""
    m = np.asarray(m, dtype=float)
    return np.asarray(w_q, dtype=float) @ m, np.asarray(w_k, dtype=float) @ np.linalg.inv(m).T


# ----------------------------------------------------------- rounding and repeated edits


def round_to_grid(w, spacing: float = 1.0) -> np.ndarray:
    """Q(w) = spacing * floor(w / spacing + 1/2), entry by entry."""
    w = np.asarray(w, dtype=float)
    return spacing * np.floor(w / spacing + 0.5)


def observed_error(weights, probe, spacing: float = 1.0) -> float:
    """|(Q(w) - w) . probe|: the change rounding makes to one probe's reading."""
    err = round_to_grid(weights, spacing) - np.asarray(weights, dtype=float)
    return float(abs(np.dot(err, np.asarray(probe, dtype=float))))


def edit_shift(p):
    """A(x, y) = (x + 1, y)."""
    return np.array([p[0] + 1.0, p[1]])


def edit_shear(p):
    """B(x, y) = (x, y + x)."""
    return np.array([p[0], p[1] + p[0]])


def min_norm_edit(u, v, delta: float) -> np.ndarray:
    """The smallest w with w.v = 0 and w.u = delta, for unit vectors u and v."""
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    c = float(np.dot(u, v))
    return delta / (1 - c * c) * (u - c * v)


def protection_cost(c: float, delta: float = 1.0) -> float:
    """|w*|^2 = delta^2 / (1 - c^2)."""
    return delta * delta / (1 - c * c)


# ------------------------------------------------- behavioral complexity and subspaces


def sum_slope(theta) -> float:
    """The slope of f_theta(t) = (theta_1 + ... + theta_P) t."""
    return float(np.sum(np.asarray(theta, dtype=float)))


def slope_cells(eps: float) -> int:
    """ceil(1 / (2 eps)): the least number of intervals of radius eps covering the
    slopes in [0, 1]."""
    return math.ceil(1.0 / (2.0 * eps) - 1e-9)


def slope_bits(eps: float) -> int:
    """ceil(log2(ceil(1 / (2 eps)))): the bits a binary description of the slope needs
    for uniform error eps."""
    return math.ceil(math.log2(slope_cells(eps)) - 1e-9)


def slope_centers(eps: float) -> np.ndarray:
    """Midpoints of the equal cells that attain `slope_cells`."""
    n = slope_cells(eps)
    return (np.arange(n) + 0.5) / n


def basis_residuals(basis) -> np.ndarray:
    """Squared distance from each standard basis vector to the span of the columns."""
    q, _ = np.linalg.qr(np.asarray(basis, dtype=float))
    return 1.0 - np.sum(q * q, axis=1)


# ------------------------------------------------- extremal extensions and observation fibers


def minimax_prediction(probes, values, slope: float, x: float) -> tuple[float, float]:
    """(c, r) at the input x: the midpoint of the interval [l(x), u(x)] of values that
    functions of slope at most `slope` with these readings can take, and its half-width."""
    lower, upper = lipschitz_envelope(probes, values, slope)
    lo, hi = float(lower(x)), float(upper(x))
    return (lo + hi) / 2.0, (hi - lo) / 2.0


def fiber_floor(observations, targets) -> float:
    """Half the largest distance between two targets whose observations are equal: the
    error that no decoder of these observations can go below."""
    worst = 0.0
    for (o1, t1), (o2, t2) in itertools.combinations(zip(observations, targets), 2):
        if np.allclose(o1, o2):
            worst = max(worst, float(np.max(np.abs(np.subtract(t1, t2)))))
    return worst / 2.0


# ----------------------------------------------------------- softmax pooling over two tokens


def logistic(t):
    """s(t) = 1 / (1 + exp(-t))."""
    return 1.0 / (1.0 + np.exp(-np.asarray(t, dtype=float)))


def softmax_pool(q0: float, k: float, v: float, x1: float, x2: float) -> float:
    """Two tokens with keys k x_i and values v x_i, pooled by the softmax of the logits
    q0 k x_i for a query q0 that does not depend on the input."""
    logits = np.array([q0 * k * x1, q0 * k * x2])
    share = np.exp(logits - logits.max())
    share = share / share.sum()
    return float(v * (share[0] * x1 + share[1] * x2))


def pool_readings(alpha: float, v: float) -> tuple[float, float]:
    """The readings at the token pairs (1, 1) and (1, 0): (v, v s(alpha))."""
    return softmax_pool(1.0, alpha, v, 1.0, 1.0), softmax_pool(1.0, alpha, v, 1.0, 0.0)


def pool_weights(y1: float, y2: float) -> tuple[float, float]:
    """(alpha, v) with v != 0 from those two readings: v = y1 and
    alpha = log(y2 / (y1 - y2))."""
    return math.log(y2 / (y1 - y2)), y1


# ------------------------------------------------------- one quadratic unit and its fiber


def quad_unit(w, x) -> float:
    """f_w(x) = (w1 x1 + w2 x2)^2."""
    return float(np.dot(np.asarray(w, dtype=float), np.asarray(x, dtype=float))) ** 2


QUAD_PROBES = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))


def quad_readings(w) -> np.ndarray:
    """The readings of f_w at (1, 0), (0, 1) and (1, 1)."""
    return np.array([quad_unit(w, p) for p in QUAD_PROBES])


def half_angle(theta: float) -> np.ndarray:
    """u_theta = (cos(theta / 2), sin(theta / 2))."""
    return np.array([math.cos(theta / 2.0), math.sin(theta / 2.0)])


def three_feature_weights(s) -> np.ndarray:
    """Weights of the features x1^2, x2^2, (x1 + x2)^2 from the three readings:
    (s1 - c, s2 - c, c) with c = (s3 - s1 - s2) / 2."""
    c = (s[2] - s[0] - s[1]) / 2.0
    return np.array([s[0] - c, s[1] - c, c])


def three_feature_value(weights, x) -> float:
    return float(weights[0] * x[0] ** 2 + weights[1] * x[1] ** 2
                 + weights[2] * (x[0] + x[1]) ** 2)


# --------------------------------------------------------------- noise, stages and recovery


def tanh_probe_gap(b: float, p: float) -> float:
    """tanh(2 b p) - tanh(b p): what doubling the steepness changes at the probe p."""
    return float(np.tanh(2.0 * b * p) - np.tanh(b * p))


def saturation_bound(b: float, p: float) -> float:
    """2 exp(-2 b p), the paper's bound on `tanh_probe_gap`."""
    return 2.0 * math.exp(-2.0 * b * p)


def two_stage_error(eps1: float, eps2: float, lipschitz: float) -> float:
    """eps2 + L_g eps1: the error of a second stage fed by an approximate first one."""
    return eps2 + lipschitz * eps1


def row_sum_norm(left_inverse) -> float:
    """Lambda = max_j sum_i |L_ji|."""
    return float(np.max(np.sum(np.abs(np.asarray(left_inverse, dtype=float)), axis=1)))


def recovery_bound(e: float, eta: float, rank: int, size: float, lam: float) -> float:
    """e + r M Lambda (eta + e)."""
    return e + rank * size * lam * (eta + e)


def min_norm_fit(g, y) -> np.ndarray:
    """w0 = G^T alpha with G w0 = y, for a matrix G with independent rows."""
    g = np.atleast_2d(np.asarray(g, dtype=float))
    alpha = np.linalg.solve(g @ g.T, np.atleast_1d(np.asarray(y, dtype=float)))
    return g.T @ alpha


# ------------------------------------------------------------------------- resource counts


def block_gates(m: int) -> int:
    """ReLU gates of one two-ray block: two clipping hinges, m - 1 reciprocal hinges and
    two sets of 3m - 1 square hinges."""
    return 2 + (m - 1) + 2 * (3 * m - 1)


def block_mesh(blocks: int, eps: float) -> int:
    """m = 1 + ceil(sqrt(5B / (2 eps)))."""
    return 1 + math.ceil(math.sqrt(5.0 * blocks / (2.0 * eps)))


def block_error(blocks: int, m: int, eta: float) -> float:
    """B (eta + 5 / (4 m^2)): the bound for B blocks with coefficients of size at most 1."""
    return blocks * (eta + 5.0 / (4.0 * m * m))


def dimension_floor(eps: float, alpha: float) -> float:
    """1 - (eps / alpha)^2: the least K / N in the dimension count."""
    return 1.0 - (eps / alpha) ** 2
