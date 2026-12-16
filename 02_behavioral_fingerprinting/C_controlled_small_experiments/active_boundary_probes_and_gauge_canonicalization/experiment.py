"""Two residual SwiGLU blocks with a shared context and disjoint output channels."""

from functools import lru_cache
import numpy as np
from numpy.typing import NDArray
from behavioral_fingerprinting import select_d_optimal_leverage_anchors

from protocol import FIT, GAUGES, POLICIES

Array = NDArray[np.float64]
DIM, WIDTH = 32, 16
RIDGE = 0.01


def draw(n: int, seed: int, boundary: bool = False) -> Array:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, WIDTH + DIM))
    if boundary:
        x[:, :WIDTH] = rng.uniform(-0.5, 0.5, (n, WIDTH))
    return x


def teacher(seed: int) -> Array:
    rng = np.random.default_rng(seed)
    spectrum = (1 + np.arange(DIM)) ** -0.65
    return np.asarray(
        rng.standard_normal((WIDTH, DIM)) * spectrum / np.linalg.norm(spectrum)
    )


def scales(seed: int, gauge: str) -> Array:
    if gauge == "combined":
        a = np.exp(
            np.random.default_rng(seed + 30000).uniform(-np.log(4), np.log(4), WIDTH)
        )
        a[:2] = [0.25, 4.0]
        return a
    return np.full(
        WIDTH, dict(zip(GAUGES[:4], [1.0, 1.0, 0.25, 4.0], strict=True))[gauge]
    )


def gate(t: Array, a: Array) -> Array:
    return np.asarray(t / (1 + np.exp(-t * a)))


def design(x: Array, a: Array) -> Array:
    return gate(x[:, :WIDTH], a)[:, :, None] * x[:, None, WIDTH:]


def observe(
    x: Array, u: Array, a: Array, seed: int, compact: bool = True
) -> tuple[Array, Array]:
    rng = np.random.default_rng(40000 + seed)
    state = np.zeros((len(x), WIDTH))
    norms = np.empty(WIDTH)
    for start in (0, WIDTH // 2):
        ids = np.arange(start, start + WIDTH // 2)
        q = np.eye(DIM)
        if compact:
            rng.shuffle(ids)
            q = np.linalg.qr(rng.normal(size=(DIM, DIM)))[0]
        w_gate = np.eye(WIDTH)[:, ids] * a[ids]
        down = np.eye(WIDTH)[ids] / a[ids, None]
        up = (x[:, WIDTH:] @ q) @ (q.T @ u[ids].T)
        z = x[:, :WIDTH] @ w_gate
        state += (gate(z, np.ones(len(ids))) * up) @ down
        norms[ids] = np.sqrt(
            np.linalg.norm(w_gate, axis=0) / np.linalg.norm(down, axis=1)
        )
    return state, norms


def acquire() -> Array:
    """Fit-only readout features for the two-of-eight and determinant policies."""
    pool = draw(2048, 701)
    # A common context prefix for each group of eight alternative continuations.
    pool[:, :4] = np.repeat(pool[::8, :4], 8, axis=0)
    u = np.stack([teacher(i) for i in FIT])
    responses = gate(pool[:, :WIDTH], np.ones(WIDTH))[:, None, :] * (
        pool[:, WIDTH:] @ u.reshape(-1, DIM).T
    ).reshape(len(pool), len(FIT), WIDTH)
    phi = (responses - responses.mean(1, keepdims=True)).reshape(
        len(pool), -1
    ) / np.sqrt(len(FIT))
    return np.column_stack((pool, phi))


@lru_cache(maxsize=1)
def selection() -> tuple[list[int], list[int]]:
    features = acquire()[:, WIDTH + DIM :]
    # Center at the prefix with zero value input, whose response is zero.
    variance = np.sum(features**2, axis=1).reshape(-1, 8)
    greedy = (
        np.argsort(-variance, axis=1)[:, :2] + 8 * np.arange(256)[:, None]
    ).ravel()
    first = select_d_optimal_leverage_anchors(features, 256, RIDGE)
    remaining = np.delete(np.arange(len(features)), first)
    gram = features[first].T @ features[first] + RIDGE * np.eye(features.shape[1])
    conditional = np.linalg.solve(np.linalg.cholesky(gram), features[remaining].T).T
    second = select_d_optimal_leverage_anchors(conditional, 256, 1.0)
    return greedy.tolist(), first + remaining[second].tolist()


def panels(bank: Array) -> dict[str, Array]:
    greedy, order = selection()
    pool = bank[:, : WIDTH + DIM]
    diverse = pool[order]
    hybrid = diverse.copy()
    # Six diverse queries plus a symmetric pair per eight. The response at zero is known.
    hybrid[6::8, :WIDTH] = 0.125 * np.sign(hybrid[6::8, :WIDTH])
    hybrid[7::8] = hybrid[6::8]
    hybrid[7::8, :WIDTH] *= -1
    return dict(
        zip(POLICIES, (draw(512, 702), pool[greedy], diverse, hybrid), strict=True)
    )


def decode(x: Array, y: Array, a: Array, ridge: float = 0.02) -> Array:
    z = design(x, a).transpose(1, 0, 2)
    gram = z.transpose(0, 2, 1) @ z
    rhs = z.transpose(0, 2, 1) @ y.T[:, :, None]
    return np.linalg.solve(gram + ridge * np.eye(DIM), rhs)[:, :, 0]


def estimate(x: Array, y: Array) -> Array:
    """Profile the normalized second derivative or measure it by symmetric differences."""
    pos, neg = x[6::8], x[7::8]
    if np.array_equal(pos[:, WIDTH:], neg[:, WIDTH:]) and np.array_equal(
        pos[:, :WIDTH], -neg[:, :WIDTH]
    ):
        # The odd difference is h times the positive asymptotic slope.
        plus, minus = y[6::8], y[7::8]
        ratio = (plus + minus) / (plus - minus)
        return np.median(
            2 * np.arctanh(np.clip(ratio, -0.999, 0.999)) / pos[:, :WIDTH], axis=0
        )
    # Profile y = t sigmoid(2 c t) (v.u) for c = f''(0) / f'(+infinity).
    grid = np.geomspace(0.125, 2.0, 17)
    residuals = []
    for c in grid:
        a = np.full(WIDTH, 2 * c)
        fit = decode(x, y, a, 1e-9)
        residuals.append(np.sum(((design(x, a) * fit).sum(-1) - y) ** 2, axis=0))
    a = 2 * grid[np.argmin(residuals, axis=0)]
    # Project the scale derivative off the nuisance linear coefficients.
    t = x[:, :WIDTH]
    for _ in range(4):
        fit = decode(x, y, a, 1e-12)
        pred = gate(t, a) * (x[:, WIDTH:] @ fit.T)
        derivative = pred * (t - gate(t, a))
        residual = derivative - gate(t, a) * (
            x[:, WIDTH:] @ decode(x, derivative, a, 1e-12).T
        )
        a = np.clip(
            a + np.sum(residual * (y - pred), axis=0) / np.sum(residual**2, axis=0),
            0.25,
            4.0,
        )
    return np.asarray(a)
