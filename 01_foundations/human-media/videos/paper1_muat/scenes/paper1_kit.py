"""Maths and drawing helpers for the silent film of the paper
"A Meta Universal Approximation Theorem" (`05_papers/paper1_muat/main.tex`).

The film has no narration. Pacing comes from short captions: `SilentScene.cap`
shows one, and the next caption waits until the current one has been on screen
long enough to read. Every curve, weight and error on screen is computed from the
formulas of the paper by the functions in the first half of this file, and
`paper1_check.py` tests those functions against the statements of the paper.
"""
import itertools
import json
import os
import re
from functools import cache

import numpy as np
from manim import *

BG = "#0d1117"
config.background_color = BG
if os.environ.get("MUAT_TEX_CACHE"):
    os.makedirs(os.environ["MUAT_TEX_CACHE"], exist_ok=True)
    config.tex_dir = os.environ["MUAT_TEX_CACHE"]

# One meaning per colour, in every part.
C_W = BLUE_C        # the decoder's weights and the network they define
C_S = YELLOW_C      # evaluations of the subject
C_OK = GREEN_C      # what must be preserved, and what is within tolerance
C_BAD = RED_C       # error
C_DIM = GREY_B      # secondary text
C_ALT = PURPLE_B    # a second candidate
C_EDIT = ORANGE     # the request and the edited target

# Chart colours. The two series colours stay apart under colour-vision deficiency
# and keep their contrast against BG.
S_W = "#338ced"
S_B = "#d28e05"
GRID = "#232c38"


def relu(x):
    return np.maximum(0.0, x)


def T(s: str, size: float = 34, color=WHITE, **kw) -> Tex:
    return Tex(s, font_size=size, color=color, **kw)


def M(*s: str, size: float = 40, color=WHITE, **kw) -> MathTex:
    return MathTex(*s, font_size=size, color=color, **kw)


def lines(rows, size: float = 24, color=C_DIM, buff: float = 0.1, edge=ORIGIN) -> VGroup:
    """Several short lines of text stacked as one block."""
    grp = VGroup(*[T(r, size=size, color=color) for r in rows])
    return grp.arrange(DOWN, buff=buff, aligned_edge=edge)


def polyline(ax: Axes, pts, **style) -> VMobject:
    """Exact piecewise-linear curve through data points (keeps ReLU kinks sharp)."""
    m = VMobject(**style)
    m.set_points_as_corners([ax.c2p(x, y) for x, y in pts])
    return m


def axes(x_range, y_range, x_length, y_length, numbers: bool = True, places: int = 0,
         xplaces: int = 0, **kw) -> Axes:
    """Dim axes; `places` sets the decimals on the y axis, `xplaces` on the x axis."""
    def cfg(p):
        return {"decimal_number_config": {"num_decimal_places": p, "color": C_DIM}}
    base = {"color": C_DIM, "stroke_width": 2, "include_numbers": numbers,
            "font_size": 22, "tick_size": 0.06}
    return Axes(x_range=x_range, y_range=y_range, x_length=x_length, y_length=y_length,
                tips=False, axis_config=base, x_axis_config=cfg(xplaces),
                y_axis_config=cfg(places), **kw)


# ------------------------------------------------------------------ the paper's maths


def hinge_interpolant(f, r0: float, h: float, cells: int):
    """Linear interpolant of `f` on r0 + j*h, j = 0..cells, in the hinge form (1)."""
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
    """Equation (2): the weights (a, b) from the second reading and the request."""
    a = 1.0 + np.asarray(q, dtype=float)
    d = recip_spline(m)(a)
    return a, d + mul_spline(m, clip01(s2), d)


def bil_coeffs(u, v) -> np.ndarray:
    """Coefficients of L_{u,v} on (X00, X01, X10, X11)."""
    return np.array([1.0, v, u, u * v])


def bil_decoder(m: int, s2, q) -> np.ndarray:
    """Equation (3) without the last entry: the four weights shared by both rows."""
    vh = float(clip01(s2))
    return np.array([1.0, vh, q, float(mul_spline(m, q, vh))])


def bil_value(c, x, t: float) -> float:
    """(relu(c.x + t) + relu(c.x - t)) / 2 for coefficients c and matrix entries x."""
    lin = float(np.dot(c, x))
    return 0.5 * (relu(lin + t) + relu(lin - t))


@cache
def ray_worst_error(m: int, eta: float = 0.0) -> float:
    """Largest |G - F_{q,v}| on the two rays over a grid of requests, subjects, inputs
    and second-reading errors of size up to eta. Ray 1 is exact, so ray 2 decides; on
    it the difference grows with the input, so a coarse input grid ending at 1 is enough."""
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


# ----------------------------------------------------------------------------- pacing


class SilentScene(Scene):
    """A Scene paced by short captions instead of narration."""

    READ_BASE, READ_WORD, LEAD, TAIL = 1.1, 0.33, 0.7, 0.9

    def setup(self):
        super().setup()
        self._marks: list[float] = []
        self._cap: Mobject | None = None
        self._cap_until = 0.0
        self._keep: list[Mobject] = []

    def now(self) -> float:
        return float(self.renderer.time)

    def settle(self, extra: float = 0.0) -> None:
        """Hold until the caption has been readable, then note the frame for review."""
        self.wait(max(self._cap_until - self.now(), self.TAIL) + extra)
        self._marks.append(self.now() - 0.05)

    def cap(self, text: str, *anims, hold: float | None = None, run_time: float = 0.7) -> None:
        """Replace the caption; `anims` play with the change."""
        if self._cap is not None:
            self.settle()
        new = T(r"\mbox{" + text + "}", size=30)   # one line, whatever its length
        if new.width > 13.0:
            new.scale_to_fit_width(13.0)
        new.to_edge(DOWN, buff=0.42)
        out = [FadeOut(self._cap, shift=UP * 0.12)] if self._cap is not None else []
        self.play(*out, FadeIn(new, shift=UP * 0.12), *anims, run_time=run_time)
        words = len(re.sub(r"\$[^$]*\$", " x x ", text).split())
        self._cap = new
        self._cap_until = self.now() + (hold or self.READ_BASE + self.READ_WORD * words)
        self.wait(self.LEAD)

    def wipe(self, *keep: Mobject, run_time: float = 0.7) -> None:
        """Fade everything out except `keep` and the chapter mark."""
        if self._cap is not None:
            self.settle()
        stay = list(keep) + self._keep
        gone = [m for m in self.mobjects if not any(m is k for k in stay)]
        for m in gone:
            for sub in m.get_family():
                sub.clear_updaters()
        if gone:
            self.play(*[FadeOut(m) for m in gone], run_time=run_time)
        self._cap = None

    def chapter(self, number: int, title: str) -> None:
        """Chapter card that shrinks into a mark in the top left corner."""
        big = T(f"{number}\\ \\ $\\cdot$\\ \\ {title}", size=50)
        self.play(FadeIn(big, shift=UP * 0.2), run_time=0.8)
        self.wait(1.3)
        self._marks.append(self.now() - 0.05)
        self.play(big.animate.scale(0.48).to_corner(UL, buff=0.3).set_color(C_DIM),
                  run_time=0.9)
        self._keep.append(big)

    def tear_down(self):
        path = os.environ.get("MUAT_CUES")
        if path:
            with open(path, "w") as f:
                json.dump({"cues": [], "marks": self._marks}, f)
        super().tear_down()


# ---------------------------------------------------------------------------- drawing


class Rays:
    """Oblique view of the two-ray domain: ray 1 runs to the right, ray 2 comes toward
    the viewer, and function values rise straight up."""

    def __init__(self, origin, reach: float = 3.2, rise: float = 2.0,
                 depth=(-0.58, -0.34)):
        self.o = np.array(origin, dtype=float)
        self.e = {1: np.array([reach, 0.0, 0.0]),
                  2: reach * np.array([depth[0], depth[1], 0.0])}
        self.up = np.array([0.0, rise, 0.0])

    def p(self, ray: int, x: float, y: float = 0.0) -> np.ndarray:
        return self.o + x * self.e[ray] + y * self.up

    def floor(self) -> VGroup:
        """The two rays with unit ticks and names, the unit square they span and the
        value axis. Returns VGroup(ray 1, ray 2, square, value axis)."""
        out = VGroup()
        for ray, name in ((1, "x_1"), (2, "x_2")):
            line = Line(self.p(ray, 0), self.p(ray, 1.1), color=C_DIM, stroke_width=3)
            tick = Line(self.p(ray, 1, -0.04), self.p(ray, 1, 0.04), color=C_DIM,
                        stroke_width=3)
            one = M("1", size=22, color=C_DIM).next_to(self.p(ray, 1), DOWN, buff=0.14)
            lab = M(name, size=28, color=C_DIM).move_to(self.p(ray, 1.24))
            out.add(VGroup(line, tick, one, lab))
        square = Polygon(self.p(1, 0), self.p(1, 1), self.p(1, 1) + self.e[2], self.p(2, 1),
                         stroke_color=GREY_D, stroke_width=1.5, fill_color="#141a22",
                         fill_opacity=0.75).set_z_index(-3)
        top = self.o + self.up
        value = VGroup(
            Line(self.o, self.o + 1.12 * self.up, color=GREY_D, stroke_width=2),
            Line(top + LEFT * 0.07, top + RIGHT * 0.07, color=GREY_D, stroke_width=2),
            M("1", size=22, color=C_DIM).next_to(top, LEFT, buff=0.14),
        )
        out.add(square, value)
        return out

    def corners(self, ray: int, slope: float) -> list[np.ndarray]:
        """Corner points of x -> relu(slope * x - 1) along a ray, for x in [0, 1]."""
        if slope <= 1.0 + 1e-6:
            return [self.p(ray, 0), self.p(ray, 1)]
        return [self.p(ray, 0), self.p(ray, 1 / slope), self.p(ray, 1, slope - 1)]

    def fin(self, ray: int, slope: float, color=WHITE, opacity: float = 0.2,
            width: float = 5, dashed: bool = False) -> VGroup:
        """The graph of relu(slope * x - 1) over a ray, with the area under it."""
        pts = self.corners(ray, slope)
        curve = VMobject(color=color, stroke_width=width).set_points_as_corners(pts)
        if dashed:
            curve = DashedVMobject(curve, num_dashes=26)
        base = self.p(ray, 1)
        area = pts[1:] + [base, pts[1]] if len(pts) == 3 else [pts[0], base, pts[0]]
        fill = VMobject(stroke_width=0, fill_color=color,
                        fill_opacity=opacity if len(pts) == 3 else 0.0)
        fill.set_points_as_corners(area)
        return VGroup(fill, curve)

    def tip(self, ray: int, slope: float) -> np.ndarray:
        return self.p(ray, 1, max(slope - 1.0, 0.0))


class ParamSquare:
    """The unit square of subjects: first coordinate to the right, second upward."""

    def __init__(self, center, side: float = 2.4, names=("u", "v")):
        self.side = side
        self.box = Square(side_length=side, color=C_DIM, stroke_width=2,
                          fill_color="#141a22", fill_opacity=1.0).move_to(center)
        dl, dr, ul = (self.box.get_corner(c) for c in (DL, DR, UL))
        marks = VGroup(
            M("0", size=22, color=C_DIM).next_to(dl, DL, buff=0.08),
            M("1", size=22, color=C_DIM).next_to(dr, DOWN, buff=0.12),
            M("1", size=22, color=C_DIM).next_to(ul, LEFT, buff=0.12),
            M(names[0], size=28, color=C_DIM).next_to(self.box, DOWN, buff=0.14),
            M(names[1], size=28, color=C_DIM).next_to(self.box, LEFT, buff=0.16),
        )
        self.frame = VGroup(self.box, marks)

    def p(self, u: float, v: float) -> np.ndarray:
        return self.box.get_corner(DL) + np.array([u * self.side, v * self.side, 0.0])


def slider(name: str, tracker: ValueTracker, lo: float, hi: float, length: float = 2.6,
           color=WHITE, places: int = 2) -> VGroup:
    """A labelled track whose knob and readout follow `tracker`."""
    track = Line(LEFT * length / 2, RIGHT * length / 2, color=GREY_D, stroke_width=4)
    label = M(name, size=32, color=color).next_to(track, LEFT, buff=0.22)

    def at() -> np.ndarray:
        frac = (tracker.get_value() - lo) / (hi - lo)
        return track.point_from_proportion(float(np.clip(frac, 0, 1)))

    knob = always_redraw(lambda: Dot(at(), radius=0.1, color=color))
    value = DecimalNumber(tracker.get_value(), num_decimal_places=places, font_size=28,
                          color=color).next_to(track, RIGHT, buff=0.22)
    value.add_updater(lambda d: d.set_value(tracker.get_value()).next_to(track, RIGHT,
                                                                         buff=0.22))
    return VGroup(track, label, knob, value)


def live_number(fn, places: int = 4, size: float = 30, color=WHITE) -> DecimalNumber:
    """A number on screen that keeps showing `fn()`; position it with `move_to`."""
    num = DecimalNumber(fn(), num_decimal_places=places, font_size=size, color=color)
    num.add_updater(lambda d: d.set_value(fn()))
    return num


def ramp_image(values: np.ndarray, lo: float, hi: float, height: float) -> ImageMobject:
    """Picture of a field in one hue: panel colour at `lo`, bright blue at `hi`."""
    t = np.clip((values - lo) / (hi - lo), 0.0, 1.0)[::-1, :, None]
    dark = np.array([0x14, 0x1A, 0x22], dtype=float)
    bright = np.array([0x6C, 0xB4, 0xFF], dtype=float)
    img = ImageMobject((dark + (bright - dark) * t).astype(np.uint8))
    img.height = height
    return img


def wire(*points, color=C_DIM, width: float = 3) -> VGroup:
    """A wire through `points` with square corners. Returns VGroup(path, arrow head)."""
    pts = [np.array(p, dtype=float) for p in points]
    body = VMobject(color=color, stroke_width=width).set_points_as_corners(pts)
    along = normalize(pts[-1] - pts[-2])
    head = Triangle(fill_color=color, fill_opacity=1.0, stroke_width=0).scale(0.09)
    head.rotate(angle_of_vector(along) - PI / 2).move_to(pts[-1] - along * 0.07)
    return VGroup(body, head)


def cell_grid(cell: float = 1.2, stroke=C_DIM) -> VGroup:
    """Four square cells in a 2 by 2 block. Cell 2*i + j is row i, column j."""
    cells = VGroup(*[
        Square(side_length=cell, color=stroke, stroke_width=2, fill_color="#141a22",
               fill_opacity=1.0) for _ in range(4)
    ])
    for k, sq in enumerate(cells):
        i, j = divmod(k, 2)
        sq.move_to([(j - 0.5) * cell, (0.5 - i) * cell, 0.0])
    return cells


def net_icon(sizes=(2, 3, 1), width: float = 1.5, height: float = 1.1, color=C_W,
             node: float = 0.07) -> VGroup:
    """A small layered graph standing for a network. Returns VGroup(edges, nodes)."""
    layers = []
    for i, n in enumerate(sizes):
        x = -width / 2 + width * i / (len(sizes) - 1)
        ys = [0.0] if n == 1 else list(np.linspace(height / 2, -height / 2, n))
        layers.append([np.array([x, y, 0.0]) for y in ys])
    edges = VGroup(*[
        Line(a, b, color=color, stroke_width=1.5, stroke_opacity=0.55)
        for k in range(len(layers) - 1) for a in layers[k] for b in layers[k + 1]
    ])
    nodes = VGroup(*[Dot(p, radius=node, color=color) for layer in layers for p in layer])
    return VGroup(edges, nodes)


def mini_curve(fn, width: float, height: float, x_range=(0.0, 1.0), y_range=(0.0, 1.0),
               color=WHITE, stroke: float = 3, n: int = 81) -> VMobject:
    """Graph of `fn` scaled into a width by height box centred on the origin."""
    xs = np.linspace(x_range[0], x_range[1], n)
    span_x, span_y = x_range[1] - x_range[0], y_range[1] - y_range[0]
    pts = [[width * ((x - x_range[0]) / span_x - 0.5),
            height * ((float(fn(x)) - y_range[0]) / span_y - 0.5), 0.0] for x in xs]
    return VMobject(color=color, stroke_width=stroke).set_points_as_corners(pts)


def band(ax: Axes, lower, upper, x0: float, x1: float, color, opacity: float = 0.18,
         n: int = 121) -> Polygon:
    """Filled region between two functions on an Axes."""
    xs = np.linspace(x0, x1, n)
    pts = [ax.c2p(x, upper(x)) for x in xs] + [ax.c2p(x, lower(x)) for x in xs[::-1]]
    return Polygon(*pts, stroke_width=0, fill_color=color, fill_opacity=opacity)


def heat_image(values: np.ndarray, limit: float, height: float) -> ImageMobject:
    """Picture of a signed field: blue below zero, amber above, panel colour at zero.

    `values[i, j]` is drawn with row 0 at the bottom."""
    t = np.clip(values / limit, -1.0, 1.0)[::-1, :, None]
    mid = np.array([0x14, 0x1A, 0x22], dtype=float)
    neg = np.array([0x33, 0x8C, 0xED], dtype=float)
    pos = np.array([0xD2, 0x8E, 0x05], dtype=float)
    rgb = np.where(t >= 0, mid + (pos - mid) * t, mid + (neg - mid) * (-t))
    img = ImageMobject(rgb.astype(np.uint8))
    img.height = height
    return img


def boxed(mobj: Mobject, color=C_S, buff: float = 0.12, width: float = 2.5) -> VMobject:
    return SurroundingRectangle(mobj, color=color, buff=buff, stroke_width=width,
                                corner_radius=0.08)


def chip(text: str, color=GREY_D, size: float = 26, pad: float = 0.5, height: float = 0.7,
         math: bool = False) -> VGroup:
    """Short label in a rounded outline. Returns VGroup(box, label)."""
    lab = M(text, size=size) if math else T(text, size=size)
    box = RoundedRectangle(width=lab.width + pad, height=height, corner_radius=0.12,
                           stroke_color=color, stroke_width=2, fill_color="#141a22",
                           fill_opacity=1.0)
    return VGroup(box, lab.move_to(box))


def flow_arrow(a, b, color=C_DIM, **kw) -> Arrow:
    return Arrow(a, b, buff=0.1, color=color, stroke_width=3, tip_length=0.16,
                 max_tip_length_to_length_ratio=0.5, **kw)
