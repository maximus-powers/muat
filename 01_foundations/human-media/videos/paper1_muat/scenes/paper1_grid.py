"""The opening grid of the film: Figure 1 of the paper, one cell at a time.

The upper row holds exact statements of category theory and the lower row their
counterparts for neural networks. The left column is about functions: a morphism of
sets above, a network that approximates a continuous function below. The right column
is about external probes, and each of its cells is a square with four corners. Along
the top a map goes straight from a thing to its target. The detour goes down to what
the probes read, across to what is made of the reading, and back up to the target.
Above, the Yoneda lemma closes the square exactly. Below, the paper's two-probe
construction closes it within a tolerance, from two evaluations and a request. The
corners of the two squares stand at the same places. An object or a map is a plain
box, a network is a blue box that holds a small layered graph, and whatever is read
through probes is yellow. Every shape carries the symbol of the paper, and the words
beside it are plain English.
"""
from dataclasses import dataclass

from paper1_kit import *

COL_X, COL_W = (-4.1, 2.425), (3.9, 8.65)        # centres and widths of the two columns
ROW_Y, CELL_H = (1.35, -2.2), 3.1                # centres of the two rows
FLOW_DY = -0.3                                   # the arrow of a left cell, below its middle
# The corners of a square of the right column: two columns, and two rows that are
# measured down from the top of the cell.
CORNER_X, CORNER_DY = (-0.3, 4.0), (1.25, 2.37)
# Where the corners go once the lower right cell has been opened up into one row.
STAGE_X = {"obj": -5.45, "view": -2.5, "mid": 0.35, "out": 5.45}
COLUMNS = (("functions", "turn inputs into outputs"),
           ("external probes, two routes",
            "detour through the probes along the bottom, then close back up"))
ROWS = (("category theory", "exact math rules", WHITE),
        ("neural networks", "learned approximations", C_W))
ANALOGY = ("approximate $f$", "finite-probe analogue")
HEADS = {
    (0, 0): ("a function", r"a morphism in $\mathbf{Set}$"),
    (1, 0): ("universal approximation theorem", "Cybenko 1989; Hornik et al.\\ 1989"),
    (0, 1): ("Yoneda lemma", "Yoneda 1954"),
    (1, 1): ("two-probe construction", "Theorem 2 of the paper"),
}
# What the direct map of each square is, at the upper right of its cell.
MAPS = (r"F:\mathcal{C}^{\mathrm{op}}\to\mathbf{Set}", r"T:\mathcal{F}\to\mathcal{F}")
# Left column: the two ends of the arrow, and what is written under each shape.
ARROWS = (("X", "Y", ("inputs", r"rule $x\mapsto f(x)$", "outputs")),
          ("I^d", r"\mathbb{R}", ("inputs", r"net $R(\theta)\approx f$", "output")))
# Right column: the probes, then the words of a square by place.
FANS = ((3, "all probes", r"g:P\to A"), (2, "two probes", r"p_1,\ p_2"))
WORDS = (
    {"obj": "object", "out": "value at $A$", "top": r"$A\mapsto F(A)$", "down": "probe views",
     "across": "maps from probes to $F$", "sign": r"\sim",
     "up": "1-to-1 match", "mid": ""},
    {"obj": "net $f$", "out": "net $T(f)$", "top": "target map $T$",
     "down": "probe activations", "across": "probe readout $(f(p_1),f(p_2))$",
     "sign": r"\approx",
     "up": r"within $\varepsilon$", "mid": "fixed meta-net $H_m$"},
)


def tint(color, amount: float = 0.12) -> ManimColor:
    return interpolate_color(ManimColor(PANEL), ManimColor(color), amount)


def exact(tex: str = "", width: float = 0.9, height: float = 0.66, size: float = 26) -> VGroup:
    """An object or a map of exact mathematics. Returns VGroup(box, symbol)."""
    box = RoundedRectangle(width=width, height=height, corner_radius=0.09, stroke_width=2.5,
                           stroke_color=GREY_A, fill_color=tint(WHITE), fill_opacity=1.0)
    symbol = M(tex, size=size) if tex else VGroup()
    if tex and symbol.width > width - 0.24:
        symbol.scale_to_fit_width(width - 0.24)
    return VGroup(box, symbol)


def network(sizes=(2, 3, 2), width: float = 0.9, height: float = 0.66, dashed: bool = False,
            stroke: float = 2.5) -> VGroup:
    """A network, drawn schematically. Returns VGroup(box, layered graph). A dashed
    border marks a network that is never opened."""
    box = RoundedRectangle(width=width, height=height, corner_radius=0.09, stroke_width=stroke,
                           stroke_color=C_W, fill_color=tint(C_W), fill_opacity=1.0)
    if dashed:
        edge = DashedVMobject(box.copy().set_fill(opacity=0.0), num_dashes=26)
        box = VGroup(box.set_stroke(width=0.0), edge)
    graph = net_icon(sizes, width=0.52 + 0.33 * (width - 0.9), height=0.56 * height,
                     color=C_W, node=0.04)
    return VGroup(box, graph)


def space(tex: str) -> VGroup:
    """A set of inputs or of outputs. Returns VGroup(circle, symbol)."""
    ring = Circle(radius=0.3, stroke_color=GREY_B, stroke_width=2.5, fill_color=tint(WHITE, 0.05),
                  fill_opacity=1.0)
    symbol = M(tex, size=26)
    if symbol.width > 0.4:
        symbol.scale_to_fit_width(0.4)
    return VGroup(ring, symbol)


def view(tex: str = "", width: float = 1.3) -> VGroup:
    """What the probes read. Returns VGroup(capsule, symbol)."""
    pill = RoundedRectangle(width=width, height=0.56, corner_radius=0.28, stroke_width=2.5,
                            stroke_color=C_S, fill_color=tint(C_S), fill_opacity=1.0)
    return VGroup(pill, M(tex, size=24) if tex else VGroup())


def link(start, end, color=C_DIM) -> Arrow:
    """A short arrow between two points. It keeps its head however short it is."""
    return Arrow(start, end, buff=0.04, color=color, stroke_width=2.5, tip_length=0.12,
                 max_tip_length_to_length_ratio=0.55, max_stroke_width_to_length_ratio=25)


def between(a: Mobject, b: Mobject, color=C_DIM) -> Arrow:
    """An arrow from the right edge of one shape to the left edge of the next."""
    y = a.get_center()[1]
    return link([a.get_right()[0], y, 0], [b.get_left()[0], y, 0], color)


def dashed_link(start, end, color=C_DIM) -> VGroup:
    """A dashed arrow: a map that is named and not carried out. Returns VGroup(shaft,
    head)."""
    start, end = np.array(start, dtype=float), np.array(end, dtype=float)
    unit = (end - start) / np.linalg.norm(end - start)
    shaft = DashedLine(start + 0.06 * unit, end - 0.2 * unit, dash_length=0.09, color=color,
                       stroke_width=2.5)
    return VGroup(shaft, link(end - 0.26 * unit, end - 0.02 * unit, color))


def bar(arrow: Arrow, across: bool = False) -> Line:
    """The bar at the tail of an arrow that reads "is sent to". `across` is for an
    arrow that points down."""
    tick = Line(LEFT * 0.08, RIGHT * 0.08) if across else Line(UP * 0.08, DOWN * 0.08)
    return tick.set_stroke(arrow.get_color(), 2.5).move_to(arrow.get_start())


@dataclass
class Arrowed:
    """A function drawn as one arrow: a set of inputs, the map, a set of outputs."""

    source: VGroup
    box: VGroup
    target: VGroup
    stem: Line                    # from the inputs to the map, without a head
    tip: Arrow                    # from the map to the outputs
    words: VGroup                 # one under the inputs, the map and the outputs

    def parts(self) -> list[Mobject]:
        return [self.source, self.box, self.target, self.stem, self.tip, self.words]

    def morph(self, other: "Arrowed") -> list[Animation]:
        return [ReplacementTransform(a, b) for a, b in zip(self.parts(), other.parts())]


@dataclass
class Probed:
    """A thing seen through probes, as a square. `obj` and `out` are the upper
    corners, `view` and `mid` the lower ones. `down`, `across` and `up` are the detour
    through the probes. In the grid `top` is the direct map, `bars` are the marks that
    turn an arrow into "is sent to", `fan` is the probes and `words` the text by place.
    The opened row has none of these."""

    obj: VGroup
    out: VGroup
    view: VGroup
    mid: VGroup
    down: Arrow
    across: Arrow
    up: Arrow
    top: VGroup | None = None
    bars: VGroup | None = None
    fan: VGroup | None = None
    words: dict[str, Mobject] | None = None

    def shapes(self) -> list[Mobject]:
        """What is carried over when the square is opened up into one row."""
        return [self.obj, self.out, self.view, self.mid, self.down, self.across, self.up]

    def morph(self, other: "Probed") -> list[Animation]:
        return [ReplacementTransform(a, b) for a, b in zip(self.shapes(), other.shapes())]


def spot(row: int, col: int) -> np.ndarray:
    """Centre of a cell of the grid."""
    return np.array([COL_X[col], ROW_Y[row], 0.0])


def function_cell(row: int, x: float = COL_X[0], y: float | None = None) -> Arrowed:
    """The flow of the left column in `row`, centred on `x`."""
    y = ROW_Y[row] + FLOW_DY if y is None else y
    start, end, names = ARROWS[row]
    box = (network((2, 3, 1)) if row else exact("f")).move_to([x, y, 0])
    source, target = space(start).move_to([x - 1.3, y, 0]), space(end).move_to([x + 1.3, y, 0])
    stem = Line(source.get_right(), box.get_left(), color=C_DIM, stroke_width=2.5)
    words = VGroup(*[T(name, size=19, color=C_DIM).move_to([shape.get_center()[0], y - 0.64, 0])
                     for name, shape in zip(names, (source, box, target))])
    return Arrowed(source, box, target, stem, between(box, target), words)


def corners(row: int, scale: float = 1.0) -> tuple[VGroup, VGroup, VGroup, VGroup]:
    """The four shapes of a square of the right column: the thing, its target, what
    the probes read and what is made of the reading."""
    if row:
        made = network((3, 4, 3), width=1.3, height=0.76, stroke=3.5)
        shapes = (network((2, 3, 1), dashed=True), network((2, 3, 1)), view("S(f)"), made)
    else:
        natural = exact(r"\mathrm{Nat}(yA,F)", width=1.75, size=22)
        shapes = (exact("A"), exact("F(A)", width=1.2), view("yA"), natural)
    return tuple(shape.scale(scale) for shape in shapes)


def probe_cell(row: int) -> Probed:
    """The square of the right column in `row`."""
    top_edge = ROW_Y[row] + CELL_H / 2
    (x1, x2), (y1, y2) = CORNER_X, (top_edge - CORNER_DY[0], top_edge - CORNER_DY[1])
    obj, out, seen, mid = corners(row)
    for shape, place in zip((obj, out, seen, mid), ((x1, y1), (x2, y1), (x1, y2), (x2, y2))):
        shape.move_to([*place, 0])
    ink = C_W if row else C_DIM
    down = link(obj.get_bottom(), seen.get_top(), C_S)
    across, up = between(seen, mid, ink), link(mid.get_top(), out.get_bottom(), ink)
    top = dashed_link(obj.get_right(), out.get_left(), ink)
    count, name, symbol = FANS[row]
    tip_x, rise = obj.get_left()[0], 0.26
    fan = VGroup(*[link([tip_x - 0.9, y1 + dy, 0], [tip_x, y1 + 0.45 * dy, 0], C_S)
                   for dy in np.linspace(rise, -rise, count)])
    text = WORDS[row]

    def word(key: str, color=C_DIM) -> Tex:
        return T(text[key], size=19, color=color)

    sign = M(text["sign"], size=30, color=ink)
    closing = VGroup(sign, word("up")).arrange(RIGHT, buff=0.14).next_to(up, RIGHT, buff=0.14)
    words = {
        "fan": VGroup(T(name, size=19, color=C_S).move_to([tip_x - 0.56, y1 + 0.55, 0]),
                      M(symbol, size=20, color=C_DIM).move_to([tip_x - 0.56, y1 - 0.55, 0])),
        "obj": word("obj").next_to(obj, UP, buff=0.12),
        "out": word("out").next_to(out, UP, buff=0.12),
        "top": word("top", WHITE).next_to(top, UP, buff=0.1),
        "down": word("down", C_S).next_to(down, RIGHT, buff=0.14),
        "across": word("across").next_to(across, DOWN, buff=0.1),
        "up": closing,
    }
    if text["mid"]:
        words["mid"] = word("mid").next_to(mid, DOWN, buff=0.1)
    if row:
        # The request enters the meta-net from the right, as in the paper's figure.
        ask = link(mid.get_right() + RIGHT * 0.8, mid.get_right(), C_EDIT)
        name = VGroup(M("q", size=24, color=C_EDIT), T("request", size=19, color=C_DIM))
        words["ask"] = VGroup(ask, name.arrange(RIGHT, buff=0.12).next_to(ask, RIGHT, buff=0.1))
    bars = None if row else VGroup(bar(down, across=True), bar(across))
    return Probed(obj, out, seen, mid, down, across, up, top, bars, fan, words)


def opened_row(y: float, scale: float = 1.5) -> Probed:
    """The lower right square laid out as one row: subject, readings, decoder, new
    network. Its shapes take over from the shapes of the square."""
    obj, out, seen, mid = corners(1, scale)
    for shape, key in zip((obj, out, seen, mid), ("obj", "out", "view", "mid")):
        shape.move_to([STAGE_X[key], y, 0])
    return Probed(obj, out, seen, mid, between(obj, seen, C_S), between(seen, mid, C_W),
                  between(mid, out, C_W))


def cell_frame(row: int, col: int, color=GREY_D, stroke: float = 1.5) -> VMobject:
    frame = card(COL_W[col], CELL_H, color=color, stroke=stroke)
    return frame.move_to(spot(row, col)).set_z_index(-1)


def gap_frame(row: int = 1, col: int = 1) -> VMobject:
    """The cell that is still open, as a dashed outline."""
    edge = RoundedRectangle(width=COL_W[col], height=CELL_H, corner_radius=0.14,
                            stroke_color=C_S, stroke_width=2.5)
    return DashedVMobject(edge, num_dashes=72).move_to(spot(row, col))


def heading(row: int, col: int, color=WHITE) -> VGroup:
    """Title and credit of a cell at its upper left: on two lines in the narrow
    column, side by side in the wide one."""
    corner = spot(row, col) + np.array([-COL_W[col] / 2 + 0.25, CELL_H / 2, 0.0])
    title, credit = HEADS[row, col]
    out = VGroup(T(title, size=22, color=color), T(credit, size=17, color=GREY_C))
    if col:
        out.arrange(RIGHT, buff=0.3, aligned_edge=DOWN)
        return out.move_to(corner + DOWN * 0.32, aligned_edge=LEFT)
    for line, drop in zip(out, (0.3, 0.6)):
        if line.width > COL_W[col] - 0.5:
            line.scale_to_fit_width(COL_W[col] - 0.5)
        line.move_to(corner + DOWN * drop, aligned_edge=LEFT)
    return out


def corner_note(row: int, col: int = 1) -> MathTex:
    """The type of the direct map, at the upper right of a cell of the right column."""
    corner = spot(row, col) + np.array([COL_W[col] / 2 - 0.25, CELL_H / 2 - 0.32, 0.0])
    return M(MAPS[row], size=22, color=C_DIM).move_to(corner, aligned_edge=RIGHT)


def axis_labels() -> tuple[VGroup, VGroup]:
    """The names of the two columns and of the two rows."""
    top = ROW_Y[0] + CELL_H / 2 + 0.25
    cols = VGroup(*[VGroup(T(name, size=23), T(what, size=19, color=C_DIM))
                    .arrange(RIGHT, buff=0.3, aligned_edge=DOWN).move_to([COL_X[c], top, 0])
                    for c, (name, what) in enumerate(COLUMNS)])
    rows = VGroup(*[VGroup(T(name, size=20, color=color), T(what, size=17, color=C_DIM))
                    .arrange(DOWN, buff=0.07).rotate(PI / 2)
                    .move_to([COL_X[0] - COL_W[0] / 2 - 0.42, ROW_Y[r], 0])
                    for r, (name, what, color) in enumerate(ROWS)])
    return cols, rows


def analogy(col: int) -> VGroup:
    """The arrow from the upper cell of a column to the lower one, and what it means."""
    gap_top, gap_bottom = ROW_Y[0] - CELL_H / 2, ROW_Y[1] + CELL_H / 2
    arrow = Arrow(UP * 0.19, DOWN * 0.19, buff=0, color=C_W, stroke_width=3, tip_length=0.14,
                  max_tip_length_to_length_ratio=0.6, max_stroke_width_to_length_ratio=25)
    out = VGroup(arrow, T(ANALOGY[col], size=19, color=C_W)).arrange(RIGHT, buff=0.16)
    return out.move_to([COL_X[col], (gap_top + gap_bottom) / 2, 0])


def mark(kind: str) -> VGroup:
    """A shape of the grid in small, to stand beside a word: "net" or "probe"."""
    return network().scale(0.5) if kind == "net" else view(width=0.9).scale(0.55)
