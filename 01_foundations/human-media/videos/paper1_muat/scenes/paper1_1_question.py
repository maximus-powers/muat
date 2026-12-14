"""Section 1: from observations to weights.

Source: the section "From Observations to Weights" and Figure 1 of the paper. The
opening builds the grid of Figure 1 one cell at a time (`paper1_grid.py`). The upper
row is category theory and the lower row is neural networks. The left column is a
function and the network that approximates it. The right column is the Yoneda lemma
and, below it, the two-probe construction of Theorem 2. Both cells of the right column
are squares: a direct map along the top, and a detour through the probes that comes
back to the same corner. In the paper's cell the detour is two evaluations of a
subject, a request and one fixed decoder, and it closes within a tolerance. That last
cell is then opened up into the picture of a subject network, a decoder and a new
network: the encoder-decoder hypernetwork of the paper, with the fixed probes as the
encoder, and a functional autoencoder for the identity request. The classical recipe
(a target function, then weights, then every input) is set next to the same recipe one
level up, and the five views of the paper's table close the part. The network cards
are schematic.
"""
from paper1_grid import *
from paper1_kit import *

PROBES = (0.3, 0.8)                              # two evaluations, as in the theorem
Y_STAGE = -0.55                                  # the row of the opened lower right cell
# The table of views in the paper: the view, its question, and where it is answered.
VIEWS = (
    ("category theory", "which maps do restricted probes tell apart?", "2.1"),
    ("inverse conditioning", "how much ambiguity is left at fixed readings?", "2.2"),
    ("approximation theory", "when does one decoder suffice?", "3"),
    ("weight selection", "can the weights be chosen in a prescribed receiver?", "4.1"),
    ("information and dimension", "how many bits, features and gates are needed?", "4.4"),
)


def target(x):
    return 0.55 + 0.25 * np.sin(5.5 * x - 0.8) + 0.11 * np.sin(12.5 * x + 0.4)


@cache
def sigmoid_fit(n: int):
    """Least-squares output weights for n logistic units with fixed inner weights.

    Returns the fitted function and its largest error on a grid of 401 inputs."""
    xs = np.linspace(0, 1, 401)
    centers = (np.arange(n) + 0.5) / n
    steep = 3.0 * n + 3.0

    def feats(x):
        x = np.asarray(x, dtype=float)[..., None]
        ridge = 1 / (1 + np.exp(-steep * (x - centers)))
        return np.concatenate([ridge, np.ones_like(x)], axis=-1)

    coef = np.linalg.lstsq(feats(xs), target(xs), rcond=None)[0]

    def fit(x):
        return feats(x) @ coef

    return fit, float(np.max(np.abs(fit(xs) - target(xs))))


def kinked(k1: float, k2: float):
    """A schematic subject: flat, then rising, then bending over."""
    return lambda x: 0.15 + k1 * relu(x - 0.25) - k2 * relu(x - 0.65)


def inputs_icon(width: float = 1.5, height: float = 0.8, color=C_W) -> VGroup:
    """A curve evaluated at many inputs."""
    fit = sigmoid_fit(12)[0]
    curve = mini_curve(fit, width, height, y_range=(0, 1.1), color=color, stroke=3)
    floor = -height / 2 - 0.12
    stems = VGroup()
    for x in np.linspace(0.06, 0.94, 7):
        top = np.array([width * (x - 0.5), height * (float(fit(x)) / 1.1 - 0.5), 0.0])
        stems.add(Line([top[0], floor, 0], top, color=C_DIM, stroke_width=1.5),
                  Dot(top, radius=0.045, color=color))
    base = Line([-width / 2, floor, 0], [width / 2, floor, 0], color=C_DIM, stroke_width=2)
    return VGroup(base, stems, curve)


def stage(icon: Mobject, label: str, x: float, y: float, size: float = 24,
          kind: str = "") -> VGroup:
    """An icon with its name underneath, centred on column x. With `kind` the small
    network or probe shape of the opening grid stands in front of the name. Returns
    VGroup(icon, name) or VGroup(icon, name, shape)."""
    icon.move_to([x, y + 0.3, 0])
    name = T(label, size=size, color=C_DIM)
    if not kind:
        return VGroup(icon, name.move_to([x, y - 0.62, 0]))
    tag = VGroup(mark(kind), name).arrange(RIGHT, buff=0.14).move_to([x, y - 0.62, 0])
    return VGroup(icon, tag[1], tag[0])


def chain(stages: VGroup, y: float) -> VGroup:
    """Arrows joining the icons of neighbouring stages."""
    return VGroup(*[
        flow_arrow([a[0].get_right()[0] + 0.1, y + 0.3, 0], [b[0].get_left()[0] - 0.1, y + 0.3, 0])
        for a, b in itertools.pairwise(stages)
    ])


def recipe_row(xs=(-4.2, 0.0, 4.2), y: float = 0.0) -> VGroup:
    """The classical recipe: target function, weights, every input."""
    goal = mini_curve(target, 1.5, 0.8, y_range=(0, 1.1), stroke=3)
    cells = weight_cells((0.85, 0.3, 0.6, 0.15, 0.7, 0.45, 0.9, 0.25, 0.55, 0.35), cols=5)
    stages = VGroup(stage(goal, "target function", xs[0], y),
                    stage(cells, "weights", xs[1], y, kind="net"),
                    stage(inputs_icon(), "every input", xs[2], y))
    return VGroup(stages, chain(stages, y))


class Main(NarratedScene):
    section = "1"

    def construct(self):
        self.grid()
        self.one_level_up()
        self.two_rows()
        self.capabilities()
        self.views()

    # ------------------------------------------------------ Figure 1, cell by cell
    def grid(self):
        cells = [(0, 0), (1, 0), (0, 1), (1, 1)]
        frames = {c: cell_frame(*c) for c in cells[:3]}
        gap = gap_frame()
        cols, rows = axis_labels()
        head = {c: heading(*c) for c in cells[:3]}
        head[1, 1] = heading(1, 1, color=C_W)
        tl, bl, tr, br = function_cell(0), function_cell(1), probe_cell(0), probe_cell(1)
        down = [analogy(0), analogy(1)]
        maps = [corner_note(0), corner_note(1)]
        ask = T("?", size=72, color=C_S).move_to(spot(1, 1))

        def light(cell, color=WHITE):
            return frames[cell].animate.set_stroke(color, 3)

        def dim(cell):
            return frames[cell].animate.set_stroke(GREY_D, 1.5)

        def drop(source, shape):
            """Bring in a shape as a copy of the one that stands above it, or beside it."""
            return FadeTransform(source.copy(), shape)

        def pulse(shape, factor=1.2):
            return shape.animate(rate_func=there_and_back).scale(factor)

        def thing(sq, source=None, run_time=0.9):
            """The upper left corner of a square: the thing that is studied."""
            enter = drop(source, sq.obj) if source is not None else FadeIn(sq.obj, scale=0.7)
            self.play(enter, FadeIn(sq.words["obj"]), run_time=run_time)

        def probes(sq, run_time=1.0):
            self.play(LaggedStart(*[GrowArrow(a) for a in sq.fan], lag_ratio=0.3),
                      FadeIn(sq.words["fan"]), run_time=run_time)

        def reading(sq, source=None, run_time=0.9):
            """Down the left side: what the probes read."""
            enter = drop(source, sq.view) if source is not None else FadeIn(sq.view, scale=0.7)
            bars = [FadeIn(sq.bars[0])] if sq.bars else []
            self.play(GrowArrow(sq.down), enter, FadeIn(sq.words["down"]), *bars,
                      run_time=run_time)

        def direct(sq, source=None, run_time=1.0):
            """Along the top: the map that goes straight to the target."""
            enter = drop(source, sq.out) if source is not None else FadeIn(sq.out, scale=0.7)
            self.play(Create(sq.top[0]), GrowArrow(sq.top[1]), enter, FadeIn(sq.words["top"]),
                      FadeIn(sq.words["out"]), run_time=run_time)

        def detour(sq, source=None, run_time=1.0):
            """Along the bottom: what is made of the reading."""
            enter = drop(source, sq.mid) if source is not None else FadeIn(sq.mid, scale=0.7)
            extra = [FadeIn(sq.bars[1])] if sq.bars else []
            if "mid" in sq.words:
                extra.append(FadeIn(sq.words["mid"]))
            if "ask" in sq.words:
                extra.append(FadeIn(sq.words["ask"]))
            self.play(GrowArrow(sq.across), enter, FadeIn(sq.words["across"]), *extra,
                      run_time=run_time)

        def close(sq, run_time=0.9):
            """Back up the right side: the detour arrives at the target."""
            self.play(GrowArrow(sq.up), FadeIn(sq.words["up"]), run_time=run_time)
            self.play(pulse(sq.out, 1.25), pulse(sq.words["up"][0], 1.6), run_time=0.9)

        big_uat = T("the universal approximation theorem", size=40).move_to([-2.6, -1.3, 0])
        big_yon = T("the Yoneda lemma", size=40).move_to([3.0, 1.2, 0])
        with self.voice(
            "You've probably heard of the universal approximation theorem, proved by "
            "Cybenko and Hornik back in 1989. And you may also have heard of the Yoneda "
            "lemma from category theory. Normally they live in completely different "
            "worlds, but if you place them on the same grid, one corner is left empty. "
            "Filling in that corner is what this video is all about."
        ) as v:
            self.play(FadeIn(big_uat, shift=UP * 0.2), run_time=0.9)
            v.until("you may also")
            self.play(FadeIn(big_yon, shift=UP * 0.2), run_time=0.9)
            v.until("but if you place")
            self.play(LaggedStart(*[FadeIn(frames[c]) for c in cells[:3]], lag_ratio=0.15),
                      FadeIn(cols), FadeIn(rows),
                      Transform(big_uat, head[1, 0][0]), Transform(big_yon, head[0, 1][0]),
                      run_time=1.6)
            v.until("one corner is left")
            self.play(Create(gap), FadeIn(ask, scale=1.4), run_time=0.9)
            self.open_header()
        self.beat("Figure 1: functions and external probes")

        with self.voice(
            "Let's start in the top left with the simplest idea in all of mathematics: a "
            "function. In category theory, a function between sets is just an arrow, and "
            "it's completely defined by the rule that sends each input to its output."
        ) as v:
            self.play(light((0, 0)), FadeIn(head[0, 0]), run_time=0.7)
            v.until("In category theory, a function")
            self.play(FadeIn(tl.box, scale=0.7), run_time=0.7)
            v.until("just an arrow")
            self.play(FadeIn(tl.source, scale=0.7), Create(tl.stem), FadeIn(tl.words[0]),
                      run_time=0.6)
            self.play(GrowArrow(tl.tip), FadeIn(tl.target, scale=0.7), FadeIn(tl.words[2]),
                      run_time=0.6)
            v.until("the rule that sends")
            self.play(Write(tl.words[1]), run_time=0.9)

        with self.voice(
            "Now step down a row, from exact mathematics to neural networks. A neural "
            "network is just a function built out of many tunable numbers called weights. "
            "The classical universal approximation theorem tells us that a network like "
            "this can stand in for that arrow. Pick any continuous function on the unit "
            "cube and any error tolerance you like, and a single hidden layer made wide "
            "enough with the right weights will stay within that tolerance everywhere."
        ) as v:
            self.play(dim((0, 0)), light((1, 0)), FadeIn(head[1, 0][1]), FadeIn(down[0]),
                      run_time=0.8)
            v.until("A neural network is just")
            self.play(drop(tl.source, bl.source), drop(tl.target, bl.target),
                      drop(tl.stem, bl.stem), drop(tl.tip, bl.tip),
                      FadeIn(bl.words[0]), FadeIn(bl.words[2]), run_time=0.9)
            self.play(drop(tl.box, bl.box), run_time=1.0)
            v.until("theorem tells us")
            self.play(pulse(bl.box), run_time=1.0)
            v.until("with the right weights")
            self.play(Write(bl.words[1]), run_time=0.9)

        with self.voice(
            "Now hop back to the top row and move one column to the right. On the left, "
            "the function itself was the arrow. Here, the object we care about sits still "
            "while arrows flow into it from the outside. That's the Yoneda lemma, from "
            "1954. Imagine you never open the object up; instead, you treat every incoming "
            "arrow as a probe, and collect everything those probes can see. Now pick any "
            "property defined on objects. You can look it up directly along the top, or "
            "take the detour along the bottom using only what the probes revealed. "
            "Yoneda's lemma says those two paths match one to one, so the square closes. "
            "And any two objects that look identical to every probe must be isomorphic, "
            "meaning interchangeable for every mathematical purpose."
        ) as v:
            self.play(dim((1, 0)), light((0, 1)), FadeIn(head[0, 1][1]), run_time=0.8)
            v.until("the function itself")
            self.play(pulse(tl.box, 1.25), run_time=0.9)
            v.until("the object we care")
            thing(tr)
            v.until("while arrows flow")
            probes(tr)
            v.until("every incoming arrow")
            self.play(*[pulse(a, 1.15) for a in tr.fan], run_time=0.8)
            v.until("collect everything")
            reading(tr)
            v.until("Now pick any property")
            direct(tr)
            self.play(FadeIn(maps[0]), run_time=0.5)
            v.until("take the detour")
            detour(tr)
            v.until("match one to one")
            close(tr)
            v.until("look identical")
            self.play(pulse(tr.view, 1.15), pulse(tr.obj, 1.15), run_time=1.0)

        with self.voice(
            "That brings us to the missing corner in the bottom right: the same square "
            "for neural networks, with finitely many probes instead of all of them. The "
            "paper proves it for whole compact families of functions, and the figure shows "
            "its most concrete case, where every network in a small family is determined "
            "by just two numbers. Send in two probe inputs, and the network's activations "
            "hand you those two numbers directly, without ever peeking at its weights. Now "
            "fix a target map that sends each network in the family to another one, "
            "chosen by a request. For any tolerance you choose, a single fixed decoder "
            "network reads those two probe activations and writes out brand-new weights, "
            "and the resulting network stays within tolerance of the target for every "
            "subject and every input. The square closes up to your tolerance: a meta "
            "universal approximation theorem."
        ) as v:
            self.play(dim((0, 1)), gap.animate.set_stroke(C_S, 4),
                      Indicate(ask, color=C_S, scale_factor=1.3), run_time=0.9)
            v.until("corner in the bottom")
            frames[1, 1] = cell_frame(1, 1, color=C_W, stroke=3)
            self.play(FadeOut(ask), FadeOut(gap), FadeIn(frames[1, 1]), FadeIn(down[1]),
                      run_time=0.8)
            v.until("The paper proves")
            self.play(FadeIn(head[1, 1][1]), run_time=0.6)
            v.until("where every network")
            thing(br, bl.box, run_time=1.0)
            v.until("Send in two")
            probes(br)
            v.until("the network's activations")
            reading(br, tr.view)
            v.until("without ever peeking")
            self.play(pulse(br.obj), run_time=0.9)
            v.until("Now fix a target")
            direct(br, br.obj)
            self.play(FadeIn(maps[1]), run_time=0.5)
            v.until("a single fixed decoder")
            detour(br, tr.mid)
            v.until("the resulting network stays")
            close(br)
            v.until("a meta universal")
            self.play(Write(head[1, 1][0]), run_time=1.2)
        self.wait(0.6)

        # The lower row stays. The classical cell becomes a strip at the top, and the
        # square of the paper's cell opens up into one row that fills the frame.
        strip = function_cell(1, x=0.0, y=3.0)
        opened = opened_row(Y_STAGE)
        self.wipe(*bl.parts(), *br.shapes(), run_time=0.8)
        self.play(*bl.morph(strip), *br.morph(opened), run_time=1.3)
        self.strip, self.opened = strip, opened

    # ---------------------------------------------------------------- one level up
    def one_level_up(self):
        self.beat("one level higher")
        y0, st = Y_STAGE, self.opened
        f, g = kinked(0.9, 0.7), kinked(1.5, 0.7)
        yr, pw, ph = (0.0, 1.25), 2.0, 1.1

        def panel(title, color, center):
            box = card(2.5, 3.1).move_to(center)
            name = T(title, size=22, color=C_DIM).next_to(box, UP, buff=0.14)
            icon = net_icon(color=color).scale(0.85).move_to(box.get_center() + UP * 0.8)
            rule = Line(box.get_left() + RIGHT * 0.2, box.get_right() + LEFT * 0.2,
                        color=GREY_D, stroke_width=1).shift(DOWN * 0.02)
            return VGroup(box, name, icon, rule), box.get_center() + DOWN * 0.82

        def at(center, value, x):
            return center + np.array([pw * (x - 0.5), ph * (value / yr[1] - 0.5), 0.0])

        subj_card, c_subj = panel("subject network", WHITE, [-5.45, y0, 0])
        recv_card, c_recv = panel("new network", C_W, [5.45, y0, 0])
        subj = mini_curve(f, pw, ph, y_range=yr).shift(c_subj)
        goal = DashedVMobject(mini_curve(g, pw, ph, y_range=yr, color=C_EDIT).shift(c_recv),
                              num_dashes=22)
        made = mini_curve(lambda x: g(x) + 0.03 * np.sin(9 * x), pw, ph, y_range=yr,
                          color=C_W).shift(c_recv)
        wanted = T("wanted", size=20, color=C_EDIT).move_to(at(c_recv, 1.05, 0.3))
        dots = VGroup(*[Dot(at(c_subj, f(x), x), radius=0.075, color=C_S).set_z_index(3)
                        for x in PROBES])
        stems = VGroup(*[DashedLine(at(c_subj, 0.0, x), at(c_subj, f(x), x), color=C_S,
                                    stroke_width=2, dash_length=0.05) for x in PROBES])
        bars = VGroup(*[Rectangle(width=0.17, height=1.25 * f(x), stroke_width=0,
                                  fill_color=C_S, fill_opacity=0.9) for x in PROBES])
        bars.arrange(RIGHT, buff=0.11, aligned_edge=DOWN)
        read_box = card(1.5, 1.4, color=C_S).move_to([-2.5, y0, 0])
        bars.move_to(read_box.get_center() + UP * 0.16)
        read = VGroup(read_box, bars,
                      T("readings", size=20, color=C_S).move_to(read_box.get_bottom() + UP * 0.24))
        dec_box = card(1.9, 1.4, color=WHITE, stroke=2.5).move_to([0.35, y0, 0])
        dec = VGroup(dec_box, T("decoder", size=28).move_to(dec_box),
                     T("one fixed network", size=20, color=C_DIM).next_to(dec_box, DOWN,
                                                                          buff=0.14))
        req = chip("request", color=C_EDIT, size=26, text_color=C_EDIT)
        req.move_to([0.35, y0 + 2.05, 0])
        cells = weight_cells((0.85, 0.3, 0.6, 0.15, 0.7)).move_to([2.75, y0, 0])
        cells_lab = T("weights", size=20, color=C_DIM).next_to(cells, DOWN, buff=0.14)
        a_see = flow_arrow(subj_card[0].get_right(), st.view.get_left())
        a_in = flow_arrow(st.view.get_right(), dec_box.get_left())
        a_req = flow_arrow(req.get_bottom(), dec_box.get_top(), color=C_EDIT)
        a_far = flow_arrow(dec_box.get_right(), recv_card[0].get_left())
        a_w = flow_arrow(dec_box.get_right(), cells.get_left())
        a_out = flow_arrow(cells.get_right(), recv_card[0].get_left())

        with self.voice(
            "Let's zoom into that bottom-right corner to see what it actually looks like "
            "in motion. The classical recipe takes a target function and hands back "
            "weights for one network. Lifting that idea up one level means a whole neural "
            "network goes in, and a whole new neural network comes out."
        ) as v:
            self.play(self.strip.box.animate(rate_func=there_and_back).scale(1.3), run_time=1.3)
            v.until("Lifting that idea")
            self.play(FadeTransform(st.obj, subj_card), ReplacementTransform(st.down, a_see),
                      run_time=0.9)
            self.play(Create(subj), run_time=0.9)
            v.until("and a whole new")
            shell = VGroup(recv_card[0], recv_card[1], recv_card[3])
            self.play(FadeTransform(st.out, shell), ReplacementTransform(st.up, a_far),
                      run_time=1.0)
            self.play(Create(goal), FadeIn(wanted), run_time=0.8)

        with self.voice(
            "Right in the middle sits our fixed decoder network. You give it a subject "
            "model together with a request that picks which target map you want, and it "
            "writes out the weights of the new network."
        ) as v:
            v.until("sits our fixed")
            self.play(FadeTransform(st.mid, dec), ReplacementTransform(st.across, a_in),
                      run_time=1.1)
            v.until("You give it")
            self.play(Indicate(a_see, color=WHITE, scale_factor=1.15),
                      Indicate(a_in, color=WHITE, scale_factor=1.15), run_time=0.8)
            v.until("together with a request")
            self.play(FadeIn(req, shift=DOWN * 0.2), GrowArrow(a_req), run_time=0.7)
            v.until("and it writes out")
            self.play(FadeIn(cells, scale=0.7), FadeIn(cells_lab),
                      ReplacementTransform(a_far, a_w), GrowArrow(a_out), run_time=1.0)
            self.play(FadeIn(recv_card[2]), Create(made), run_time=1.1)

        with self.voice(
            "And remember the Yoneda twist: it never touches the subject's internal "
            "weights at all. Those few fixed probe inputs are its entire window into what "
            "the model does."
        ) as v:
            self.play(subj_card[2].animate.set_opacity(0.18), run_time=0.9)
            v.until("Those few fixed")
            self.play(LaggedStart(*[AnimationGroup(Create(s), FadeIn(d, scale=2.5))
                                    for s, d in zip(stems, dots)], lag_ratio=0.35),
                      run_time=1.5)
            v.until("its entire window")
            self.play(FadeTransform(st.view, read), run_time=0.8)
            self.play(Indicate(bars, color=C_S, scale_factor=1.15), run_time=0.9)

        self.beat("an encoder-decoder hypernetwork")
        y_span = y0 - 2.05

        def span(x0, x1, color, text):
            rule = Line([x0, y_span, 0], [x1, y_span, 0], color=color, stroke_width=3)
            ends = VGroup(*[Line([x, y_span, 0], [x, y_span + 0.14, 0], color=color,
                                 stroke_width=3) for x in (x0, x1)])
            return VGroup(rule, ends, T(text, size=24, color=color).next_to(rule, DOWN, buff=0.14))

        encoder = span(-6.7, -1.75, C_S, "encoder: the fixed probes")
        decoder = span(-0.6, 6.7, C_W, "decoder: from readings and a request to weights")
        auto = T("identity request: a functional autoencoder, which rebuilds the behavior",
                 size=24).move_to([0, y_span - 1.0, 0])
        with self.voice(
            "In machine learning terms, this is an encoder-decoder hypernetwork. The fixed "
            "probes are the encoder, turning a whole network into a short list of "
            "readings, and the decoder turns those readings into weights. Ask it for the "
            "identity, and you get an autoencoder for functions: it rebuilds the behavior, "
            "even when many different weights would realize it."
        ) as v:
            v.until("The fixed probes are")
            self.play(FadeIn(encoder, shift=UP * 0.1), run_time=0.8)
            v.until("and the decoder turns")
            self.play(FadeIn(decoder, shift=UP * 0.1), run_time=0.8)
            v.until("Ask it for the identity")
            self.play(FadeIn(auto, shift=UP * 0.1), run_time=0.8)
        self.wipe(*self.strip.parts())

    # ------------------------------------------------- the recipe, wrapped once more
    def two_rows(self):
        self.beat("the classical recipe, one level up")
        xs, y1, y2 = (-5.45, -2.6, 3.2), 2.0, -1.3
        row1 = recipe_row(xs=xs, y=y1)
        tag1 = T("classical", size=24, color=GREY_C).move_to([xs[0], y1 + 1.12, 0])
        tag2 = T("one level up", size=24, color=GREY_C).move_to([xs[0], y2 + 1.12, 0])

        small = {"width": 0.62, "height": 0.5, "node": 0.045}
        op_icon = VGroup(net_icon(color=WHITE, **small),
                         Arrow(ORIGIN, RIGHT * 0.45, buff=0, color=C_DIM, stroke_width=2.5,
                               tip_length=0.12, max_tip_length_to_length_ratio=0.6),
                         net_icon(color=C_EDIT, **small)).arrange(RIGHT, buff=0.1)
        rng = np.random.default_rng(4)
        dec_cells = weight_cells(rng.uniform(0.15, 0.95, 15), cols=5)
        outer = VGroup(stage(op_icon, "target operation", xs[0], y2),
                       stage(dec_cells, "decoder weights", xs[1], y2, kind="net"))
        wide = card(7.3, 2.9, color=C_W, stroke=2).move_to([xs[2], y2 - 0.1, 0])
        wide_lab = T("for every subject and every request", size=22, color=C_W)
        wide_lab.move_to(wide.get_top() + DOWN * 0.32)
        f = kinked(0.9, 0.7)
        probe_icon = VGroup(mini_curve(f, 1.3, 0.7, y_range=(0, 1.25)))
        probe_icon.add(*[
            Dot([1.3 * (x - 0.5), 0.7 * (f(x) / 1.25 - 0.5), 0], radius=0.06, color=C_S)
            for x in PROBES
        ])
        y_in = y2 - 0.4
        inner = VGroup(
            stage(probe_icon, "probe readings", xs[2] - 2.35, y_in, size=20, kind="probe"),
            stage(weight_cells((0.85, 0.3, 0.6, 0.15, 0.7), cols=5), "new weights", xs[2],
                  y_in, size=20, kind="net"),
            stage(inputs_icon(1.3, 0.7), "every input", xs[2] + 2.35, y_in, size=20),
        )
        inner_arrows = chain(inner, y_in)
        a_ab = chain(outer, y2)[0]
        a_bw = flow_arrow([outer[1].get_right()[0] + 0.1, y2 + 0.3, 0],
                          [wide.get_left()[0], y2 + 0.3, 0])
        title = T("A Meta Universal Approximation Theorem", size=40).move_to(DOWN * 3.4)

        strip = self.strip
        with self.voice(
            "Set that right next to the classical recipe, and you see the extra layer. "
            "Instead of finding weights for one function at a time, you choose a target "
            "operation once and get one fixed set of decoder weights, which then handles "
            "every subject and every request across every input."
        ) as v:
            rest = [m for m in strip.parts() if m is not strip.box]
            self.play(FadeTransform(strip.box, row1[0][1][2]), *[FadeOut(m) for m in rest],
                      *[FadeIn(VGroup(s[0], s[1])) for s in row1[0]],
                      *[GrowArrow(a) for a in row1[1]], FadeIn(tag1), run_time=1.3)
            v.until("you choose a target operation")
            self.play(FadeIn(tag2), FadeIn(outer[0], shift=UP * 0.15), run_time=0.8)
            v.until("get one fixed set")
            self.play(GrowArrow(a_ab), FadeIn(outer[1], shift=UP * 0.15), run_time=0.8)
            v.until("which then handles")
            self.play(GrowArrow(a_bw), FadeIn(wide), FadeIn(wide_lab), FadeIn(inner[0]),
                      run_time=1.0)
            v.until("across every input")
            self.play(GrowArrow(inner_arrows[0]),
                      TransformFromCopy(row1[0][1], inner[1]), run_time=1.0)
            self.play(GrowArrow(inner_arrows[1]),
                      TransformFromCopy(row1[0][2], inner[2]), run_time=1.0)

        with self.voice(
            "The paper proves that this works: first for every compact family of "
            "functions, then by hand with two probes and every constant explicit, and it "
            "maps the limits and the costs that govern both."
        ) as v:
            v.until("proves that")
            self.play(Write(title), run_time=1.6)
        self.wipe()

    # ------------------------------------------------- what one fixed decoder can do
    def capabilities(self):
        self.beat("what a fixed decoder can do")
        cy = 0.55

        def frame(x, title, sub):
            box = card(4.1, 3.7).move_to([x, cy, 0])
            head = T(title, size=30).move_to(box.get_top() + DOWN * 0.42)
            foot = T(sub, size=24, color=C_DIM).move_to(box.get_bottom() + UP * 0.38)
            return VGroup(box, head, foot)

        def reading_bars(heights=(0.3, 0.62, 0.48)):
            grp = VGroup(*[Rectangle(width=0.15, height=h, stroke_width=0, fill_color=C_S,
                                     fill_opacity=0.9) for h in heights])
            return grp.arrange(RIGHT, buff=0.09, aligned_edge=DOWN)

        # compare: two different weight arrays, one set of readings
        x1 = -4.7
        rng = np.random.default_rng(7)
        w_a = weight_cells(rng.uniform(0.15, 0.95, 9), cols=3, side=0.22)
        w_b = weight_cells(rng.uniform(0.15, 0.95, 9), cols=3, side=0.22, color=C_ALT)
        w_a.move_to([x1 - 0.95, cy + 0.55, 0])
        w_b.move_to([x1 + 0.95, cy + 0.55, 0])
        r_a = reading_bars().move_to([x1 - 0.95, cy - 0.7, 0])
        r_b = reading_bars().move_to([x1 + 0.95, cy - 0.7, 0])
        equal = M("=", size=40, color=C_OK).move_to([x1, cy - 0.7, 0])
        unequal = M(r"\neq", size=40, color=C_DIM).move_to([x1, cy + 0.55, 0])
        compare = VGroup(frame(x1, "read a model", "from its behavior alone"), w_a, w_b,
                         unequal, r_a, r_b, equal)

        # generate: readings in, weights out
        x2 = 0.0
        r_in = reading_bars().move_to([x2 - 1.35, cy - 0.05, 0])
        box = card(0.95, 0.8, color=WHITE, stroke=2).move_to([x2, cy - 0.05, 0])
        w_out = weight_cells(rng.uniform(0.15, 0.95, 9), cols=3, side=0.22)
        w_out.move_to([x2 + 1.35, cy - 0.05, 0])
        generate = VGroup(frame(x2, "write a model", "as weights for a new network"),
                          r_in, box,
                          flow_arrow(r_in.get_right(), box.get_left()),
                          flow_arrow(box.get_right(), w_out.get_left()), w_out)

        # edit: one region changes, the rest is kept
        x3 = 4.7
        base = kinked(0.7, 0.2)

        def edited(x):
            return base(x) + 0.9 * relu(x - 0.6)

        def piece(fn, lo, hi, color, stroke):
            xs = np.linspace(lo, hi, 31)
            pts = [[x3 + 2.9 * (x - 0.5), cy - 0.75 + 1.5 * fn(x), 0] for x in xs]
            return VMobject(color=color, stroke_width=stroke).set_points_as_corners(pts)

        kept = piece(base, 0.0, 0.6, C_OK, 5)
        before = DashedVMobject(piece(base, 0.6, 1.0, WHITE, 2.5), num_dashes=10)
        after = piece(edited, 0.6, 1.0, C_EDIT, 5)
        kept_lab = T("kept", size=22, color=C_OK).move_to([x3 - 1.0, cy - 0.2, 0])
        edit_lab = T("edited", size=22, color=C_EDIT).move_to([x3 + 0.3, cy + 0.5, 0])
        edit = VGroup(frame(x3, "change a model", "and protect the rest"), kept, before,
                      after, kept_lab, edit_lab)

        with self.voice(
            "From external behavior alone, one fixed decoder unlocks three core "
            "capabilities. It can read a model, using a handful of probes to pin down what "
            "it does regardless of how its weights are arranged. It can write a model, "
            "turning those probe readings directly into weights for a new network. And it "
            "can change a model, updating one behavior while keeping everything else you "
            "care about intact."
        ) as v:
            v.until("It can read")
            self.play(FadeIn(compare, shift=UP * 0.15), run_time=0.9)
            v.until("It can write")
            self.play(FadeIn(generate, shift=UP * 0.15), run_time=0.9)
            v.until("And it can change")
            self.play(FadeIn(edit, shift=UP * 0.15), run_time=0.9)

        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------- five views of one question
    def views(self):
        self.beat("five views of one question")
        ask = lines(["which evaluations of an unknown function suffice to synthesize weights",
                     "for a prescribed transformation of it?"], size=30, color=WHITE)
        ask.move_to([0, 2.35, 0])
        table = VGroup()
        for k, (view_name, question, where) in enumerate(VIEWS):
            y = 1.05 - 0.78 * k
            name = T(view_name, size=26, color=C_S).move_to([-6.3, y, 0], aligned_edge=LEFT)
            what = T(question, size=26).move_to([-2.2, y, 0], aligned_edge=LEFT)
            tag = T(f"section {where}", size=22, color=ACCENT[where[0]])
            tag.move_to([6.3, y, 0], aligned_edge=RIGHT)
            rule = Line([-6.3, y - 0.39, 0], [6.3, y - 0.39, 0], color=GREY_E, stroke_width=1)
            table.add(VGroup(name, what, tag, rule))

        with self.voice(
            "The whole paper turns on one question: which evaluations of an unknown "
            "function are enough to synthesize weights for a prescribed transformation "
            "of it? It answers from five directions. Category theory says which maps a "
            "restricted set of probes can tell apart. Inverse conditioning measures how "
            "much ambiguity is left once the readings are fixed. Approximation theory "
            "says when one decoder suffices. Weight selection asks whether those weights "
            "can be chosen in a receiver you were handed. And information theory counts "
            "the bits, features and gates."
        ) as v:
            self.play(FadeIn(ask, shift=UP * 0.12), run_time=0.9)
            cues = ("Category theory says", "Inverse conditioning measures",
                    "Approximation theory says", "Weight selection asks",
                    "And information theory counts")
            for cue, row in zip(cues, table, strict=True):
                v.until(cue)
                self.play(FadeIn(row, shift=UP * 0.1), run_time=0.6)
        self.wait(0.3)
        self.wipe()

        self.beat("the sections of the paper")
        order = list(SECTIONS)
        tiles = chapter_map("1", y=-0.1)
        with self.voice(
            "From here, we'll walk through the paper section by section: what "
            "observations determine in section two, synthesizing the receiver in section "
            "three, limits and costs in section four, and the related literature in "
            "section five."
        ) as v:
            self.play(FadeIn(tiles, scale=1.12), run_time=1.0)
            for cue, major in (("what observations determine", "2"),
                               ("synthesizing the receiver", "3"),
                               ("limits and costs", "4"), ("and the related literature", "5")):
                v.until(cue)
                k = order.index(major)
                self.play(Transform(tiles[k], map_tile(major, "on").move_to(tiles[k])),
                          run_time=0.5)
        self.wait(0.4)
        self.leave()
