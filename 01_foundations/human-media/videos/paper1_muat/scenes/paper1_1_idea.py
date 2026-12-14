"""Section 1: lifting universal approximation one level higher.

Source: the introduction and Figure 1 of the paper. The opening builds the grid of
Figure 1 one cell at a time (`paper1_grid.py`). The upper row is category theory and
the lower row is neural networks. The left column is a function and the network that
approximates it. The right column is the Yoneda lemma and, below it, the paper's
theorem. Both cells of the right column are squares: a direct map along the top, and
a detour through the probes that comes back to the same corner. In the paper's cell
the detour is two evaluations of a subject and one fixed decoder, and it closes within
a tolerance. That last cell is then opened up into the picture of a subject network, a
decoder and a new network, and the classical recipe
(a target function, then weights, then every input) is set next to the same recipe one
level up. The network cards are schematic.
"""
from paper1_grid import *
from paper1_kit import *

PROBES = (0.3, 0.8)                              # two evaluations, as in the theorem
Y_STAGE = -0.55                                  # the row of the opened lower right cell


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
            self.play(GrowArrow(sq.across), enter, FadeIn(sq.words["across"]), *extra,
                      run_time=run_time)

        def close(sq, run_time=0.9):
            """Back up the right side: the detour arrives at the target."""
            self.play(GrowArrow(sq.up), FadeIn(sq.words["up"]), run_time=run_time)
            self.play(pulse(sq.out, 1.25), pulse(sq.words["up"][0], 1.6), run_time=0.9)

        big_uat = T("the universal approximation theorem", size=40).move_to([-2.6, -1.3, 0])
        big_yon = T("the Yoneda lemma", size=40).move_to([3.0, 1.2, 0])
        with self.voice(
            "Maybe you have heard of the universal approximation theorem, from Cybenko "
            "and Hornik in 1989. Or maybe of the Yoneda lemma, from category theory. "
            "They sit in different parts of mathematics. Set them on one grid, and one "
            "corner is left open. That corner is where this video is going."
        ) as v:
            self.play(FadeIn(big_uat, shift=UP * 0.2), run_time=0.9)
            v.until(0.36)
            self.play(FadeIn(big_yon, shift=UP * 0.2), run_time=0.9)
            v.until(0.64)
            self.play(LaggedStart(*[FadeIn(frames[c]) for c in cells[:3]], lag_ratio=0.15),
                      FadeIn(cols), FadeIn(rows),
                      Transform(big_uat, head[1, 0][0]), Transform(big_yon, head[0, 1][0]),
                      run_time=1.6)
            v.until(0.8)
            self.play(Create(gap), FadeIn(ask, scale=1.4), run_time=0.9)
            self.open_header()
        self.beat("Figure 1: functions and external probes")

        with self.voice(
            "Start at the top left, with the plainest thing in mathematics: a function. "
            "In category theory it is an arrow, from one set to another. And the rule "
            "that says where each input goes determines it completely."
        ) as v:
            self.play(light((0, 0)), FadeIn(head[0, 0]), run_time=0.7)
            v.until(0.36)
            self.play(FadeIn(tl.box, scale=0.7), run_time=0.7)
            v.until(0.5)
            self.play(FadeIn(tl.source, scale=0.7), Create(tl.stem), FadeIn(tl.words[0]),
                      run_time=0.6)
            self.play(GrowArrow(tl.tip), FadeIn(tl.target, scale=0.7), FadeIn(tl.words[2]),
                      run_time=0.6)
            v.until(0.76)
            self.play(Write(tl.words[1]), run_time=0.9)

        with self.voice(
            "Now go down a row, from exact mathematics to neural networks. A neural "
            "network is a function built from many adjustable numbers, called weights. "
            "The universal approximation theorem says such a network can stand in for "
            "that arrow. Pick any continuous function on the unit cube, and any "
            "tolerance. A network with one hidden layer, made wide enough and given "
            "the right weights, stays within that tolerance at every input."
        ) as v:
            self.play(dim((0, 0)), light((1, 0)), FadeIn(head[1, 0][1]), FadeIn(down[0]),
                      run_time=0.8)
            v.until(0.15)
            self.play(drop(tl.source, bl.source), drop(tl.target, bl.target),
                      drop(tl.stem, bl.stem), drop(tl.tip, bl.tip),
                      FadeIn(bl.words[0]), FadeIn(bl.words[2]), run_time=0.9)
            self.play(drop(tl.box, bl.box), run_time=1.0)
            v.until(0.4)
            self.play(pulse(bl.box), run_time=1.0)
            v.until(0.84)
            self.play(Write(bl.words[1]), run_time=0.9)

        with self.voice(
            "Back to the top row, and one step to the right. In the left column, the "
            "function was the arrow. Here the thing you study sits still, and the "
            "arrows come to it. That is the Yoneda lemma, from 1954. Take any object, "
            "and never open it. Every arrow that arrives from outside is a probe of "
            "it. Collect what all the probes see. Now take any quantity that is "
            "defined on objects. You can read it off at the object directly, along "
            "the top. Or you can take the detour, and work only from what the probes "
            "see. The lemma says the two routes match, one to one. The square closes. "
            "And two objects that every probe sees alike are isomorphic: the same for "
            "every purpose."
        ) as v:
            self.play(dim((1, 0)), light((0, 1)), FadeIn(head[0, 1][1]), run_time=0.8)
            v.until(0.08)
            self.play(pulse(tl.box, 1.25), run_time=0.9)
            v.until(0.16)
            thing(tr)
            v.until(0.21)
            probes(tr)
            v.until(0.4)
            self.play(*[pulse(a, 1.15) for a in tr.fan], run_time=0.8)
            v.until(0.47)
            reading(tr)
            v.until(0.56)
            direct(tr)
            self.play(FadeIn(maps[0]), run_time=0.5)
            v.until(0.69)
            detour(tr)
            v.until(0.8)
            close(tr)
            v.until(0.9)
            self.play(pulse(tr.view, 1.15), pulse(tr.obj, 1.15), run_time=1.0)

        with self.voice(
            "That leaves the corner below it: the same square for neural networks, "
            "with two probes in place of all of them. This paper proves a first case, "
            "for two small families of networks. Each network in a family is fixed by "
            "two numbers. Send in two probe inputs, and the two answers are exactly "
            "those numbers. You never look at its weights. Now fix a target map, which "
            "sends each network of the family to another one. For any tolerance, one "
            "fixed network, the decoder, reads the two answers and writes weights. "
            "And the network with those weights stays within tolerance of the target, "
            "for every subject and every input. The square closes, approximately. It "
            "is a meta universal approximation theorem."
        ) as v:
            self.play(dim((0, 1)), gap.animate.set_stroke(C_S, 4),
                      Indicate(ask, color=C_S, scale_factor=1.3), run_time=0.9)
            v.until(0.06)
            frames[1, 1] = cell_frame(1, 1, color=C_W, stroke=3)
            self.play(FadeOut(ask), FadeOut(gap), FadeIn(frames[1, 1]), FadeIn(down[1]),
                      run_time=0.8)
            v.until(0.17)
            self.play(FadeIn(head[1, 1][1]), run_time=0.6)
            v.until(0.26)
            thing(br, bl.box, run_time=1.0)
            v.until(0.35)
            probes(br)
            v.until(0.4)
            reading(br, tr.view)
            v.until(0.46)
            self.play(pulse(br.obj), run_time=0.9)
            v.until(0.52)
            direct(br, br.obj)
            self.play(FadeIn(maps[1]), run_time=0.5)
            v.until(0.65)
            detour(br, tr.mid)
            v.until(0.78)
            close(br)
            v.until(0.94)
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
            "The classical recipe hands back weights for one function. Now raise it one level. "
            "Let a whole network be the thing you start from, and a new network be the "
            "thing you ask for."
        ) as v:
            self.play(self.strip.box.animate(rate_func=there_and_back).scale(1.3), run_time=1.3)
            v.until(0.44)
            self.play(FadeTransform(st.obj, subj_card), ReplacementTransform(st.down, a_see),
                      run_time=0.9)
            self.play(Create(subj), run_time=0.9)
            v.until(0.74)
            shell = VGroup(recv_card[0], recv_card[1], recv_card[3])
            self.play(FadeTransform(st.out, shell), ReplacementTransform(st.up, a_far),
                      run_time=1.0)
            self.play(Create(goal), FadeIn(wanted), run_time=0.8)

        with self.voice(
            "Picture a second network, a decoder, standing in between. It looks at the "
            "subject, takes a request, and writes out the weights of a new network."
        ) as v:
            v.until(0.1)
            self.play(FadeTransform(st.mid, dec), ReplacementTransform(st.across, a_in),
                      run_time=1.1)
            v.until(0.42)
            self.play(Indicate(a_see, color=WHITE, scale_factor=1.15),
                      Indicate(a_in, color=WHITE, scale_factor=1.15), run_time=0.8)
            v.until(0.56)
            self.play(FadeIn(req, shift=DOWN * 0.2), GrowArrow(a_req), run_time=0.7)
            v.until(0.7)
            self.play(FadeIn(cells, scale=0.7), FadeIn(cells_lab),
                      ReplacementTransform(a_far, a_w), GrowArrow(a_out), run_time=1.0)
            self.play(FadeIn(recv_card[2]), Create(made), run_time=1.1)

        with self.voice(
            "And it does not look at the subject's weights. It sends in a few fixed test "
            "inputs, called probes, and reads only how the subject responds."
        ) as v:
            self.play(subj_card[2].animate.set_opacity(0.18), run_time=0.9)
            v.until(0.38)
            self.play(LaggedStart(*[AnimationGroup(Create(s), FadeIn(d, scale=2.5))
                                    for s, d in zip(stems, dots)], lag_ratio=0.35),
                      run_time=1.5)
            v.until(0.72)
            self.play(FadeTransform(st.view, read), run_time=0.8)
            self.play(Indicate(bars, color=C_S, scale_factor=1.15), run_time=0.9)
        self.wipe(*self.strip.parts())

    # ------------------------------------------------- the recipe, wrapped once more
    def two_rows(self):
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
            "That gives the classical recipe, wrapped in one more layer. A target "
            "operation goes in. One set of decoder weights comes out. Those serve every "
            "subject and every request. And the weights they write serve every input."
        ) as v:
            rest = [m for m in strip.parts() if m is not strip.box]
            self.play(FadeTransform(strip.box, row1[0][1][2]), *[FadeOut(m) for m in rest],
                      *[FadeIn(VGroup(s[0], s[1])) for s in row1[0]],
                      *[GrowArrow(a) for a in row1[1]], FadeIn(tag1), run_time=1.3)
            v.until(0.25)
            self.play(FadeIn(tag2), FadeIn(outer[0], shift=UP * 0.15), run_time=0.8)
            v.until(0.42)
            self.play(GrowArrow(a_ab), FadeIn(outer[1], shift=UP * 0.15), run_time=0.8)
            v.until(0.6)
            self.play(GrowArrow(a_bw), FadeIn(wide), FadeIn(wide_lab), FadeIn(inner[0]),
                      run_time=1.0)
            v.until(0.8)
            self.play(GrowArrow(inner_arrows[0]),
                      TransformFromCopy(row1[0][1], inner[1]), run_time=1.0)
            self.play(GrowArrow(inner_arrows[1]),
                      TransformFromCopy(row1[0][2], inner[2]), run_time=1.0)

        with self.voice(
            "The paper behind this video proves that this can be done. It is a theorem "
            "of exactly that shape, for two small families of networks, with the laws "
            "it operates under worked out alongside."
        ) as v:
            v.until(0.12)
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
            "So what can one fixed decoder do, from behavior alone? Three things. Read "
            "a model: a few probe readings pin it down, however its weights happen to "
            "be arranged. Write a model: turn those readings into weights for a new "
            "network. And change a model, while the behavior you want kept stays in "
            "place."
        ) as v:
            v.until(0.24)
            self.play(FadeIn(compare, shift=UP * 0.15), run_time=0.9)
            v.until(0.55)
            self.play(FadeIn(generate, shift=UP * 0.15), run_time=0.9)
            v.until(0.76)
            self.play(FadeIn(edit, shift=UP * 0.15), run_time=0.9)

        self.beat("the sections of the paper")
        order = list(SECTIONS)
        tiles = chapter_map("1", y=-0.1)
        with self.voice(
            "The rest of this video follows the paper, section by section. Section two: "
            "observing a model from the outside. Section three: the theorem. Section "
            "four: its operating laws. And section five: the earlier work it builds on."
        ) as v:
            self.play(FadeOut(compare), FadeOut(generate), FadeOut(edit),
                      FadeIn(tiles, scale=1.12), run_time=1.0)
            for frac, major in ((0.3, "2"), (0.52, "3"), (0.66, "4"), (0.82, "5")):
                v.until(frac)
                k = order.index(major)
                self.play(Transform(tiles[k], map_tile(major, "on").move_to(tiles[k])),
                          run_time=0.5)
        self.wait(0.4)
        self.leave()
