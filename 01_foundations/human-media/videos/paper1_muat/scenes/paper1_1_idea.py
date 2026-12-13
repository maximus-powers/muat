"""Section 1: lifting universal approximation one level higher.

Source: the introduction and Figure 1 of the paper. The classical recipe (a target
function, then weights, then every input) is placed next to the same recipe one level
up (a target operation, then decoder weights, then every subject and request, whose
returned weights serve every input). The curve fitted in the classical recap is a
least-squares fit computed here, and the network cards are schematic.
"""
from paper1_kit import *

TOLERANCES = (0.2, 0.08, 0.03)
PROBES = (0.3, 0.6, 0.9)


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


def units_for(eps: float) -> int:
    """Fewest units (up to 80) whose fit stays within eps of the target on the grid."""
    return next(n for n in range(1, 81) if sigmoid_fit(n)[1] < eps)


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


def stage(icon: Mobject, label: str, x: float, y: float, size: float = 24) -> VGroup:
    """An icon with its name underneath, centred on column x."""
    icon.move_to([x, y + 0.3, 0])
    return VGroup(icon, T(label, size=size, color=C_DIM).move_to([x, y - 0.62, 0]))


def chain(stages: VGroup, y: float) -> VGroup:
    """Arrows joining neighbouring stages at the height of their icons."""
    return VGroup(*[
        flow_arrow([a.get_right()[0] + 0.1, y + 0.3, 0], [b.get_left()[0] - 0.1, y + 0.3, 0])
        for a, b in itertools.pairwise(stages)
    ])


def recipe_row(xs=(-4.2, 0.0, 4.2), y: float = 0.0) -> VGroup:
    """The classical recipe: target function, weights, every input."""
    goal = mini_curve(target, 1.5, 0.8, y_range=(0, 1.1), stroke=3)
    cells = weight_cells((0.85, 0.3, 0.6, 0.15, 0.7, 0.45, 0.9, 0.25, 0.55, 0.35), cols=5)
    stages = VGroup(stage(goal, "target function", xs[0], y),
                    stage(cells, "weights", xs[1], y),
                    stage(inputs_icon(), "every input", xs[2], y))
    return VGroup(stages, chain(stages, y))


class Main(NarratedScene):
    def construct(self):
        self.cold_open()
        self.chapter("1", "Introduction",
                     sub="Lifting universal approximation one level higher")
        self.classical()
        self.one_level_up()
        self.two_rows()
        self.capabilities()

    # ---------------------------------------------------------------- the promise
    def cold_open(self):
        y = 0.4
        spot = np.array([-2.3, y, 0])
        net = net_icon((1, 5, 1), width=1.7, height=1.6).move_to([-5.3, y, 0])
        goal = mini_curve(target, 2.8, 1.5, y_range=(0, 1.1), stroke=6).shift(spot)
        made = mini_curve(sigmoid_fit(14)[0], 2.8, 1.5, y_range=(0, 1.1), color=C_W,
                          stroke=3).shift(spot)
        to_fn = flow_arrow(net.get_right(), [goal.get_left()[0], y, 0])
        left_lab = lines(["a network", "imitating a function"], size=26)
        left_lab.move_to([-3.6, -1.45, 0])
        year = T("known since 1989", size=22, color=GREY_C).next_to(left_lab, DOWN, buff=0.22)
        subj = net_icon((2, 3, 1), width=1.1, height=0.9, color=WHITE).move_to([1.6, y, 0])
        dec = net_icon((3, 5, 3), width=1.8, height=1.6).move_to([3.95, y, 0])
        out = net_icon((2, 3, 1), width=1.1, height=0.9, color=C_EDIT).move_to([6.3, y, 0])
        arrows = VGroup(flow_arrow(subj.get_right(), dec.get_left()),
                        flow_arrow(dec.get_right(), out.get_left()))
        right_lab = lines(["a network", "writing other networks"], size=26)
        right_lab.move_to([3.95, -1.45, 0])
        mark = T("?", size=64, color=C_S).move_to([3.95, 2.05, 0])
        divider = Line([0.35, 2.3, 0], [0.35, -2.3, 0], color=GREY_D, stroke_width=1.5)

        with self.voice(
            "A big enough neural network can imitate any continuous function. That has "
            "been known since 1989. This video is about a newer question, one level up. "
            "Can one network take in another network, and write out a new one, to order?"
        ) as v:
            self.play(FadeIn(net), run_time=0.6)
            self.play(GrowArrow(to_fn), Create(goal), run_time=1.0)
            self.play(Create(made), FadeIn(left_lab), run_time=1.3)
            v.until(0.3)
            self.play(FadeIn(year), run_time=0.5)
            v.until(0.5)
            self.play(Create(divider), FadeIn(dec), run_time=0.8)
            v.until(0.68)
            self.play(FadeIn(subj), GrowArrow(arrows[0]), run_time=0.7)
            self.play(GrowArrow(arrows[1]), FadeIn(out), FadeIn(right_lab), run_time=0.8)
            self.play(FadeIn(mark, scale=1.5), run_time=0.5)
        self.wipe()

    # ------------------------------------------------------------- classical recap
    def classical(self):
        self.beat("the classical theorem")
        ax = axes([0, 1, 0.5], [0, 1.2, 0.4], 7.4, 3.9, places=1, xplaces=1)
        ax.move_to(LEFT * 2.3 + DOWN * 0.2)
        curve = ax.plot(target, x_range=[0, 1, 0.005], color=WHITE, stroke_width=4)
        plan = [(eps, units_for(eps)) for eps in TOLERANCES]

        def tube(eps):
            return band(ax, lambda x: target(x) - eps, lambda x: target(x) + eps, 0, 1,
                        C_OK, 0.2).set_z_index(-1)

        def fitted(n):
            return ax.plot(sigmoid_fit(n)[0], x_range=[0, 1, 0.005], color=C_W,
                           stroke_width=3.5)

        def readout(eps, n):
            tol = VGroup(T("allowed gap", size=24, color=C_DIM),
                         M(f"{eps:g}", size=38, color=C_OK)).arrange(DOWN, buff=0.14)
            units = VGroup(T("hidden units", size=24, color=C_DIM),
                           M(str(n), size=38, color=C_W)).arrange(DOWN, buff=0.14)
            return VGroup(tol, units).arrange(DOWN, buff=0.55).move_to(RIGHT * 5.0 + DOWN * 0.1)

        eps, n = plan[0]
        tb, fit, rd = tube(eps), fitted(n), readout(eps, n)
        with self.voice(
            "Start with the classical result. Pick any continuous curve on a bounded "
            "range, and say how close you need to be."
        ) as v:
            self.play(Create(ax), run_time=1.0)
            v.until(0.3)
            self.play(Create(curve), run_time=1.6)
            v.until(0.72)
            self.play(FadeIn(tb), FadeIn(rd[0]), run_time=0.9)

        with self.voice(
            "Some network with one hidden layer stays inside that band everywhere. A "
            "tighter band just takes more hidden units."
        ) as v:
            self.play(Create(fit), FadeIn(rd[1]), run_time=1.5)
            xt = ValueTracker(0.0)
            fit_fn = sigmoid_fit(n)[0]
            scan = always_redraw(lambda: VGroup(
                Line(ax.c2p(xt.get_value(), 0), ax.c2p(xt.get_value(), 1.2), color=WHITE,
                     stroke_width=1.5, stroke_opacity=0.6),
                Dot(ax.c2p(xt.get_value(), target(xt.get_value())), radius=0.07, color=WHITE),
                Dot(ax.c2p(xt.get_value(), float(fit_fn(xt.get_value()))), radius=0.07,
                    color=C_W),
            ))
            self.add(scan)
            self.play(xt.animate.set_value(1.0), run_time=1.8, rate_func=linear)
            scan.clear_updaters()
            self.play(FadeOut(scan), run_time=0.3)
            v.until(0.55)
            for eps, n in plan[1:]:
                new_rd = readout(eps, n)
                self.play(Transform(tb, tube(eps)), Transform(fit, fitted(n)), FadeOut(rd),
                          FadeIn(new_rd), run_time=1.2)
                rd = new_rd
                self.wait(0.4)

        plot = VGroup(ax, curve, tb, fit)
        row = recipe_row(y=-2.3)
        name = T("the universal approximation theorem", size=34).move_to(UP * 3.0)
        credit = T("Cybenko 1989; Hornik, Stinchcombe and White 1989", size=22, color=GREY_C)
        credit.next_to(name, DOWN, buff=0.16)
        with self.voice(
            "This is the universal approximation theorem. Think of it as a recipe. A "
            "target function goes in. A set of weights comes out. And those weights "
            "answer for every input."
        ) as v:
            self.play(FadeOut(rd), plot.animate.scale(0.62).move_to(UP * 0.7),
                      FadeIn(name), FadeIn(credit), run_time=1.2)
            v.until(0.36)
            self.play(FadeIn(row[0][0], shift=UP * 0.15),
                      Indicate(curve, color=WHITE, scale_factor=1.04), run_time=0.9)
            v.until(0.55)
            self.play(GrowArrow(row[1][0]), FadeIn(row[0][1], shift=UP * 0.15),
                      Indicate(fit, color=C_W, scale_factor=1.04), run_time=0.9)
            v.until(0.75)
            self.play(GrowArrow(row[1][1]), FadeIn(row[0][2], shift=UP * 0.15), run_time=0.9)
        self.play(FadeOut(plot), FadeOut(name), FadeOut(credit),
                  row.animate.scale(0.6).move_to(UP * 2.9), run_time=0.9)
        self.strip = row

    # ---------------------------------------------------------------- one level up
    def one_level_up(self):
        self.beat("one level higher")
        y0 = -0.55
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
        a_in = flow_arrow(subj_card[0].get_right(), dec_box.get_left())
        a_req = flow_arrow(req.get_bottom(), dec_box.get_top(), color=C_EDIT)
        a_w = flow_arrow(dec_box.get_right(), cells.get_left())
        a_out = flow_arrow(cells.get_right(), recv_card[0].get_left())

        with self.voice(
            "That recipe hands back weights for one function. Now raise it one level. "
            "Let a whole network be the thing you start from, and a new network be the "
            "thing you ask for."
        ) as v:
            self.play(Indicate(self.strip[0][1], color=C_W, scale_factor=1.25), run_time=1.3)
            v.until(0.3)
            self.play(FadeIn(subj_card), run_time=0.8)
            self.play(Create(subj), run_time=0.9)
            v.until(0.7)
            self.play(FadeIn(recv_card[0]), FadeIn(recv_card[1]), FadeIn(recv_card[3]),
                      Create(goal), FadeIn(wanted), run_time=1.2)

        with self.voice(
            "Picture a second network, a decoder, standing in between. It looks at the "
            "subject, takes a request, and writes out the weights of a new network."
        ) as v:
            v.until(0.1)
            self.play(FadeIn(dec, scale=0.9), run_time=0.9)
            v.until(0.42)
            self.play(GrowArrow(a_in), run_time=0.7)
            v.until(0.56)
            self.play(FadeIn(req, shift=DOWN * 0.2), GrowArrow(a_req), run_time=0.7)
            v.until(0.7)
            self.play(GrowArrow(a_w),
                      LaggedStart(*[FadeIn(c, shift=RIGHT * 0.15) for c in cells],
                                  lag_ratio=0.15), FadeIn(cells_lab), run_time=1.0)
            self.play(GrowArrow(a_out), FadeIn(recv_card[2]), Create(made), run_time=1.1)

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
            self.play(FadeIn(read, scale=0.9), run_time=0.8)
            self.play(Indicate(bars, color=C_S, scale_factor=1.15), run_time=0.9)
        self.wipe(self.strip)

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
                       stage(dec_cells, "decoder weights", xs[1], y2))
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
            stage(probe_icon, "probe readings", xs[2] - 2.35, y_in, size=20),
            stage(weight_cells((0.85, 0.3, 0.6, 0.15, 0.7), cols=5), "new weights", xs[2],
                  y_in, size=20),
            stage(inputs_icon(1.3, 0.7), "every input", xs[2] + 2.35, y_in, size=20),
        )
        inner_arrows = chain(inner, y_in)
        a_ab = chain(outer, y2)[0]
        a_bw = flow_arrow([outer[1].get_right()[0] + 0.1, y2 + 0.3, 0],
                          [wide.get_left()[0], y2 + 0.3, 0])
        title = T("A Meta Universal Approximation Theorem", size=40).move_to(DOWN * 3.4)

        with self.voice(
            "That gives the classical recipe, wrapped in one more layer. A target "
            "operation goes in. One set of decoder weights comes out. Those serve every "
            "subject and every request. And the weights they write serve every input."
        ) as v:
            self.play(Transform(self.strip, row1), FadeIn(tag1), run_time=1.3)
            v.until(0.25)
            self.play(FadeIn(tag2), FadeIn(outer[0], shift=UP * 0.15), run_time=0.8)
            v.until(0.42)
            self.play(GrowArrow(a_ab), FadeIn(outer[1], shift=UP * 0.15), run_time=0.8)
            v.until(0.6)
            self.play(GrowArrow(a_bw), FadeIn(wide), FadeIn(wide_lab), FadeIn(inner[0]),
                      run_time=1.0)
            v.until(0.8)
            self.play(GrowArrow(inner_arrows[0]),
                      TransformFromCopy(self.strip[0][1], inner[1]), run_time=1.0)
            self.play(GrowArrow(inner_arrows[1]),
                      TransformFromCopy(self.strip[0][2], inner[2]), run_time=1.0)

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

        yes = T("what it can do", size=32, color=C_OK).move_to([-2.6, -2.45, 0])
        no = T("the laws it obeys", size=32, color=C_S).move_to([2.9, -2.45, 0])
        with self.voice(
            "The rest of this video takes those one at a time, following the paper "
            "section by section: first what becomes possible, then the laws it obeys."
        ) as v:
            v.until(0.62)
            self.play(FadeIn(yes, shift=UP * 0.1), run_time=0.7)
            v.until(0.82)
            self.play(FadeIn(no, shift=UP * 0.1), run_time=0.7)
        self.wait(0.3)
        self.wipe(run_time=0.9)
