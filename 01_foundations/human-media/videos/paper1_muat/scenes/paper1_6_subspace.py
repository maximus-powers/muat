"""Section 4.2: behavioral complexity, subspaces, and scaling ratios.

Source: the subsection "Behavioral Complexity, Subspaces, and Scaling Ratios". Its
example is f(t) = (theta_1 + ... + theta_P) t on [0, 1], with the sum in [0, 1]. The
effective affine dimension of that family is one for every accuracy below 1/2, one
exact real evaluation at t = 1 returns the slope, and a binary description needs
ceil(log2(ceil(1 / (2 eps)))) bits for uniform error eps, whatever P is. Proposition
(a subspace floor): for a K-dimensional subspace of an N-dimensional weight space, some
standard basis vector is at squared distance at least 1 - K/N from it.

The weights drawn in the first scene are an arbitrary choice with sum 0.6, and the
subject marked on the bar of slopes has that slope. The cloud of models is schematic.
The floor is drawn for N = 2 and K = 1.
"""
from paper1_kit import *

SLOPE = 0.6                               # the sum of the weights in the example
COUNTS = (4, 64, 1024)                    # numbers of weights shown
TOLERANCES = ((0.25, r"\tfrac{1}{4}"), (0.125, r"\tfrac{1}{8}"), (0.0625, r"\tfrac{1}{16}"))


def line_basis(degrees: float) -> np.ndarray:
    """A basis (one column) of the line through the origin at this angle."""
    a = np.deg2rad(degrees)
    return np.array([[np.cos(a)], [np.sin(a)]])


def weight_grid(theta: np.ndarray, size: float, center) -> VGroup:
    """A square block of cells, one per weight, shaded by the weight's size."""
    n = round(float(np.sqrt(len(theta))))
    side = size / (1.25 * n - 0.25)
    top = float(np.max(theta))
    cells = VGroup(*[
        Square(side_length=side, stroke_color=C_W, stroke_width=1.5 if n <= 8 else 0.5,
               fill_color=C_W, fill_opacity=0.15 + 0.8 * float(w) / top) for w in theta
    ])
    return cells.arrange_in_grid(rows=n, cols=n, buff=0.25 * side).move_to(center)


def tally(label: str, value: str, color) -> VGroup:
    return VGroup(T(label, size=24, color=C_DIM), M(value, size=40, color=color)).arrange(
        DOWN, buff=0.14)


class Main(NarratedScene):
    section = "4.2"

    def construct(self):
        self.next_subsection(
            "That was the first part of section four: protecting behavior while you "
            "edit. Here is the second.")
        self.complexity()
        self.bits()
        self.shared()
        self.floor()
        self.ratios()

    # ----------------------------------------------- many weights, one degree of freedom
    def complexity(self):
        self.beat("degrees of freedom seen by probes")
        ask = VGroup(
            T("how much must a decoder learn about a subject?", size=34),
            T("it depends on the complexity of the behavior,", size=30, color=C_OK),
            T("which can be far smaller than the number of weights", size=30, color=C_W),
        ).arrange(DOWN, buff=0.4).move_to([0, 0.3, 0])
        formula = M(r"f(t)", "=", r"\bigl(", r"\theta_{1}+\theta_{2}+\cdots+\theta_{P}",
                    r"\bigr)", r"\,t", size=42).move_to([0.6, 2.55, 0])
        formula[3].set_color(C_W)

        rng = np.random.default_rng(8)
        spot, size = np.array([-4.5, -0.15, 0.0]), 2.8
        thetas = [rng.dirichlet(2.0 * np.ones(n)) * SLOPE for n in COUNTS]
        grid = weight_grid(thetas[0], size, spot)
        grid_lab = T("the weights", size=24, color=C_W).next_to(grid, UP, buff=0.22)
        add = flow_arrow(spot + RIGHT * 1.6, spot + RIGHT * 3.0)
        add_lab = T("add them up", size=22, color=C_DIM).next_to(add, UP, buff=0.1)
        slope_num = M(f"{sum_slope(thetas[0]):.2f}", size=44)
        slope_box = VGroup(T("slope", size=24, color=C_DIM), slope_num).arrange(DOWN, buff=0.14)
        slope_box.move_to(spot + RIGHT * 3.75)
        ax = axes([0, 1, 1], [0, 1, 1], 3.3, 2.8, numbers=False).move_to([4.2, -0.15, 0])
        ax_lab = T("input $t$", size=22, color=C_DIM).next_to(ax.c2p(1, 0), DOWN, buff=0.15)
        graph = Line(ax.c2p(0, 0), ax.c2p(1, sum_slope(thetas[0])), color=WHITE, stroke_width=5)
        draw = flow_arrow(slope_box.get_right() + RIGHT * 0.1, ax.get_left() + LEFT * 0.15)

        counts = [tally("weights", str(n), C_W) for n in COUNTS]
        freedom = tally("degrees of freedom in the behavior", "1", C_OK)
        needed = tally("probes needed", "1", C_S)
        VGroup(counts[0], freedom, needed).arrange(RIGHT, buff=1.0).move_to([0, -2.85, 0])
        for c in counts[1:]:
            c.move_to(counts[0])

        with self.voice(
            "Now the laws of scale. How much must a decoder learn about a subject? It "
            "depends on the complexity of the behavior, and that can be far smaller "
            "than the number of weights. Here is the paper's example: a model whose "
            "output is a straight line, with a slope equal to the sum of all of its "
            "weights."
        ) as v:
            v.until(0.08)
            self.play(FadeIn(ask[0], shift=UP * 0.12), run_time=0.8)
            v.until(0.25)
            self.play(FadeIn(ask[1], shift=UP * 0.12), run_time=0.7)
            v.until(0.38)
            self.play(FadeIn(ask[2], shift=UP * 0.12), run_time=0.7)
            v.until(0.54)
            self.play(FadeOut(ask), run_time=0.5)
            self.play(Write(formula), run_time=1.2)
            v.until(0.7)
            self.play(Create(ax), FadeIn(ax_lab), Create(graph), run_time=1.0)
            v.until(0.82)
            self.play(FadeIn(grid), FadeIn(grid_lab), FadeIn(counts[0]), run_time=0.8)
            self.play(GrowArrow(add), FadeIn(add_lab), FadeIn(slope_box), GrowArrow(draw),
                      run_time=0.9)

        probe = Dot(ax.c2p(1, SLOPE), radius=0.11, color=C_S).set_z_index(3)
        stem = DashedLine(ax.c2p(1, 0), ax.c2p(1, SLOPE), color=C_S, stroke_width=2)
        probe_lab = T("one probe", size=22, color=C_S).next_to(probe, UP, buff=0.15)
        with self.voice(
            "Give it four weights, or sixty-four, or more than a thousand. The behavior "
            "still has one degree of freedom, and one probe reads it exactly."
        ) as v:
            for k, until in ((1, 0.12), (2, 0.28)):
                v.until(until)
                new = weight_grid(thetas[k], size, spot)
                value = M(f"{sum_slope(thetas[k]):.2f}", size=44).move_to(slope_num)
                self.play(FadeOut(grid), FadeIn(new), FadeOut(counts[k - 1]),
                          FadeIn(counts[k]), FadeOut(slope_num), FadeIn(value), run_time=0.9)
                grid, slope_num = new, value
            flash = graph.copy().set_color(C_OK).set_stroke(width=9)
            self.play(ShowPassingFlash(flash, time_width=0.6), run_time=1.0)
            v.until(0.52)
            self.play(FadeIn(freedom, shift=UP * 0.12), run_time=0.7)
            v.until(0.78)
            self.play(Create(stem), FadeIn(probe, scale=2.0), FadeIn(probe_lab),
                      FadeIn(needed, shift=UP * 0.12), run_time=0.9)
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------- the same count, in bits
    def bits(self):
        self.beat(r"bits needed at resolution $\varepsilon$",
                  plain="bits needed at resolution epsilon")
        left, length, y, tall = -5.0, 10.0, 1.45, 0.9

        def at(slope: float) -> np.ndarray:
            return np.array([left + length * slope, y, 0.0])

        def cells(eps: float) -> VGroup:
            n, width, mids = slope_cells(eps), slope_bits(eps), slope_centers(eps)
            nearest = int(np.argmin(np.abs(mids - SLOPE)))
            out = VGroup()
            for k, mid in enumerate(mids):
                here = k == nearest
                box = Rectangle(width=length / n, height=tall, stroke_color=GREY_B,
                                stroke_width=2, fill_color=C_S if here else PANEL,
                                fill_opacity=0.35 if here else 1.0).move_to(at(mid))
                name = M(format(k, f"0{width}b"), size=30 if n <= 4 else 24,
                         color=C_S if here else C_DIM).move_to(box)
                out.add(VGroup(box, name))
            return out

        def readout(eps: float, tex: str) -> VGroup:
            row = VGroup(tally("tolerance", rf"\varepsilon={tex}", WHITE),
                         tally("cells", str(slope_cells(eps)), WHITE),
                         tally("bits to name one", str(slope_bits(eps)), C_S))
            return row.arrange(RIGHT, buff=1.4).move_to([0, -0.15, 0])

        bar = Rectangle(width=length, height=tall, stroke_color=GREY_B, stroke_width=2,
                        fill_color=PANEL, fill_opacity=1.0).move_to(at(0.5))
        ends = VGroup(M("0", size=28, color=C_DIM).next_to(at(0), DOWN, buff=tall / 2 + 0.12),
                      M("1", size=28, color=C_DIM).next_to(at(1), DOWN, buff=tall / 2 + 0.12))
        bar_lab = T("every slope the family allows", size=24, color=C_DIM)
        bar_lab.next_to(bar, UP, buff=0.5).align_to(bar, LEFT)
        subject = VGroup(
            T("the subject", size=22),
            Triangle(color=WHITE, fill_color=WHITE, fill_opacity=1.0).scale(0.11).rotate(PI),
        ).arrange(DOWN, buff=0.08)
        subject.next_to(at(SLOPE), UP, buff=tall / 2 + 0.06)

        eps, tex = TOLERANCES[0]
        grid, numbers = cells(eps), readout(eps, tex)
        formula = M(r"\text{bits needed}", "=", r"\left\lceil\log_{2}\left\lceil"
                    r"\frac{1}{2\varepsilon}\right\rceil\right\rceil", size=44)
        formula.move_to([-2.0, -1.75, 0])
        with self.voice(
            "If the readings have to travel as bits, there is a second count. Ask for "
            "the slope to within a tolerance, epsilon, and the possible behaviors fall "
            "into cells. To name a cell takes bits: one, then two, then three. Each time "
            "the tolerance halves, the price goes up by one bit."
        ) as v:
            self.play(FadeIn(bar), FadeIn(ends), FadeIn(bar_lab), FadeIn(subject),
                      run_time=1.0)
            v.until(0.26)
            self.play(FadeIn(grid), FadeIn(numbers[0]), FadeIn(numbers[1]), run_time=0.9)
            v.until(0.57)
            self.play(FadeIn(numbers[2], shift=UP * 0.1), run_time=0.6)
            for (eps, tex), until in zip(TOLERANCES[1:], (0.65, 0.72)):
                v.until(until)
                new_grid, new_numbers = cells(eps), readout(eps, tex)
                self.play(FadeOut(grid), FadeIn(new_grid), FadeOut(numbers),
                          FadeIn(new_numbers), run_time=0.7)
                grid, numbers = new_grid, new_numbers
            v.until(0.82)
            self.play(Write(formula), run_time=1.4)

        absent = T("the number of weights does not appear", size=26, color=C_OK)
        absent.next_to(formula, RIGHT, buff=0.7)
        name = T(r"this is the behavioral complexity $I_{\mathrm{beh}}(\varepsilon)$ of the "
                 "family, in bits", size=28, color=C_S).move_to([0, -2.95, 0])
        credit = T(r"the $\varepsilon$-entropy of Kolmogorov and Tikhomirov, 1959", size=20,
                   color=GREY_C).next_to(name, DOWN, buff=0.14)
        with self.voice(
            "That count is the behavioral complexity of the family, measured in bits. "
            "Here it depends only on the accuracy you ask for. The number of weights "
            "never enters."
        ) as v:
            self.play(FadeIn(name, shift=UP * 0.12), FadeIn(credit), run_time=0.8)
            v.until(0.7)
            self.play(FadeIn(absent, shift=LEFT * 0.12), run_time=0.7)
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------------- the hypothesis
    def shared(self):
        self.beat(r"receiving subspaces and the ratio $K/N$",
                  plain="receiving subspaces and the ratio K/N")
        center, tilt = np.array([-3.4, -0.25, 0.0]), np.deg2rad(28)
        along = np.array([np.cos(tilt), np.sin(tilt), 0.0])
        across = np.array([-np.sin(tilt), np.cos(tilt), 0.0])
        frame = VGroup(Line(center + LEFT * 2.7, center + RIGHT * 2.7, color=GREY_D,
                            stroke_width=2),
                       Line(center + DOWN * 2.3, center + UP * 2.3, color=GREY_D,
                            stroke_width=2))
        rng = np.random.default_rng(5)
        cloud = VGroup(*[
            Dot(center + a * along + b * across, radius=0.065, color=WHITE)
            for a, b in zip(rng.uniform(-2.3, 2.3, 28), rng.normal(0, 0.14, 28))
        ])
        sub = Line(center - 2.8 * along, center + 2.8 * along, color=C_W, stroke_width=5)
        sub_lab = T("a shared subspace", size=24, color=C_W).next_to(
            center + 2.8 * along, UP, buff=0.2).shift(LEFT * 0.9)
        cloud_lab = T("each dot: the weights of one trained model", size=22, color=C_DIM)
        cloud_lab.move_to(center + DOWN * 2.75)

        full = weight_cells([0.0] * 12, side=0.3, color=C_DIM, cols=2).move_to([2.9, -0.1, 0])
        few = weight_cells((0.85, 0.5, 0.7), side=0.3).move_to([5.3, -0.1, 0])
        arrow = flow_arrow(full.get_right() + RIGHT * 0.2, few.get_left() + LEFT * 0.2)
        full_lab = lines(["all $N$", "weights"], size=24).next_to(full, DOWN, buff=0.25)
        few_lab = lines(["$K$", "coordinates"], size=24).next_to(few, DOWN, buff=0.25)
        name = T("the universal weight subspace hypothesis", size=24).move_to([4.1, 2.45, 0])
        credit = T("Kaushik et al. 2025", size=20, color=GREY_C).next_to(name, DOWN, buff=0.14)

        with self.voice(
            "The same question can be asked on the writing side. Recent work on trained "
            "models proposes the universal weight subspace hypothesis: that their weights "
            "sit close to a shared subspace with far fewer dimensions. If so, a decoder "
            "could write a few coordinates in place of all of them."
        ) as v:
            self.play(Create(frame), run_time=0.7)
            v.until(0.14)
            self.play(LaggedStart(*[FadeIn(d, scale=2.0) for d in cloud], lag_ratio=0.04),
                      FadeIn(cloud_lab), run_time=1.5)
            v.until(0.32)
            self.play(FadeIn(name), FadeIn(credit), run_time=0.6)
            v.until(0.5)
            self.play(Create(sub), FadeIn(sub_lab), run_time=1.0)
            v.until(0.74)
            self.play(FadeIn(full), FadeIn(full_lab), run_time=0.7)
            self.play(GrowArrow(arrow), FadeIn(few), FadeIn(few_lab), run_time=0.9)
        self.wipe()

    # ------------------------------------------------------------------ the floor
    def floor(self):
        self.beat("Proposition: a subspace floor")
        unit, center = 2.3, np.array([-3.5, -0.75, 0.0])
        theta = ValueTracker(25.0)
        targets = (np.array([1.0, 0.0]), np.array([0.0, 1.0]))
        colors = (TEAL_C, C_ALT)

        def at(p):
            return center + unit * np.array([p[0], p[1], 0.0])

        def basis():
            return line_basis(theta.get_value())

        def missed(j: int) -> float:
            return float(basis_residuals(basis())[j])

        arrows = VGroup(*[Arrow(center, at(e), buff=0, color=c, stroke_width=6,
                                tip_length=0.22) for e, c in zip(targets, colors)])
        arrow_labs = VGroup(
            T("target 1", size=22, color=colors[0]).next_to(at(targets[0]), DOWN, buff=0.2),
            T("target 2", size=22, color=colors[1]).next_to(at(targets[1]), LEFT, buff=0.2))

        def moving():
            d = basis()[:, 0]
            out = VGroup(Line(at(-1.25 * d), at(1.25 * d), color=C_W, stroke_width=5))
            for e in targets:
                foot = float(np.dot(e, d)) * d
                if np.linalg.norm(e - foot) > 0.02:
                    out.add(Line(at(e), at(foot), color=C_BAD, stroke_width=6))
            return out

        picture = always_redraw(moving)
        def place_name(m):
            return m.next_to(at(1.25 * basis()[:, 0]), RIGHT, buff=0.15)

        sub_lab = place_name(T("the subspace", size=22, color=C_W))
        sub_lab.add_updater(place_name)

        left, length, rows = 2.3, 3.9, (1.55, 0.55)
        floor_value = 1 - 1 / 2                       # 1 - K/N with K = 1, N = 2

        def bar(j: int):
            def build():
                rect = Rectangle(width=max(length * missed(j), 0.02), height=0.42,
                                 stroke_width=0, fill_color=C_BAD, fill_opacity=0.85)
                rect.move_to([left, rows[j], 0], aligned_edge=LEFT)
                num = DecimalNumber(missed(j), num_decimal_places=2, font_size=28)
                return VGroup(rect, num.next_to(rect, RIGHT, buff=0.15))
            return always_redraw(build)

        bars = VGroup(bar(0), bar(1))
        bar_labs = VGroup(*[
            T(f"target {j + 1}", size=24, color=colors[j]).move_to([left - 0.25, rows[j], 0],
                                                                   aligned_edge=RIGHT)
            for j in (0, 1)])
        bars_title = T("how much of each target the subspace misses", size=24, color=C_DIM)
        bars_title.move_to([left + length / 2 - 0.4, 2.45, 0])
        mark_x = left + length * floor_value
        floor_line = DashedLine([mark_x, rows[0] + 0.5, 0], [mark_x, rows[1] - 0.5, 0],
                                color=WHITE, stroke_width=2.5)
        floor_lab = T("the floor", size=22).next_to(floor_line, DOWN, buff=0.1)

        formula = M(r"\text{missed}", r"\ \ge\ ", r"1-\frac{K}{N}", size=48)
        formula.move_to([left + length / 2 - 0.4, -1.75, 0])
        frame = boxed(formula, buff=0.25)
        here = T("here $K = 1$ and $N = 2$", size=22, color=C_DIM).next_to(frame, DOWN,
                                                                         buff=0.2)

        with self.voice(
            "The paper measures what that shortcut can cost. Keep K dimensions out of N, "
            "and some target direction is missed by at least one minus K over N."
        ) as v:
            self.play(FadeIn(arrows), FadeIn(arrow_labs), FadeIn(picture), FadeIn(sub_lab),
                      run_time=1.0)
            v.until(0.3)
            self.play(FadeIn(bars_title), FadeIn(bars), FadeIn(bar_labs), run_time=0.9)
            v.until(0.62)
            self.play(Write(formula), run_time=1.3)
            self.play(Create(frame), FadeIn(here), Create(floor_line), FadeIn(floor_lab),
                      run_time=0.9)

        with self.voice(
            "Rotate the subspace however you like. What one direction gains, another "
            "loses."
        ) as v:
            self.play(theta.animate.set_value(72.0), run_time=2.4)
            self.play(theta.animate.set_value(45.0), run_time=1.6)

        asks = VGroup(chip("which targets?", color=C_S, size=28, pad=0.6, height=0.8),
                      chip("in which coordinates?", color=C_S, size=28, pad=0.6, height=0.8))
        asks.arrange(RIGHT, buff=0.5).move_to([left + length / 2 - 0.4, -3.3, 0])
        with self.voice(
            "So a shared subspace is a saving only for targets that live near it. A "
            "claim of that kind has to say which targets, and in which coordinates."
        ) as v:
            self.play(FadeOut(here), run_time=0.4)
            v.until(0.55)
            self.play(FadeIn(asks[0], shift=UP * 0.12), run_time=0.6)
            v.until(0.78)
            self.play(FadeIn(asks[1], shift=UP * 0.12), run_time=0.6)
        for m in (picture, sub_lab, *bars):
            m.clear_updaters()
        self.wait(0.3)
        self.wipe()

    # ---------------------------------------------------------- the ratios of scale
    def ratios(self):
        self.beat("scaling ratios")
        def ratio(x, title, tex, rows, foot, foot_color):
            box = card(6.1, 3.3).move_to([x, 0.95, 0])
            head = T(title, size=28).move_to(box.get_top() + DOWN * 0.42)
            frac = M(tex, size=40).move_to(box.get_center() + LEFT * 1.85 + DOWN * 0.1)
            what = lines(rows, size=24, edge=LEFT).move_to(
                box.get_center() + RIGHT * 0.95 + DOWN * 0.1)
            note = T(foot, size=24, color=foot_color).move_to(box.get_bottom() + UP * 0.4)
            return VGroup(box, head, frac, what, note)

        behavior = ratio(-3.3, "behavior against model size",
                         r"\frac{d_{\mathrm{beh}}(\varepsilon)}{P}",
                         ["degrees of freedom in", "the behavior, per weight", "of the subject"],
                         "in the example: $1/P$", C_OK)
        written = ratio(3.3, "decoder output against receiver size", r"\frac{K}{N}",
                        ["coordinates the decoder", "writes, per weight", "of the receiver"],
                        "some target missed by $1-K/N$", C_BAD)
        with self.voice(
            "So two ratios govern scale. One is the complexity of the behavior against "
            "the size of the model. The other is K against N: the coordinates a decoder "
            "writes, against the weights it must set."
        ) as v:
            v.until(0.12)
            self.play(FadeIn(behavior, shift=UP * 0.12), run_time=0.9)
            v.until(0.5)
            self.play(FadeIn(written, shift=UP * 0.12), run_time=0.9)

        hope = lines(["if behavior stays simple while models grow, the information a decoder",
                      "needs is set by the behavior, not by the size"], size=28, color=WHITE)
        hope.move_to([0, -1.6, 0])
        ask = VGroup(T("?", size=34, color=C_S),
                     T("whether large trained models are like that: to be measured", size=26,
                       color=C_DIM)).arrange(RIGHT, buff=0.25).move_to([0, -2.85, 0])
        with self.voice(
            "If behavior stays simple while models grow, the information a decoder needs "
            "is set by the behavior, not by the size, and that holds even for a single "
            "very large model. Whether today's large models are like that is an "
            "empirical question. The theory says what to measure."
        ) as v:
            self.play(FadeIn(hope, shift=UP * 0.12), run_time=0.9)
            v.until(0.62)
            self.play(FadeIn(ask, shift=UP * 0.12), run_time=0.8)
        self.wait(0.4)
        self.leave(stay=True)
