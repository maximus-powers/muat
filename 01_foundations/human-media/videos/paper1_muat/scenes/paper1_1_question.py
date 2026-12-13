"""Paper 1 film, part 1: the question.

Source: `05_papers/paper1_muat/main.tex`, abstract, section 1 and the first half of
section 2 (realization map, equivalence of weights, the two evaluations, the edit
criterion). The curve fitted in the classical recap is a least-squares fit computed
here; the network cards in the second scene are schematic.
"""
from paper1_kit import *

TOLERANCES = (0.2, 0.08, 0.03)
UNITS = {"A": (1.5, -0.3, 0.8), "B": (-1.0, 0.7, 0.6)}   # (in, bias, out) per hidden unit
UNIT_COLOR = {"A": TEAL_C, "B": C_ALT}


def target(x):
    return 0.55 + 0.25 * np.sin(5.5 * x - 0.8) + 0.11 * np.sin(12.5 * x + 0.4)


@cache
def sigmoid_fit(n: int):
    """Least-squares output weights for n logistic ridge units with fixed inner weights.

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


def two_unit(x: float) -> float:
    return sum(o * relu(w * x + b) for w, b, o in UNITS.values())


class Main(SilentScene):
    def construct(self):
        self.title()
        self.chapter(1, "The question")
        self.classical()
        self.one_level_up()
        self.why_functions()

    def title(self):
        ttl = T("A Meta Universal Approximation Theorem", size=54)
        rule = Line(LEFT * 2.4, RIGHT * 2.4, color=C_S, stroke_width=3)
        sub = T("the paper in pictures", size=30, color=C_DIM)
        VGroup(ttl, rule, sub).arrange(DOWN, buff=0.4)
        self.play(Write(ttl), Create(rule), run_time=1.8)
        self.play(FadeIn(sub, shift=UP * 0.2), run_time=0.7)
        self.wait(2.2)
        self._marks.append(self.now() - 0.05)
        self.wipe()

    # ------------------------------------------------------------- classical recap
    def classical(self):
        ax = axes([0, 1, 0.5], [0, 1.2, 0.4], 7.4, 3.9, places=1, xplaces=1)
        ax.move_to(LEFT * 2.3 + DOWN * 0.2)
        xl = M("x", size=28, color=C_DIM).next_to(ax.x_axis.get_end(), RIGHT, buff=0.12)
        quant = M(r"\forall f", r"\quad\forall\epsilon", r"\quad\exists\,\theta",
                  r"\quad\forall x", r":\quad\bigl|R(\theta)(x)-f(x)\bigr|<\epsilon", size=36)
        quant.set_color(GREY_D).move_to(UP * 3.0 + RIGHT * 0.9)
        f_curve = ax.plot(target, x_range=[0, 1, 0.005], color=WHITE, stroke_width=4)
        f_lab = M("f", size=32).next_to(ax.c2p(1, target(1.0)), RIGHT, buff=0.15)
        plan = [(eps, units_for(eps)) for eps in TOLERANCES]

        def tube(eps):
            return band(ax, lambda x: target(x) - eps, lambda x: target(x) + eps, 0, 1,
                        C_OK, 0.2).set_z_index(-1)

        def fitted(n):
            return ax.plot(sigmoid_fit(n)[0], x_range=[0, 1, 0.005], color=C_W,
                           stroke_width=3.5)

        def readout(eps, n):
            tol = VGroup(T("tolerance", size=24, color=C_DIM),
                         M(rf"\epsilon={eps:g}", size=36, color=C_OK)).arrange(DOWN, buff=0.14)
            units = VGroup(T("hidden units", size=24, color=C_DIM),
                           M(str(n), size=36, color=C_W)).arrange(DOWN, buff=0.14)
            return VGroup(tol, units).arrange(DOWN, buff=0.55).move_to(RIGHT * 5.0 + DOWN * 0.1)

        eps, n = plan[0]
        tb, fit, rd = tube(eps), fitted(n), readout(eps, n)
        self.cap("Universal approximation, the classical version.", Create(ax), FadeIn(xl),
                 FadeIn(quant), run_time=1.2)
        self.cap(r"Fix a function $f$ and a tolerance $\epsilon$.")
        self.play(Create(f_curve), FadeIn(f_lab), quant[0].animate.set_color(WHITE),
                  run_time=1.6)
        self.play(FadeIn(tb), FadeIn(rd[0]), quant[1].animate.set_color(C_OK), run_time=1.0)
        self.cap("Then choose the weights of a network.")
        self.play(Create(fit), FadeIn(rd[1]), quant[2].animate.set_color(C_W), run_time=1.8)

        self.cap(r"One set of weights has to serve every input $x$.")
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
        self.play(xt.animate.set_value(1.0), quant[3].animate.set_color(WHITE),
                  run_time=3.2, rate_func=linear)
        scan.clear_updaters()
        self.play(FadeOut(scan), quant[4].animate.set_color(WHITE), run_time=0.6)

        self.cap("A tighter tolerance takes more units.")
        for eps, n in plan[1:]:
            new_rd = readout(eps, n)
            self.play(Transform(tb, tube(eps)), Transform(fit, fitted(n)), FadeOut(rd),
                      FadeIn(new_rd), run_time=1.5)
            rd = new_rd
            self.wait(0.9)
        self.wipe()

    # ---------------------------------------------------------------- one level up
    def one_level_up(self):
        subjects = [(0.9, 0.7), (0.45, -0.5), (1.3, 1.5)]
        raise_by, yr, pw, ph = 0.6, (0.0, 1.25), 2.0, 1.1

        def kinked(k1, k2):
            return lambda x: 0.15 + k1 * relu(x - 0.25) - k2 * relu(x - 0.65)

        def card(title, color, center):
            box = RoundedRectangle(width=2.5, height=3.1, corner_radius=0.14,
                                   stroke_color=GREY_D, stroke_width=1.5,
                                   fill_color="#141a22", fill_opacity=1.0).move_to(center)
            name = T(title, size=22, color=C_DIM).next_to(box, UP, buff=0.14)
            icon = net_icon(color=color).scale(0.85).move_to(box.get_center() + UP * 0.8)
            rule = Line(box.get_left() + RIGHT * 0.2, box.get_right() + LEFT * 0.2,
                        color=GREY_D, stroke_width=1).shift(DOWN * 0.02)
            return VGroup(box, name, icon, rule), box.get_center() + DOWN * 0.82

        def at(center, fn, x):
            return center + np.array([pw * (x - 0.5), ph * (fn(x) / yr[1] - 0.5), 0.0])

        def curves(k):
            k1, k2 = subjects[k]
            f, g = kinked(k1, k2), kinked(k1 + raise_by, k2)

            def out(x):
                return g(x) + 0.03 * np.sin(9 * x + k)

            subj = mini_curve(f, pw, ph, y_range=yr, color=WHITE).shift(c_subj)
            dots = VGroup(*[Dot(at(c_subj, f, x), radius=0.075, color=C_S).set_z_index(3)
                            for x in (0.45, 0.9)])
            goal = DashedVMobject(mini_curve(g, pw, ph, y_range=yr, color=C_EDIT,
                                             stroke=3).shift(c_recv), num_dashes=22)
            tube = Polygon(
                *[at(c_recv, lambda x: g(x) + 0.09, x) for x in np.linspace(0, 1, 41)],
                *[at(c_recv, lambda x: g(x) - 0.09, x) for x in np.linspace(1, 0, 41)],
                stroke_width=0, fill_color=C_OK, fill_opacity=0.22).set_z_index(-1)
            made = mini_curve(out, pw, ph, y_range=yr, color=C_W).shift(c_recv)
            return subj, dots, goal, tube, made

        y0 = 0.3
        subj_card, c_subj = card("subject network", WHITE, [-5.45, y0, 0])
        recv_card, c_recv = card("receiving network", C_W, [5.45, y0, 0])
        subj, dots, goal, tube, made = curves(0)
        read = chip(r"\bigl(f(p_1),\,f(p_2)\bigr)", color=C_S, size=30, pad=0.45, height=0.85,
                    math=True).move_to([-2.55, y0, 0])
        read[1].set_color(C_S)
        dec_box = RoundedRectangle(width=1.7, height=1.4, corner_radius=0.14, stroke_color=WHITE,
                                   stroke_width=2.5, fill_color="#141a22",
                                   fill_opacity=1.0).move_to([0.35, y0, 0])
        dec = VGroup(dec_box, M("H", size=46).move_to(dec_box),
                     T("one fixed map", size=20, color=C_DIM).next_to(dec_box, DOWN, buff=0.14))
        req = chip("request $q$", color=C_EDIT, size=26).move_to([0.35, 2.1, 0])
        req[1].set_color(C_EDIT)
        cells = VGroup(*[
            Square(side_length=0.27, stroke_color=C_W, stroke_width=1.5, fill_color=C_W,
                   fill_opacity=op) for op in (0.85, 0.3, 0.6, 0.15, 0.7)
        ]).arrange(DOWN, buff=0.07).move_to([2.6, y0, 0])
        weights = VGroup(cells, T("weights", size=20, color=C_DIM).next_to(cells, DOWN, buff=0.14))
        arrows = VGroup(
            flow_arrow(subj_card[0].get_right(), read.get_left()),
            flow_arrow(read.get_right(), dec_box.get_left()),
            flow_arrow(req.get_bottom(), dec_box.get_top(), color=C_EDIT),
            flow_arrow(dec_box.get_right(), cells.get_left()),
            flow_arrow(cells.get_right(), recv_card[0].get_left()),
        )
        quant = M(r"\forall\epsilon", r"\quad\exists H", r"\quad\forall\,\text{subject}",
                  r"\quad\forall q", r"\quad\forall x", size=36)
        quant.set_color(GREY_D).move_to(UP * 3.05 + RIGHT * 1.9)
        crit = M(r"\bigl\|\,", r"R_*", r"\bigl(H(", r"S(f)", r",", r"q", r")\bigr)-", r"T_q f",
                 r"\,\bigr\|_D<", r"\epsilon", size=38).move_to(DOWN * 2.2)
        for i, c in ((1, C_W), (3, C_S), (5, C_EDIT), (7, C_EDIT), (9, C_OK)):
            crit[i].set_color(c)
        goal_lab = M(r"T_q f", size=26, color=C_EDIT).next_to(recv_card[0], RIGHT, buff=0.0)
        goal_lab.move_to(at(c_recv, kinked(1.5, 0.7), 0.5) + UP * 0.38 + LEFT * 0.3)

        self.cap("One level up. The object handed to us is itself a network.",
                 FadeIn(subj_card), run_time=1.0)
        self.play(Create(subj), run_time=1.0)
        self.cap("We may evaluate its function at two points. Nothing more.")
        self.play(LaggedStart(*[FadeIn(d, scale=2.5) for d in dots], lag_ratio=0.4),
                  run_time=1.0)
        self.play(GrowArrow(arrows[0]), FadeIn(read, shift=RIGHT * 0.2), run_time=1.0)
        self.cap(r"A request $q$ names the change we want.", FadeIn(req, shift=DOWN * 0.2))
        self.play(FadeIn(recv_card[0]), FadeIn(recv_card[1]), FadeIn(recv_card[3]),
                  Create(goal), FadeIn(goal_lab), run_time=1.4)
        self.cap("One fixed map must turn these into weights for a second network.")
        self.play(FadeIn(dec), GrowArrow(arrows[1]), GrowArrow(arrows[2]), run_time=1.0)
        self.play(GrowArrow(arrows[3]),
                  LaggedStart(*[FadeIn(c, shift=RIGHT * 0.15) for c in cells], lag_ratio=0.15),
                  FadeIn(weights[1]), run_time=1.1)
        self.play(GrowArrow(arrows[4]), FadeIn(recv_card[2]), run_time=0.9)
        self.cap("Its function must match the requested edit within the tolerance,")
        self.play(FadeIn(tube), Create(made), run_time=1.4)
        self.play(Write(crit), run_time=1.6)
        self.cap("for every subject, every request and every input.", FadeIn(quant))
        self.play(LaggedStart(*[q.animate.set_color(WHITE) for q in quant], lag_ratio=0.35),
                  run_time=2.0)
        for k in (1, 2):
            n_subj, n_dots, n_goal, n_tube, n_made = curves(k)
            self.play(Transform(subj, n_subj), Transform(dots, n_dots), Transform(goal, n_goal),
                      Transform(tube, n_tube), Transform(made, n_made),
                      goal_lab.animate.set_opacity(0.0), run_time=1.3)
            self.wait(0.7)
        self.wipe()

    # ------------------------------------------------- why observe the function
    def why_functions(self):
        pin, pout = np.array([-6.1, 0.55, 0]), np.array([-3.3, 0.55, 0])
        spot = {"A": np.array([-4.7, 1.55, 0]), "B": np.array([-4.7, -0.45, 0])}
        hid = {k: Circle(radius=0.27, stroke_color=UNIT_COLOR[k], stroke_width=3,
                         fill_color=UNIT_COLOR[k], fill_opacity=0.4).move_to(spot[k])
               for k in UNITS}
        ends = VGroup(*[Circle(radius=0.2, stroke_color=WHITE, stroke_width=2.5,
                               fill_color=BG, fill_opacity=1.0).move_to(p) for p in (pin, pout)])
        end_labs = VGroup(M("x", size=28, color=C_DIM).next_to(ends[0], DOWN, buff=0.15),
                          M("f(x)", size=28, color=C_DIM).next_to(ends[1], DOWN, buff=0.15))
        edges = always_redraw(lambda: VGroup(*[
            Line(end, hid[k].get_center(), buff=0.27, color=UNIT_COLOR[k], stroke_width=3)
            for k in UNITS for end in (pin, pout)
        ]))

        cols = (-1.55, -0.45, 0.65)
        row_y = {"A": 1.0, "B": 0.1}

        def row(key):
            box = RoundedRectangle(width=3.5, height=0.72, corner_radius=0.1,
                                   stroke_color=UNIT_COLOR[key], stroke_width=2,
                                   fill_color=UNIT_COLOR[key], fill_opacity=0.14)
            box.move_to([-0.45, 0, 0])
            nums = VGroup(*[M(f"{val:g}", size=32).move_to([x, 0, 0])
                            for x, val in zip(cols, UNITS[key])])
            return VGroup(box, nums).shift(UP * row_y[key])

        rows = {k: row(k) for k in UNITS}
        head = VGroup(*[T(name, size=22, color=C_DIM).move_to([x, 1.72, 0])
                        for x, name in zip(cols, ("in", "bias", "out"))])
        theta = VGroup(T("weight array", size=24, color=C_DIM), M(r"\theta", size=34))
        theta.arrange(RIGHT, buff=0.2).move_to([-0.45, 2.4, 0])
        theta2 = M(r"\theta'", size=34).move_to(theta[1], aligned_edge=LEFT)

        ax = axes([0, 1, 0.5], [0, 1, 0.5], 3.7, 2.5, places=1, xplaces=1)
        ax.move_to(RIGHT * 4.45 + UP * 0.65)
        curve = polyline(ax, [(x, two_unit(x)) for x in (0.0, 0.2, 0.7, 1.0)], color=WHITE,
                         stroke_width=4)
        probes = VGroup(*[Dot(ax.c2p(x, two_unit(x)), radius=0.09, color=C_S).set_z_index(3)
                          for x in (0.1, 0.9)])
        reads = M(rf"f(p_1)={two_unit(0.1):.2f}", r"\qquad", rf"f(p_2)={two_unit(0.9):.2f}",
                  size=28, color=C_S).next_to(ax, DOWN, buff=0.4)
        same = T("unchanged", size=24, color=C_OK).next_to(ax, UP, buff=0.2)
        law = M(r"R(\theta)=R(\theta')", r"\quad\Longrightarrow\quad",
                r"S\bigl(R(\theta)\bigr)=S\bigl(R(\theta')\bigr)", size=36).move_to(DOWN * 2.25)
        law[2].set_color(C_S)

        self.cap("Why observe the function, and not the weights?",
                 FadeIn(ends), FadeIn(end_labs), FadeIn(hid["A"]), FadeIn(hid["B"]),
                 FadeIn(edges), run_time=1.0)
        self.play(FadeIn(theta), FadeIn(head), FadeIn(rows["A"], shift=UP * 0.1),
                  FadeIn(rows["B"], shift=UP * 0.1), run_time=1.0)
        self.play(Create(ax), Create(curve), run_time=1.2)
        self.play(FadeIn(probes, scale=2.0), FadeIn(reads), run_time=0.8)
        self.cap("Swap two hidden units. The weight array changes.")
        self.play(
            hid["A"].animate(path_arc=PI * 0.7).move_to(spot["B"]),
            hid["B"].animate(path_arc=PI * 0.7).move_to(spot["A"]),
            rows["A"].animate(path_arc=PI * 0.5).shift(DOWN * 0.9),
            rows["B"].animate(path_arc=PI * 0.5).shift(UP * 0.9),
            Transform(theta[1], theta2), run_time=2.2)
        self.cap("The function does not. Neither do its two evaluations.")
        flash = curve.copy().set_color(C_OK).set_stroke(width=8)
        self.play(ShowPassingFlash(flash, time_width=0.5), FadeIn(same), run_time=1.6)
        self.play(Indicate(probes, color=C_S, scale_factor=1.5), Indicate(reads, color=C_S,
                                                                          scale_factor=1.08),
                  run_time=1.2)
        self.cap("Evaluations mean the same for every network computing this function.")
        self.play(Write(law), run_time=1.8)
        self.cap("Whether two of them are enough depends on the family.")
        self.wipe(run_time=1.0)
