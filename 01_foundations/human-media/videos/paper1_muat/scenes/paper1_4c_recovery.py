"""Section 4.3: when is a small receiver enough?

Source: the subsection "When is a small receiver enough?". If the subject is uniformly
within e of a combination of r features of size at most M, the panel matrix
G_ij = phi_j(p_i) has a left inverse L with Lambda = max_j sum_i |L_ji|, and each
reading is off by at most eta, then the receiver with coefficients L y is within
e + r M Lambda (eta + e) of the subject. The parameter space of the subject does not
enter, and the conditioning of the measured basis enters through Lambda. The
paragraph "Selecting a minimum-norm receiver": a fit w0 = G^T alpha of G w = y
satisfies |w|^2 = |w0|^2 + |w - w0|^2 for every other fit w, so it is the unique fit
of least Euclidean norm, the finite linear instance of the representer principle.

The conditioning scene is drawn for two features read at two probes, with panel
matrix ((1, c), (c, 1)), for which Lambda = 1 / (1 - c). The block of weights, the
three feature curves and the noise radius are illustrations.
"""
from paper1_kit import *

NOISE = 0.14                               # radius of the disc of reading errors drawn
FIT_ROW, FIT_VALUE = np.array([1.0, 2.0]), 2.5   # the one measurement of the last scene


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


def panel_matrix(overlap: float) -> np.ndarray:
    """Two features read at two probes: G = ((1, c), (c, 1))."""
    return np.array([[1.0, overlap], [overlap, 1.0]])


class Main(NarratedScene):
    section = "4.3"

    def construct(self):
        self.next_subsection(
            "Third question: when is a small receiver enough? The answer has nothing to "
            "do with how many weights the subject has.")
        self.rank()
        self.conditioning()
        self.min_norm()

    # --------------------------------------------------- a few features, many weights
    def rank(self):
        self.beat("a subject near the span of a few features")
        rng = np.random.default_rng(8)
        grid = weight_grid(rng.dirichlet(2.0 * np.ones(1024)), 2.6, [-5.0, 0.45, 0])
        grid_lab = lines(["the subject:", "any number of weights"], size=22).next_to(
            grid, DOWN, buff=0.22)
        near = M(r"f", r"\ \approx\ ", "c_1", r"\varphi_1", "+", "c_2", r"\varphi_2", "+", "c_3",
                 r"\varphi_3", size=44).move_to([1.4, 2.0, 0])
        for k in (2, 5, 8):
            near[k].set_color(C_W)
        within = T("uniformly within $e$", size=22, color=C_DIM).next_to(near, DOWN, buff=0.18)
        shapes = (lambda x: 0.5 + 0.4 * np.sin(3.1 * x), lambda x: 0.5 + 0.4 * np.cos(5.2 * x),
                  lambda x: 0.15 + 0.7 * x)
        feats = VGroup()
        for k, fn in enumerate(shapes):
            box = card(2.1, 1.35).move_to([-1.0 + 2.4 * k, 0.1, 0])
            feats.add(VGroup(box, mini_curve(fn, 1.6, 0.8, color=WHITE, stroke=3).move_to(box),
                             M(rf"\varphi_{k + 1}", size=26, color=C_DIM).next_to(box, DOWN,
                                                                                 buff=0.12)))
        behaves = flow_arrow(grid.get_right() + RIGHT * 0.15, feats[0][0].get_left() + LEFT * 0.15)
        needs = VGroup(chip("the receiver needs $r$ coefficients", color=C_W, size=26, pad=0.6,
                            height=0.8),
                       chip("probes read them, if the panel separates the features",
                            color=C_S, size=26, pad=0.6, height=0.8))
        needs.arrange(DOWN, buff=0.3).move_to([1.4, -2.3, 0])

        with self.voice(
            "Suppose the subject's behavior is close to a combination of a few known "
            "features: within e of a sum of r of them. Then it does not matter whether "
            "the subject has a thousand weights or a billion. The receiver only needs r "
            "coefficients, and probes can read them off, provided the features look "
            "different enough at the probe points."
        ) as v:
            v.until("a few known features")
            self.play(LaggedStart(*[FadeIn(f, shift=UP * 0.1) for f in feats], lag_ratio=0.3),
                      run_time=1.3)
            v.until("within e of a sum")
            self.play(Write(near), FadeIn(within), run_time=1.3)
            v.until("a thousand weights or a billion")
            self.play(FadeIn(grid), FadeIn(grid_lab), GrowArrow(behaves), run_time=1.0)
            v.until("The receiver only needs")
            self.play(FadeIn(needs[0], shift=UP * 0.1), run_time=0.7)
            v.until("and probes can read them")
            self.play(FadeIn(needs[1], shift=UP * 0.1), run_time=0.7)
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------------ the bound, and Lambda
    def conditioning(self):
        self.beat("the recovery bound")
        bound = M(r"\text{error}", r"\ \le\ ", "e", "+", "r", r"\,M", r"\,\Lambda", r"\,(",
                  r"\eta", "+", "e", ")", size=46).move_to([-2.6, 2.35, 0])
        bound[6].set_color(C_BAD)
        bound[8].set_color(C_S)
        frame = boxed(bound, buff=0.2)
        key = VGroup(
            T("$e$: how far the subject is from the features", size=22, color=C_DIM),
            T("$r$, $M$: how many features, and how large", size=22, color=C_DIM),
            T(r"$\eta$: noise in a reading", size=22, color=C_S),
            T(r"$\Lambda$: how well the panel separates the features", size=22, color=C_BAD),
        ).arrange(DOWN, buff=0.13, aligned_edge=LEFT).move_to([3.6, 2.2, 0])

        over = ValueTracker(0.2)
        unit, lc, rc = 1.5, np.array([-4.6, -1.5, 0.0]), np.array([0.2, -1.2, 0.0])

        def gram() -> np.ndarray:
            return panel_matrix(over.get_value())

        def lam() -> float:
            return row_sum_norm(np.linalg.inv(gram()))

        base = VGroup(Line(lc + LEFT * 0.3, lc + RIGHT * 2.1, color=GREY_D, stroke_width=2),
                      Line(lc + DOWN * 0.3, lc + UP * 2.1, color=GREY_D, stroke_width=2))
        cross = VGroup(Line(rc + LEFT * 2.0, rc + RIGHT * 2.0, color=GREY_D, stroke_width=2),
                       Line(rc + DOWN * 1.6, rc + UP * 1.6, color=GREY_D, stroke_width=2))
        heads = VGroup(
            lines(["what two probes read", "of two features"], size=22, color=C_DIM).move_to(
                lc + np.array([0.9, 2.6, 0.0])),
            lines(["the recovered coefficients,", "under the same noise"], size=22,
                  color=C_DIM).move_to(rc + UP * 2.1))

        def moving():
            g = gram()
            cols = VGroup(*[Arrow(lc, lc + unit * np.array([g[0, j], g[1, j], 0.0]), buff=0,
                                  color=color, stroke_width=5, tip_length=0.2)
                            for j, color in ((0, TEAL_C), (1, C_ALT))])
            inv = np.linalg.inv(g)
            ring = [rc + np.array([*(inv @ (NOISE * np.array([np.cos(t), np.sin(t)]))), 0.0])
                    for t in np.linspace(0, TAU, 73)]
            cloud = Polygon(*ring, stroke_color=C_BAD, stroke_width=3, fill_color=C_BAD,
                            fill_opacity=0.25)
            return VGroup(cols, cloud)

        picture = always_redraw(moving)
        disc = Circle(radius=NOISE, stroke_color=C_S, stroke_width=3, fill_color=C_S,
                      fill_opacity=0.25).move_to(lc + np.array([1.7, 1.75, 0.0]))
        disc_lab = T("noise", size=20, color=C_S).next_to(disc, RIGHT, buff=0.12)
        col_l, col_r = 3.0, 6.6
        rows_y = (-0.6, -1.4)
        labels = VGroup(
            T("overlap of the features", size=24, color=C_DIM).move_to([col_l, rows_y[0], 0],
                                                                       aligned_edge=LEFT),
            T(r"the constant $\Lambda$", size=24, color=C_BAD).move_to([col_l, rows_y[1], 0],
                                                                       aligned_edge=LEFT))

        def pinned(fn, yy, color):
            num = live_number(fn, places=2, size=32, color=color)
            num.add_updater(lambda d: d.move_to([col_r, yy, 0], aligned_edge=RIGHT))
            return num.move_to([col_r, yy, 0], aligned_edge=RIGHT)

        numbers = VGroup(pinned(over.get_value, rows_y[0], WHITE), pinned(lam, rows_y[1], C_BAD))
        moral = lines(["the number of weights of the subject", "is nowhere in this bound"],
                      size=24, color=C_OK, edge=LEFT).move_to([4.8, -2.6, 0])

        with self.voice(
            "The paper's bound makes this exact. The error is at most e, plus a term that "
            "multiplies the noise and the mismatch by three things: the number of "
            "features, their size, and a constant, Lambda, that measures how well the "
            "panel separates them."
        ) as v:
            v.until("The error is at most e")
            self.play(Write(bound), run_time=1.6)
            self.play(Create(frame), FadeIn(key[0]), FadeIn(key[2]), run_time=0.8)
            v.until("the number of features")
            self.play(FadeIn(key[1]), Indicate(VGroup(bound[4], bound[5]), color=WHITE,
                                               scale_factor=1.25), run_time=0.9)
            v.until("and a constant, Lambda")
            self.play(FadeIn(key[3]), Indicate(bound[6], color=C_BAD, scale_factor=1.3),
                      run_time=0.9)

        with self.voice(
            "Watch what Lambda does. When two features give nearly the same readings, the "
            "panel can barely tell them apart, and the same small noise in the readings "
            "swings the recovered coefficients wildly. The size of the subject never "
            "enters this bound. The conditioning of the panel does."
        ) as v:
            self.play(FadeIn(base), FadeIn(cross), FadeIn(heads), FadeIn(picture),
                      FadeIn(disc), FadeIn(disc_lab), FadeIn(labels), FadeIn(numbers),
                      run_time=1.1)
            v.until("When two features give nearly")
            self.play(over.animate.set_value(0.9), run_time=max(3.0, v.left() - 5.0),
                      rate_func=smooth)
            v.until("The size of the subject never")
            self.play(FadeIn(moral, shift=UP * 0.1), run_time=0.8)
        for sub in (*picture.get_family(), *numbers.get_family()):
            sub.clear_updaters()
        self.wait(0.3)
        self.wipe()

    # --------------------------------------------------------- the smallest of the fits
    def min_norm(self):
        self.beat("selecting a minimum-norm receiver")
        unit, origin = 1.25, np.array([-4.3, -1.6, 0.0])
        along = np.array([FIT_ROW[1], -FIT_ROW[0]]) / np.linalg.norm(FIT_ROW)
        smallest = min_norm_fit(FIT_ROW[None, :], [FIT_VALUE])
        slide = ValueTracker(1.5)

        def at(w):
            return origin + unit * np.array([w[0], w[1], 0.0])

        def other() -> np.ndarray:
            return smallest + slide.get_value() * along

        frame = VGroup(Line(at((-1.6, 0)), at((3.0, 0)), color=GREY_D, stroke_width=2),
                       Line(at((0, -0.5)), at((0, 2.9)), color=GREY_D, stroke_width=2))
        plane_lab = T("two weights of a linear receiver", size=22, color=C_DIM).next_to(
            frame, DOWN, buff=0.15)
        fits = Line(at(smallest - 2.3 * along), at(smallest + 2.3 * along), color=C_S,
                    stroke_width=4)
        fits_lab = T("every fit of the readings", size=22, color=C_S).next_to(
            at(smallest - 2.3 * along), UP, buff=0.15).shift(RIGHT * 0.9)
        home = Dot(origin, radius=0.08, color=C_DIM).set_z_index(3)
        best = VGroup(Arrow(origin, at(smallest), buff=0, color=C_OK, stroke_width=6,
                            tip_length=0.22),
                      Dot(at(smallest), radius=0.1, color=C_OK).set_z_index(4))
        best_lab = T("the smallest fit $w_0$", size=22, color=C_OK).next_to(at(smallest), UR,
                                                                           buff=0.12)
        square = Square(side_length=0.2, color=C_OK, stroke_width=2.5)
        square.rotate(np.arctan2(smallest[1], smallest[0]))
        square.move_to(at(smallest - 0.08 * smallest / np.linalg.norm(smallest) + 0.08 * along))

        def moving():
            w = other()
            return VGroup(
                Arrow(origin, at(w), buff=0, color=C_ALT, stroke_width=5, tip_length=0.2),
                Line(at(smallest), at(w), color=C_BAD, stroke_width=6),
                Dot(at(w), radius=0.1, color=C_ALT).set_z_index(4))

        picture = always_redraw(moving)
        col_l, col_r = 0.6, 6.5
        rows_y = (1.5, 0.75, 0.0)
        labels = VGroup(*[T(text, size=24, color=color).move_to([col_l, yy, 0],
                                                                aligned_edge=LEFT)
                          for text, color, yy in zip(
                              (r"another fit: $\|w\|^2$", r"the smallest: $\|w_0\|^2$",
                               r"the step between them: $\|w-w_0\|^2$"),
                              (C_ALT, C_OK, C_BAD), rows_y)])

        def pinned(fn, yy, color):
            num = live_number(fn, places=2, size=30, color=color)
            num.add_updater(lambda d: d.move_to([col_r, yy, 0], aligned_edge=RIGHT))
            return num.move_to([col_r, yy, 0], aligned_edge=RIGHT)

        numbers = VGroup(
            pinned(lambda: float(np.dot(other(), other())), rows_y[0], C_ALT),
            pinned(lambda: float(np.dot(smallest, smallest)), rows_y[1], C_OK),
            pinned(lambda: float(slide.get_value() ** 2), rows_y[2], C_BAD))
        law = M(r"\|w\|^{2}", "=", r"\|w_0\|^{2}", "+", r"\|w-w_0\|^{2}", size=40)
        law.move_to([(col_l + col_r) / 2, -1.0, 0])
        law[0].set_color(C_ALT)
        law[2].set_color(C_OK)
        law[4].set_color(C_BAD)
        law_frame = boxed(law, buff=0.2)
        notes = VGroup(
            T("the finite, linear case of the representer principle", size=22, color=C_DIM),
            T("it works because this fiber is flat", size=22, color=C_OK),
            lines(["a curved fiber, as in section 4.1,", "can refuse every continuous choice"],
                  size=22, color=C_BAD, edge=LEFT),
        ).arrange(DOWN, buff=0.16, aligned_edge=LEFT).move_to([(col_l + col_r) / 2, -2.65, 0])

        with self.voice(
            "And when many weight settings fit the same readings, a linear receiver "
            "offers a canonical choice. The fits form a flat set, here a line, and the "
            "one closest to the origin is the smallest. Pythagoras says why it is unique: "
            "every other fit is the smallest one plus a step along the line, and that "
            "step only adds length."
        ) as v:
            self.play(Create(frame), FadeIn(plane_lab), FadeIn(home), run_time=0.9)
            v.until("The fits form a flat set")
            self.play(Create(fits), FadeIn(fits_lab), run_time=0.9)
            v.until("and the one closest")
            self.play(GrowArrow(best[0]), FadeIn(best[1]), FadeIn(best_lab), Create(square),
                      run_time=1.0)
            v.until("every other fit is")
            self.play(FadeIn(picture), FadeIn(labels), FadeIn(numbers), run_time=0.9)
            self.play(Write(law), Create(law_frame), run_time=1.2)
            self.play(slide.animate.set_value(-1.4), run_time=max(1.5, v.left() - 0.3),
                      rate_func=smooth)

        with self.voice(
            "This is the finite, linear case of the representer principle from kernel "
            "methods. It works because this fiber is flat. A curved fiber, like the "
            "circle of section four point one, can refuse every continuous choice."
        ) as v:
            self.play(FadeIn(notes[0]), slide.animate.set_value(0.9), run_time=1.2)
            v.until("It works because")
            self.play(FadeIn(notes[1]), run_time=0.6)
            v.until("A curved fiber")
            self.play(FadeIn(notes[2]), run_time=0.6)
        for sub in (*picture.get_family(), *numbers.get_family()):
            sub.clear_updaters()
        self.wait(0.4)
        self.leave(stay=True)
