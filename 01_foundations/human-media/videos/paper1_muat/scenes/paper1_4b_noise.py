"""Section 4.2: what does noise cost?

Source: the subsection "What does noise cost?". The tube estimate: with exact weights
that are L_w-Lipschitz in the readings, a receiver that is L_R-Lipschitz in its weights
and a decoder with weight error at most e, readings within eta give realized error at
most L_R (L_w eta + e). Readings at distance at most 2 eta share their midpoint as an
admissible noisy reading, so every deterministic prediction has error at least half
the separation of the two targets on one subject. For f_b(x) = tanh(bx) the readings
of f_b and f_2b at a probe p differ by at most 2 exp(-2bp), while the two functions
differ by tanh 2 - tanh 1 > 1/5 at the input 1/b.

The paragraphs "Rounding and protected observations", "Sequential edits and protected
directions", "Cost of exact protection" and "Composition across two stages": weights
in one grid cell round to the same stored value, and the change a probe sees is the
rounding error measured along that probe, so (1/4, -1/4) rounds to zero unseen by the
probe (1, 1). The maps A(x, y) = (x + 1, y) and B(x, y) = (x, y + x) give different
results in the two orders. For unit vectors with overlap c, the smallest edit that
changes one by delta and leaves the other alone has squared size delta^2 / (1 - c^2).
Two approximate stages have error at most eps_2 + L_g eps_1, and that bound is
attained.

The sample weights, the turning probe (which keeps the length of (1, 1)) and the
lengths of the bars in the first and last scenes are illustrations.
"""
from paper1_kit import *

SAMPLES = ((0.25, -0.25), (-0.3, 0.2), (0.1, 0.38), (0.8, 0.3), (1.25, -0.3),
           (-0.7, -0.75), (-1.2, -1.3))
WEIGHTS = np.array([0.25, -0.25])
PROBE_AT = 1.0                             # the probe of the saturation scene


def turned_probe(degrees: float) -> np.ndarray:
    """A probe of the length of (1, 1), pointing at the given angle."""
    angle = np.deg2rad(degrees)
    return np.sqrt(2.0) * np.array([np.cos(angle), np.sin(angle)])


class Main(NarratedScene):
    section = "4.2"

    def construct(self):
        self.next_subsection(
            "Second question: what does noise cost? Readings are never exact, stored "
            "weights get rounded, and edits get stacked. Each has a price, and the paper "
            "computes it.")
        self.tube()
        self.saturation()
        self.grid()
        self.one_cell()
        self.order()
        self.protection()
        self.cascade()

    # ----------------------------------------------- how far noise travels, and a floor
    def tube(self):
        self.beat("the tube estimate and the noise floor")
        y = 2.15
        steps = VGroup(*[chip(text, color=color, size=24, pad=0.5, height=0.72,
                              text_color=color)
                         for text, color in (("noisy readings", C_S), ("weights", C_W),
                                             ("realized function", WHITE))])
        steps.arrange(RIGHT, buff=1.7).move_to([0, y, 0])
        arrows = VGroup(*[flow_arrow(a.get_right(), b.get_left())
                          for a, b in itertools.pairwise(steps)])
        gains = VGroup(M(r"\times L_w", size=28, color=C_DIM).next_to(arrows[0], UP, buff=0.08),
                       M(r"\times L_R", size=28, color=C_DIM).next_to(arrows[1], UP, buff=0.08))
        bound = M(r"\text{error}", r"\ \le\ ", "L_R", r"\,\bigl(", "L_w", r"\,\eta", "+", "e",
                  r"\bigr)", size=44).move_to([0, 0.85, 0])
        bound[5].set_color(C_S)
        frame = boxed(bound, buff=0.2)
        own = T("$e$: the decoder's own error in the weights", size=22, color=C_DIM)
        own.next_to(frame, RIGHT, buff=0.4)
        VGroup(bound, frame, own).move_to([0, 0.85, 0])

        line_y, eta = -1.55, 1.15
        z1, z2 = -4.3, -4.3 + 2 * eta
        axis = Line([-6.3, line_y, 0], [-0.4, line_y, 0], color=C_DIM, stroke_width=2)
        axis_lab = T("readings", size=22, color=C_DIM).next_to(axis, DOWN, buff=0.75)
        truth = VGroup(Dot([z1, line_y, 0], radius=0.1, color=WHITE),
                       Dot([z2, line_y, 0], radius=0.1, color=C_ALT)).set_z_index(3)
        names = VGroup(T("subject 1", size=22).next_to(truth[0], DOWN, buff=0.22),
                       T("subject 2", size=22, color=C_ALT).next_to(truth[1], DOWN, buff=0.22))
        reach = VGroup(*[Rectangle(width=2 * eta, height=0.36, stroke_width=0, fill_color=C_S,
                                   fill_opacity=0.22).move_to([z, line_y, 0])
                         for z in (z1, z2)])
        reach_lab = M(r"\pm\eta", size=28, color=C_S).next_to(reach[0], UP, buff=0.1)
        shared = Dot([(z1 + z2) / 2, line_y, 0], radius=0.12, color=C_S).set_z_index(4)
        shared_lab = T("one noisy reading for both", size=22, color=C_S).next_to(
            shared, UP, buff=0.5)
        tx, t1, t2 = 1.5, -0.75, -2.65
        post = Line([tx, t1 + 0.25, 0], [tx, t2 - 0.25, 0], color=C_DIM, stroke_width=2)
        goals = VGroup(Dot([tx, t1, 0], radius=0.1, color=WHITE),
                       Dot([tx, t2, 0], radius=0.1, color=C_ALT)).set_z_index(3)
        goal_labs = VGroup(T("target 1", size=22).next_to(goals[0], LEFT, buff=0.2),
                           T("target 2", size=22, color=C_ALT).next_to(goals[1], LEFT, buff=0.2))
        guess = Dot([tx, (t1 + t2) / 2, 0], radius=0.11, color=C_W).set_z_index(4)
        halves = VGroup(*[DoubleArrow([tx + 0.35, (t1 + t2) / 2, 0], [tx + 0.35, t, 0], buff=0,
                                      color=C_BAD, stroke_width=3, tip_length=0.12,
                                      max_tip_length_to_length_ratio=0.3) for t in (t1, t2)])
        floor = lines(["any answer is off by at least", "half the distance between the targets"],
                      size=22, color=C_BAD, edge=LEFT).next_to(halves, RIGHT, buff=0.2)

        with self.voice(
            "Noise travels through two maps: from readings to weights, and from weights "
            "to the function. Each can stretch it. If the right weights move at most L w "
            "times as fast as the readings, and the receiver at most L R times as fast as "
            "its weights, then noise of size eta reaches the output multiplied by at "
            "most those two factors."
        ) as v:
            v.until("from readings to weights")
            self.play(FadeIn(steps[0]), GrowArrow(arrows[0]), FadeIn(steps[1]), run_time=0.9)
            v.until("and from weights")
            self.play(GrowArrow(arrows[1]), FadeIn(steps[2]), run_time=0.8)
            v.until("If the right weights move")
            self.play(FadeIn(gains[0], shift=UP * 0.1), run_time=0.6)
            v.until("and the receiver at most")
            self.play(FadeIn(gains[1], shift=UP * 0.1), run_time=0.6)
            v.until("then noise of size eta")
            self.play(Write(bound), run_time=1.5)
            self.play(Create(frame), FadeIn(own), run_time=0.7)

        with self.voice(
            "There is also a floor that no decoder escapes. If two subjects have "
            "readings within two eta of each other, noise can make them produce the very "
            "same reading. Whatever the decoder answers there, it is off by at least "
            "half the distance between their targets, for one of the two."
        ) as v:
            v.until("If two subjects have readings")
            self.play(Create(axis), FadeIn(axis_lab), FadeIn(truth, scale=2.0), FadeIn(names),
                      run_time=1.0)
            self.play(FadeIn(reach), FadeIn(reach_lab), run_time=0.8)
            v.until("the very same reading")
            self.play(FadeIn(shared, scale=2.0), FadeIn(shared_lab), run_time=0.8)
            v.until("Whatever the decoder answers")
            self.play(Create(post), FadeIn(goals, scale=2.0), FadeIn(goal_labs),
                      FadeIn(guess, scale=2.0), run_time=1.0)
            v.until("it is off by at least")
            self.play(GrowFromCenter(halves[0]), GrowFromCenter(halves[1]), FadeIn(floor),
                      run_time=0.9)
        self.wait(0.3)
        self.wipe()

    # --------------------------------------------------- a probe that stops reading
    def saturation(self):
        self.beat("saturation at a fixed probe")
        steep = ValueTracker(1.0)
        ax = axes([0, 2, 1], [0, 1, 1], 6.4, 3.6).move_to([-3.2, -0.2, 0])
        x_lab = T("input", size=22, color=C_DIM).next_to(ax.c2p(2, 0), RIGHT, buff=0.15)

        def moving():
            b = steep.get_value()
            xs = np.linspace(0, 2, 161)
            one = polyline(ax, [(x, float(np.tanh(b * x))) for x in xs], color=WHITE,
                           stroke_width=4)
            two = polyline(ax, [(x, float(np.tanh(2 * b * x))) for x in xs], color=C_ALT,
                           stroke_width=4)
            near = Line(ax.c2p(1 / b, float(np.tanh(1.0))), ax.c2p(1 / b, float(np.tanh(2.0))),
                        color=C_BAD, stroke_width=6).set_z_index(3)
            seen = VGroup(Dot(ax.c2p(PROBE_AT, float(np.tanh(b * PROBE_AT))), radius=0.08,
                              color=C_S),
                          Dot(ax.c2p(PROBE_AT, float(np.tanh(2 * b * PROBE_AT))), radius=0.08,
                              color=C_S)).set_z_index(4)
            return VGroup(one, two, near, seen)

        picture = always_redraw(moving)
        probe = DashedLine(ax.c2p(PROBE_AT, 0), ax.c2p(PROBE_AT, 1.08), color=C_S,
                           stroke_width=2, dash_length=0.07)
        probe_lab = T("the probe", size=22, color=C_S).next_to(ax.c2p(PROBE_AT, 1.08), UP,
                                                               buff=0.08)
        key = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.45, color=WHITE, stroke_width=4),
                   T(r"$\tanh(bx)$", size=24)).arrange(RIGHT, buff=0.14),
            VGroup(Line(ORIGIN, RIGHT * 0.45, color=C_ALT, stroke_width=4),
                   T(r"$\tanh(2bx)$: twice as steep", size=24, color=C_ALT)).arrange(
                       RIGHT, buff=0.14)).arrange(RIGHT, buff=0.5)
        key.next_to(ax, DOWN, buff=0.7)

        col_l, col_r = 1.3, 6.5
        rows_y = (1.55, 0.7, -0.15, -1.0)
        labels = VGroup(*[T(text, size=24, color=color).move_to([col_l, yy, 0],
                                                                aligned_edge=LEFT)
                          for text, color, yy in zip(
                              ("steepness $b$", "difference near zero, at $x=1/b$",
                               "difference at the probe", r"its bound, $2e^{-2b}$"),
                              (C_DIM, C_BAD, C_S, C_DIM), rows_y)])

        def pinned(fn, yy, color, places):
            num = live_number(fn, places=places, size=30, color=color)
            num.add_updater(lambda d: d.move_to([col_r, yy, 0], aligned_edge=RIGHT))
            return num.move_to([col_r, yy, 0], aligned_edge=RIGHT)

        numbers = VGroup(
            pinned(steep.get_value, rows_y[0], WHITE, 1),
            pinned(lambda: float(np.tanh(2.0) - np.tanh(1.0)), rows_y[1], C_BAD, 3),
            pinned(lambda: tanh_probe_gap(steep.get_value(), PROBE_AT), rows_y[2], C_S, 4),
            pinned(lambda: saturation_bound(steep.get_value(), PROBE_AT), rows_y[3], C_DIM, 4))
        moral = lines(["noise smaller than that bound already hides the difference:",
                       "where you probe matters as much as how precisely"], size=22,
                      color=WHITE, edge=LEFT).move_to([(col_l + col_r) / 2, -2.35, 0])

        with self.voice(
            "Noise costs the most where the subject saturates. Take a hyperbolic tangent "
            "unit and compare it with one twice as steep. Close to zero there is always "
            "an input where the two differ by more than one fifth. But at a fixed probe, "
            "the difference shrinks exponentially as the unit gets steeper."
        ) as v:
            v.until("Take a hyperbolic tangent unit")
            self.play(Create(ax), FadeIn(x_lab), FadeIn(picture), FadeIn(key), FadeIn(labels[0]),
                      FadeIn(numbers[0]), run_time=1.2)
            v.until("Close to zero there is always")
            self.play(FadeIn(labels[1]), FadeIn(numbers[1]), run_time=0.7)
            v.until("But at a fixed probe")
            self.play(Create(probe), FadeIn(probe_lab), FadeIn(labels[2]), FadeIn(numbers[2]),
                      FadeIn(labels[3]), FadeIn(numbers[3]), run_time=0.9)
            self.play(steep.animate.set_value(4.0), run_time=max(2.0, v.left() - 0.3),
                      rate_func=smooth)

        with self.voice(
            "So a tiny amount of noise at that probe makes the two indistinguishable, "
            "while the functions themselves stay well apart. A saturated probe reads "
            "almost nothing: where you probe matters as much as how precisely."
        ) as v:
            v.until("A saturated probe reads")
            self.play(FadeIn(moral, shift=UP * 0.1), run_time=0.8)
        for sub in (*picture.get_family(), *numbers.get_family()):
            sub.clear_updaters()
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------------------- the grid
    def grid(self):
        self.beat("rounding and protected observations")
        unit, center = 1.5, np.array([-3.3, -0.3, 0.0])

        def at(w):
            return center + unit * np.array([w[0], w[1], 0.0])

        edges = (-1.5, -0.5, 0.5, 1.5)
        borders = VGroup(
            *[Line(at((k, -1.5)), at((k, 1.5)), color=GREY_D, stroke_width=2) for k in edges],
            *[Line(at((-1.5, k)), at((1.5, k)), color=GREY_D, stroke_width=2) for k in edges])
        nodes = VGroup(*[Dot(at((i, j)), radius=0.06, color=C_DIM)
                         for i in (-1, 0, 1) for j in (-1, 0, 1)])
        dots = VGroup(*[Dot(at(w), radius=0.095, color=C_W).set_z_index(3) for w in SAMPLES])
        stored = [round_to_grid(np.array(w)) for w in SAMPLES]
        distinct = len({tuple(s) for s in stored})
        plane_lab = T("two weights of a network", size=24, color=C_DIM)
        plane_lab.next_to(borders, DOWN, buff=0.25)

        notes = VGroup(
            VGroup(Dot(radius=0.095, color=C_W), T("weights as trained", size=28)),
            VGroup(Dot(radius=0.06, color=C_DIM), T("values that can be stored", size=28)),
        )
        for n in notes:
            n.arrange(RIGHT, buff=0.3)
        notes.arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to([3.5, 1.2, 0])
        tally = VGroup(
            T(f"{len(SAMPLES)} different weight pairs", size=30),
            T(f"{distinct} stored pairs", size=30, color=C_BAD),
        ).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([3.5, -1.0, 0])

        with self.voice(
            "Rounding is a kind of noise too, applied to the weights. When weights are "
            "stored on a discrete grid, rounding can collapse two different weight arrays "
            "onto the exact same point."
        ) as v:
            v.until("When weights are stored")
            self.play(Create(borders), FadeIn(nodes), FadeIn(plane_lab), FadeIn(notes[1]),
                      run_time=1.1)
            self.play(LaggedStart(*[FadeIn(d, scale=2.0) for d in dots], lag_ratio=0.1),
                      FadeIn(notes[0]), FadeIn(tally[0]), run_time=1.1)
            v.until("rounding can collapse")
            self.play(*[d.animate.move_to(at(s)) for d, s in zip(dots, stored)],
                      run_time=1.5)
            self.play(FadeIn(tally[1]), run_time=0.6)
        self.wipe()

    # --------------------------------------------------- what a probe sees of it
    def one_cell(self):
        side, center = 4.6, np.array([-3.5, -0.3, 0.0])

        def at(w):
            return center + side * np.array([w[0], w[1], 0.0])

        cell = Square(side_length=side, color=GREY_D, stroke_width=2, fill_color=PANEL,
                      fill_opacity=1.0).move_to(center)
        cell_lab = T("one grid cell, magnified", size=24, color=C_DIM).next_to(cell, DOWN,
                                                                               buff=0.22)
        node = Dot(center, radius=0.09, color=C_DIM).set_z_index(3)
        node_lab = T("stored: $(0,\\ 0)$", size=24, color=C_DIM).next_to(node, LEFT, buff=0.25)
        w_dot = Dot(at(WEIGHTS), radius=0.11, color=C_W).set_z_index(4)
        w_lab = T("trained: $(\\frac14,\\ -\\frac14)$", size=24, color=C_W)
        w_lab.next_to(w_dot, DL, buff=0.1)
        error = Arrow(at(WEIGHTS), center, buff=0.13, color=C_BAD, stroke_width=4,
                      tip_length=0.2)
        error_lab = T("rounding", size=22, color=C_BAD).move_to(at(WEIGHTS / 2) + UR * 0.38)

        with self.voice(
            "Whether that rounding actually hurts depends on where you probe. Imagine two "
            "weights at plus one quarter and minus one quarter, both of which round to "
            "zero."
        ) as v:
            self.play(FadeIn(cell), FadeIn(cell_lab), FadeIn(node), run_time=0.9)
            v.until("Imagine two weights")
            self.play(FadeIn(w_dot, scale=2.0), FadeIn(w_lab), run_time=0.8)
            v.until("both of which round")
            self.play(GrowArrow(error), FadeIn(error_lab), FadeIn(node_lab), run_time=0.9)

        angle = ValueTracker(45.0)

        def direction() -> np.ndarray:
            a = np.deg2rad(angle.get_value())
            return np.array([np.cos(a), np.sin(a), 0.0])

        def probe_marks():
            d = direction()
            foot = center + side * float(np.dot(WEIGHTS, d[:2])) * d
            out = VGroup(
                Line(center - 2.25 * d, center + 2.25 * d, color=C_S, stroke_width=1.5,
                     stroke_opacity=0.5),
                Arrow(center, center + 1.9 * d, buff=0, color=C_S, stroke_width=5,
                      tip_length=0.22))
            if np.linalg.norm(foot - center) > 0.02:     # the shadow of the rounding error
                out.add(Line(center, foot, color=C_BAD, stroke_width=9).set_z_index(2))
            if np.linalg.norm(foot - at(WEIGHTS)) > 0.1:
                out.add(DashedLine(at(WEIGHTS), foot, color=C_DIM, stroke_width=2,
                                   dash_length=0.07))
            return out

        marks = always_redraw(probe_marks)
        col_l, col_r = 0.55, 6.6
        ys = (1.35, 0.6, -0.15)
        labels = VGroup(*[T(text, size=26, color=C_DIM).move_to([col_l, y, 0],
                                                                aligned_edge=LEFT)
                          for text, y in zip(("reading before rounding",
                                              "reading after rounding",
                                              "change the probe sees"), ys)])

        def pinned(fn, y, color):
            num = live_number(fn, places=2, size=34, color=color)
            num.add_updater(lambda d: d.move_to([col_r, y, 0], aligned_edge=RIGHT))
            return num.move_to([col_r, y, 0], aligned_edge=RIGHT)

        def probe():
            return turned_probe(angle.get_value())

        before = pinned(lambda: float(np.dot(WEIGHTS, probe())), ys[0], WHITE)
        after = pinned(lambda: float(np.dot(round_to_grid(WEIGHTS), probe())), ys[1], WHITE)
        seen = pinned(lambda: observed_error(WEIGHTS, probe()), ys[2], C_BAD)
        probe_lab = T("a probe that adds the two weights", size=26, color=C_S)
        probe_lab.move_to([(col_l + col_r) / 2, 2.35, 0])
        turned_lab = T("the same probe, turned", size=26, color=C_S).move_to(probe_lab)

        with self.voice(
            "If your probe input simply adds those two weights together, the answer was "
            "zero before rounding and it's still zero afterward, so that probe is totally "
            "blind to the error. Rotate the probe direction, though, and the rounding "
            "error jumps right out."
        ) as v:
            self.play(FadeIn(marks), FadeIn(probe_lab), run_time=0.9)
            v.until("the answer was zero")
            self.play(FadeIn(labels[0]), FadeIn(before), run_time=0.6)
            v.until("and it's still zero")
            self.play(FadeIn(labels[1]), FadeIn(after), run_time=0.6)
            v.until("so that probe is")
            self.play(FadeIn(labels[2]), FadeIn(seen), run_time=0.6)
            v.until("Rotate the probe")
            self.play(FadeOut(probe_lab), FadeIn(turned_lab),
                      angle.animate.set_value(-45.0), run_time=2.4)

        rules = VGroup(
            T("the grid decides which weights collide", size=28),
            T("the probes decide which collisions show", size=28, color=C_S),
        ).arrange(DOWN, buff=0.28).move_to([(col_l + col_r) / 2, -1.9, 0])
        with self.voice(
            "In short, the quantization grid decides which internal weight coordinates "
            "collide, while your choice of probes decides which collisions remain visible "
            "from outside."
        ) as v:
            self.play(FadeIn(rules[0], shift=UP * 0.12), run_time=0.7)
            v.until("while your choice of probes")
            self.play(FadeIn(rules[1], shift=UP * 0.12), run_time=0.7)
        for m in (marks, before, after, seen):
            m.clear_updaters()
        self.wipe()

    # --------------------------------------------------------------- order of edits
    def order(self):
        self.beat("sequential edits and protected directions")
        unit = 1.7
        start = np.zeros(2)
        after_a = edit_shift(start)
        a_then_b = edit_shear(after_a)
        after_b = edit_shear(start)
        b_then_a = edit_shift(after_b)

        def panel(origin, title):
            def at(p):
                return origin + unit * np.array([p[0], p[1], 0.0])

            frame = VGroup(
                Line(at((-0.25, 0)), at((1.6, 0)), color=GREY_D, stroke_width=2),
                Line(at((0, -0.25)), at((0, 1.45)), color=GREY_D, stroke_width=2))
            lifts = VGroup(*[Arrow(at((x, 0)), at(edit_shear(np.array([x, 0.0]))), buff=0,
                                   color=C_EDIT, stroke_width=3, tip_length=0.14,
                                   stroke_opacity=0.3).set_opacity(0.3)
                             for x in (0.5, 1.0)])
            name = T(title, size=30).move_to(at((0.7, 1.85)))
            home = Dot(at(start), radius=0.1, color=WHITE).set_z_index(4)
            return at, VGroup(frame, lifts, name, home)

        at_l, left = panel(np.array([-5.4, -1.45, 0.0]), "A, then B")
        at_r, right = panel(np.array([1.5, -1.45, 0.0]), "B, then A")

        def step(at, p, q, color):
            return Arrow(at(p), at(q), buff=0.12, color=color, stroke_width=6,
                         tip_length=0.22)

        l_a = step(at_l, start, after_a, C_W)
        l_b = step(at_l, after_a, a_then_b, C_EDIT)
        l_end = Dot(at_l(a_then_b), radius=0.12, color=C_EDIT).set_z_index(4)
        r_b = Circle(radius=0.26, color=C_EDIT, stroke_width=5).move_to(at_r(after_b))
        r_b_lab = T("nothing to lift here", size=22, color=C_EDIT)
        r_b_lab.next_to(r_b, DL, buff=0.08)
        r_a = step(at_r, after_b, b_then_a, C_W)
        r_end = Dot(at_r(b_then_a), radius=0.12, color=C_W).set_z_index(4)

        def ends(at, p):
            return T(f"ends at $({p[0]:g},\\ {p[1]:g})$", size=26).next_to(at(p), RIGHT,
                                                                          buff=0.3)

        l_lab, r_lab = ends(at_l, a_then_b), ends(at_r, b_then_a)
        legend = VGroup(T("A: shift right by one", size=26, color=C_W),
                        T("B: lift by the horizontal position", size=26, color=C_EDIT))
        legend.arrange(RIGHT, buff=0.9).move_to([0.6, 2.75, 0])
        verdict = T("the same two edits, two different results", size=30, color=C_BAD)
        verdict.move_to([0, -2.85, 0])

        with self.voice(
            "Edits compose, and composition is the heart of category theory. Each edit "
            "is an arrow from weight space back to itself, and when you stack edits, those "
            "arrows don't simply commute: applying edit A and then edit B can leave you "
            "with a different network than applying B and then A."
        ) as v:
            self.play(FadeIn(legend), FadeIn(left), FadeIn(right), run_time=1.0)
            v.until("applying edit A")
            self.play(GrowArrow(l_a), run_time=0.8)
            self.play(GrowArrow(l_b), run_time=0.8)
            self.play(FadeIn(l_end, scale=1.6), FadeIn(l_lab), run_time=0.5)
            v.until("than applying B")
            self.play(Create(r_b), FadeIn(r_b_lab), run_time=0.7)
            self.play(GrowArrow(r_a), run_time=0.8)
            self.play(FadeIn(r_end, scale=1.6), FadeIn(r_lab), FadeIn(verdict), run_time=0.6)
        self.wait(0.4)
        self.wipe()

    # ------------------------------------------------------ the price of protection
    def protection(self):
        self.beat("cost of exact protection")
        unit, origin = 1.5, np.array([-3.9, -2.35, 0.0])
        phi = ValueTracker(75.0)
        low = 17.0

        def u_dir() -> np.ndarray:
            a = np.deg2rad(phi.get_value())
            return np.array([np.cos(a), np.sin(a)])

        def overlap() -> float:
            return float(np.dot(u_dir(), [1.0, 0.0]))

        def at(p):
            return origin + unit * np.array([p[0], p[1], 0.0])

        v_vec = Arrow(origin, at((1, 0)), buff=0, color=C_OK, stroke_width=6, tip_length=0.22)
        v_lab = T("leave this alone", size=22, color=C_OK).next_to(at((1, 0)), DOWN, buff=0.2)
        no_touch = DashedLine(at((0, -0.3)), at((0, 3.6)), color=C_OK, stroke_width=2,
                              dash_length=0.09)

        def moving():
            u = u_dir()
            edit = min_norm_edit(u, [1.0, 0.0], 1.0)
            along = np.array([-u[1], u[0]])
            reach = u[0] / u[1]                 # where the line meets the smallest edit
            back = min(0.7, 0.9 * u[1] / u[0])  # stop short of the protected direction
            line = DashedLine(at(u - back * along), at(u + reach * along),
                              color=C_EDIT, stroke_width=2, dash_length=0.09)
            return VGroup(
                line,
                Arrow(origin, at(u), buff=0, color=C_EDIT, stroke_width=6, tip_length=0.22),
                Arrow(origin, at(edit), buff=0, color=WHITE, stroke_width=7, tip_length=0.24),
                Dot(at(edit), radius=0.09, color=WHITE),
            )

        picture = always_redraw(moving)
        def place_u(m):
            return m.next_to(at(u_dir()), UR, buff=0.1)

        def place_edit(m):
            return m.next_to(at(min_norm_edit(u_dir(), [1.0, 0.0], 1.0)), LEFT, buff=0.22)

        u_lab = place_u(T("change along this", size=22, color=C_EDIT))
        u_lab.add_updater(place_u)
        edit_lab = place_edit(T("smallest edit", size=22))
        edit_lab.add_updater(place_edit)

        ax = axes([0, 1, 0.5], [0, 12, 4], 4.5, 2.9, xplaces=1).move_to([3.9, 0.85, 0])
        x_lab = T("overlap of the two directions", size=22, color=C_DIM).next_to(
            ax, DOWN, buff=0.3)
        y_lab = T("cost", size=22, color=C_DIM).next_to(ax, UP, buff=0.15).shift(LEFT * 2.0)
        top = np.cos(np.deg2rad(low))
        cost_curve = ax.plot(protection_cost, x_range=[0, top, 0.004], color=WHITE,
                             stroke_width=3.5)
        wall = DashedLine(ax.c2p(1, 0), ax.c2p(1, 12), color=C_BAD, stroke_width=2.5)
        wall_lab = T("impossible", size=22, color=C_BAD).next_to(ax.c2p(1, 12), UP, buff=0.1)
        tracer = always_redraw(lambda: Dot(ax.c2p(overlap(), protection_cost(overlap())),
                                           radius=0.1, color=C_S).set_z_index(4))

        with self.voice(
            "On top of that, protecting existing behavior carries an exact geometric "
            "price. Suppose an update has to shift the model's output along one direction "
            "while leaving another direction completely unchanged."
        ) as v:
            v.until("Suppose an update")
            self.play(FadeIn(picture), FadeIn(u_lab), run_time=0.9)
            v.until("while leaving another")
            self.play(GrowArrow(v_vec), FadeIn(v_lab), Create(no_touch), run_time=1.0)
            self.play(FadeIn(edit_lab), run_time=0.5)

        with self.voice(
            "When those two directions sit far apart, a small weight update gets the job "
            "done. But as the directions rotate closer together, the smallest update that "
            "satisfies both constraints grows larger and larger without bound."
        ) as v:
            self.play(Create(ax), FadeIn(x_lab), FadeIn(y_lab), Create(cost_curve),
                      FadeIn(tracer), run_time=1.3)
            v.until("But as the directions")
            self.play(phi.animate.set_value(low), run_time=v.left() - 0.2,
                      rate_func=smooth)

        formula = M(r"\text{cost}", "=", r"\frac{\delta^{2}}{1-c^{2}}", size=48)
        formula.move_to([3.9, -2.45, 0])
        frame = boxed(formula, buff=0.25)
        with self.voice(
            "Its exact cost, the squared size of that smallest update, is delta squared "
            "divided by one minus c squared, where c measures the overlap between the two "
            "directions. Once they align completely, no update can satisfy both."
        ) as v:
            self.play(Write(formula), run_time=1.4)
            self.play(Create(frame), run_time=0.6)
            v.until("Once they align")
            self.play(Create(wall), FadeIn(wall_lab), run_time=0.9)
        for m in (picture, tracer, u_lab, edit_lab):
            m.clear_updaters()
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------- one stage feeds the next
    def cascade(self):
        self.beat("composition across two stages")
        y = 1.75
        stages = VGroup()
        for x, rows in ((-2.6, ["stage 1", r"error $\varepsilon_1$"]),
                        (2.6, ["stage 2", r"error $\varepsilon_2$, sensitivity $L_g$"])):
            text = lines(rows, size=24, color=WHITE)
            box = card(max(3.0, text.width + 0.6), 1.3, color=C_W, stroke=2.5)
            stages.add(VGroup(box.move_to([x, y, 0]), text.move_to([x, y, 0])))
        feed = VGroup(flow_arrow([-6.3, y, 0], stages[0][0].get_left()),
                      flow_arrow(stages[0][0].get_right(), stages[1][0].get_left()),
                      flow_arrow(stages[1][0].get_right(), [6.3, y, 0]))

        left, tall, unit, gain, own = -4.6, 0.5, 1.3, 2.6, 0.9
        ys = (0.1, -0.95)

        def bar(x0, length, yy, color):
            box = Rectangle(width=length, height=tall, stroke_width=0, fill_color=color,
                            fill_opacity=0.8)
            return box.move_to([x0, yy, 0], aligned_edge=LEFT)

        first = bar(left, unit, ys[0], C_BAD)
        first_lab = M(r"\varepsilon_1", size=30).next_to(first, LEFT, buff=0.2)
        grown = bar(left, unit * gain, ys[1], C_BAD)
        grown_lab = M(r"L_g\,\varepsilon_1", size=30).move_to(grown)
        added = bar(left + unit * gain, own, ys[1], C_EDIT)
        added_lab = M(r"\varepsilon_2", size=30).move_to(added)
        notes = VGroup(T("after stage 1", size=22, color=C_DIM).next_to(first, RIGHT, buff=0.3),
                       T("after stage 2", size=22, color=C_DIM).next_to(added, RIGHT, buff=0.3))
        total = M(r"\text{error after both}", r"\ \le\ ", r"\varepsilon_2", "+", r"L_g",
                  r"\,\varepsilon_1", size=42).move_to([-3.5, -2.35, 0])
        total[2].set_color(C_EDIT)
        total[5].set_color(C_BAD)
        frame = boxed(total, buff=0.2)
        facts = VGroup(
            T("attained: this is the true worst case", size=22, color=C_BAD),
            T("more stages: every later $L$ multiplies each early error", size=22),
            T("each output must stay in the next stage's certified domain", size=22,
              color=C_OK),
        ).arrange(DOWN, buff=0.2, aligned_edge=LEFT).next_to(frame, RIGHT, buff=0.45)

        with self.voice(
            "Last, chain two synthesized stages, feeding the output of one into the next. "
            "The second stage stretches the error of the first by its own sensitivity, "
            "then adds its own error on top. That bound is attained, so it is the true "
            "worst case."
        ) as v:
            v.until("chain two synthesized stages")
            self.play(FadeIn(stages), LaggedStart(*[GrowArrow(a) for a in feed],
                                                  lag_ratio=0.3), run_time=1.2)
            self.play(FadeIn(first), FadeIn(first_lab), FadeIn(notes[0]), run_time=0.7)
            v.until("The second stage stretches")
            self.play(TransformFromCopy(first, grown), FadeIn(grown_lab), run_time=1.1)
            v.until("then adds its own error")
            self.play(FadeIn(added, shift=LEFT * 0.2), FadeIn(added_lab), FadeIn(notes[1]),
                      run_time=0.8)
            self.play(Write(total), Create(frame), run_time=1.3)
            v.until("That bound is attained")
            self.play(FadeIn(facts[0], shift=LEFT * 0.1), run_time=0.6)

        with self.voice(
            "Over many stages, each early error gets multiplied by every sensitivity that "
            "follows it. And one condition has to hold throughout: each stage's output "
            "must stay inside the domain where the next stage's guarantee applies."
        ) as v:
            self.play(FadeIn(facts[1], shift=LEFT * 0.1), run_time=0.7)
            v.until("each stage's output must stay")
            self.play(FadeIn(facts[2], shift=LEFT * 0.1), run_time=0.7)
        self.wait(0.4)
        self.leave(stay=True)
