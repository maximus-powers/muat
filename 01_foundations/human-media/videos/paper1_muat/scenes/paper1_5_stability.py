"""Section 4.1: quantization and protected sequential edits.

Source: the subsection "Quantization and Protected Sequential Edits" with its
paragraphs on sequential edits, protected directions and the cost of exact
protection. Weights in one grid cell round to the
same stored value; the change a probe sees is the rounding error measured along that
probe, so (1/4, -1/4) rounds to zero unseen by the probe (1, 1). The maps
A(x, y) = (x + 1, y) and B(x, y) = (x, y + x) give different results in the two
orders. For unit vectors with overlap c, the smallest edit that changes one by delta
and leaves the other alone has squared size delta^2 / (1 - c^2).

The sample weights in the first scene and the turning probe are illustrations; the
probe keeps the length of (1, 1) as it turns.
"""
from paper1_kit import *

SAMPLES = ((0.25, -0.25), (-0.3, 0.2), (0.1, 0.38), (0.8, 0.3), (1.25, -0.3),
           (-0.7, -0.75), (-1.2, -1.3))
WEIGHTS = np.array([0.25, -0.25])


def turned_probe(degrees: float) -> np.ndarray:
    """A probe of the length of (1, 1), pointing at the given angle."""
    angle = np.deg2rad(degrees)
    return np.sqrt(2.0) * np.array([np.cos(angle), np.sin(angle)])


class Main(NarratedScene):
    section = "4.1"

    def construct(self):
        self.enter_section(
            "Section four: what closing that square makes possible in practice, and the "
            "operating laws that govern it, in three parts: composing and protecting "
            "updates, scaling with behavior instead of parameter count, and the exact "
            "conditions that synthesis requires.", after="3")
        self.promise()
        self.grid()
        self.one_cell()
        self.order()
        self.protection()

    # --------------------------------------------------------- the third capability
    def promise(self):
        goal = VGroup(T("change a model", size=46, color=C_EDIT),
                      T("and protect the rest", size=46, color=C_OK)).arrange(DOWN, buff=0.3)
        goal.move_to([0, 1.0, 0])
        laws = VGroup(chip("law 1: quantization", color=C_S, size=28, pad=0.6, height=0.8),
                      chip("law 2: edits in sequence", color=C_S, size=28, pad=0.6,
                           height=0.8)).arrange(RIGHT, buff=0.6).move_to([0, -1.3, 0])
        with self.voice(
            "First, you can update one behavior of a model while keeping everything else "
            "you care about protected. That's the third capability from our opening, and "
            "making it work cleanly in weight space comes down to two exact laws."
        ) as v:
            self.play(FadeIn(goal[0], shift=UP * 0.12), run_time=0.8)
            v.until("while keeping everything")
            self.play(FadeIn(goal[1], shift=UP * 0.12), run_time=0.8)
            v.until("comes down to two")
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in laws],
                                  lag_ratio=0.5), run_time=1.2)
        self.wipe()

    # ------------------------------------------------------------------- the grid
    def grid(self):
        self.beat("quantization: what rounding hides")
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
            "The first law is about quantization. When weights are stored on a discrete "
            "grid, rounding can collapse two different weight arrays onto the exact same "
            "point."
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
            "The second law is about composition, the heart of category theory. Each edit "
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
        self.leave(stay=True)
