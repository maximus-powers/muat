"""Section 3: constructive weight synthesis.

Source: the section "Constructive Weight Synthesis: A Meta Universal Approximation
Theorem". The two-ray family, its two probes and the request; the spline lemma (the
interpolant of r^2 with mesh 1/m lies within 1/(4m^2) of it); the theorem's bound
eta + 5/(4m^2) on the two rays; the corollary's order of choice; and the second family
with its protected inputs and its copy estimate 4 eta + 1/(8m^2), which holds when
both readings are within eta and the first reading is used as the request.

"Largest error found" is a maximum over a finite grid of subjects, requests and
inputs, so it is a lower estimate of the supremum that the bound controls.
"""
from paper1_kit import *

MESHES = (1, 2, 4, 8, 16)


def bound(m: int, eta: float = 0.0) -> float:
    return eta + 5 / (4 * m * m)


def square_gap(m: int) -> float:
    """Largest distance between the spline S_m and r^2 on [-1, 2], on a fine grid."""
    r = np.linspace(-1, 2, 96 * m + 1)
    return float(np.max(square_spline(m)(r) - r * r))


class Main(NarratedScene):
    section = "3"

    def construct(self):
        self.enter_section(
            "Section three: constructive weight synthesis. The readings are in hand. "
            "Can a decoder turn them into weights?", after="2")
        self.family()
        self.bending()
        self.statement()
        self.in_action()
        self.order()
        self.second_family()

    # ------------------------------------------------------------------ the family
    def family(self):
        self.beat("the first family: two rays")
        rays = Rays([-3.5, -1.0, 0], reach=3.3, rise=2.3)
        floor = rays.floor()
        u, v, q = ValueTracker(0.35), ValueTracker(0.6), 0.9
        fins = always_redraw(lambda: VGroup(rays.fin(2, 1 + v.get_value()),
                                            rays.fin(1, 1 + u.get_value())))
        d_labs = VGroup(
            T("direction 1", size=22, color=C_DIM).next_to(rays.p(1, 0.85), DOWN, buff=0.22),
            T("direction 2", size=22, color=C_DIM).next_to(rays.p(2, 1.0), DOWN, buff=0.22))

        sq = ParamSquare([4.2, 0.15, 0], side=2.8)
        sq_title = T("the family: one point per subject", size=24, color=C_DIM)
        sq_title.next_to(sq.box, UP, buff=0.3)
        sq_labs = VGroup(
            T("first coordinate", size=22, color=C_DIM).next_to(sq.box, DOWN, buff=0.2),
            T("second coordinate", size=22, color=C_DIM).rotate(PI / 2).next_to(
                sq.box, LEFT, buff=0.2))
        dot = always_redraw(lambda: Dot(sq.p(u.get_value(), v.get_value()), radius=0.1,
                                        color=WHITE).set_z_index(4))

        def probe_marks():
            out = VGroup()
            for ray, tr in ((1, u), (2, v)):
                tip = rays.tip(ray, 1 + tr.get_value())
                out.add(Line(rays.p(ray, 1), tip, color=C_S, stroke_width=4),
                        Dot(tip, radius=0.085, color=C_S),
                        DecimalNumber(tr.get_value(), num_decimal_places=2, font_size=26,
                                      color=C_S).next_to(tip, UR if ray == 1 else UL,
                                                         buff=0.1))
            here = sq.p(u.get_value(), v.get_value())
            out.add(DashedLine(here, sq.p(u.get_value(), 0), color=C_S, stroke_width=2),
                    DashedLine(here, sq.p(0, v.get_value()), color=C_S, stroke_width=2))
            return out

        marks = always_redraw(probe_marks)

        with self.voice(
            "Now writing, and the theorem itself. To prove something airtight, the paper "
            "works with small families where every step can be checked. Here is the "
            "first: a single ReLU unit, watched along two directions."
        ) as v_:
            v_.until(0.52)
            self.play(Create(floor), FadeIn(d_labs), run_time=1.1)
            self.play(FadeIn(fins), run_time=0.9)

        with self.voice(
            "Every subject in the family is a point in this square. Two probes, one at "
            "the end of each direction, read off its two coordinates."
        ) as v_:
            self.play(FadeIn(sq.box), FadeIn(sq_title), FadeIn(sq_labs), FadeIn(dot),
                      run_time=0.9)
            for uu, vv in ((0.15, 0.9), (0.85, 0.25), (0.35, 0.6)):
                self.play(u.animate.set_value(uu), v.animate.set_value(vv), run_time=1.0)
            v_.until(0.55)
            self.play(FadeIn(marks), run_time=0.8)
            self.play(u.animate.set_value(0.7), v.animate.set_value(0.4), run_time=1.1)
            self.play(u.animate.set_value(0.35), v.animate.set_value(0.6), run_time=1.1)

        goal_dot = Dot(sq.p(q, 0.6), radius=0.1, color=C_EDIT).set_z_index(4)
        move = Arrow(sq.p(0.35, 0.6), sq.p(q, 0.6), buff=0.14, color=C_EDIT, stroke_width=4,
                     tip_length=0.18)
        goal_fin = rays.fin(1, 1 + q, color=C_EDIT, opacity=0.1, dashed=True)
        wanted = T("requested", size=22, color=C_EDIT).next_to(rays.tip(1, 1 + q), UP,
                                                               buff=0.15)
        keep_fin = rays.fin(2, 1.6, color=C_OK)
        keep_lab = T("must not change", size=22, color=C_OK).next_to(rays.tip(2, 1.6), UP,
                                                                     buff=0.62)
        with self.voice(
            "The request is to move the first coordinate to a new value, while the "
            "behavior along the second direction stays exactly as it was."
        ) as v_:
            v_.until(0.1)
            self.play(GrowArrow(move), FadeIn(goal_dot), run_time=0.9)
            self.play(FadeIn(goal_fin), FadeIn(wanted), run_time=0.9)
            v_.until(0.6)
            self.play(FadeIn(keep_fin), FadeIn(keep_lab), run_time=0.9)
        for m in (fins, dot, marks):
            m.clear_updaters()
        self.wipe()

    # ------------------------------------------------- what a ReLU network can do
    def bending(self):
        self.beat("the spline construction")
        ops = VGroup(*[chip(tex, size=64, pad=0.7, height=1.5, math=True)
                       for tex in (r"\times", r"\div")]).arrange(RIGHT, buff=0.6)
        ops.move_to([-3.3, 0.3, 0])
        ops_lab = T("what the weights call for", size=24, color=C_DIM).next_to(ops, UP,
                                                                               buff=0.3)
        strikes = VGroup(*[Line(c.get_corner(DL), c.get_corner(UR), color=C_BAD,
                                stroke_width=5).scale(0.8) for c in ops])
        hinge = VMobject(color=C_W, stroke_width=6).set_points_as_corners(
            [[2.0, -0.35, 0], [3.5, -0.35, 0], [4.9, 1.05, 0]])
        knee = Dot([3.5, -0.35, 0], radius=0.09, color=C_W)
        hinge_lab = T("what a ReLU unit does: one bend", size=24, color=C_DIM)
        hinge_lab.move_to([3.45, 1.75, 0])
        with self.voice(
            "Weights that do this exist. But computing them from the readings takes a "
            "product and a division, and a ReLU network can do neither exactly. All it "
            "can do is bend straight lines."
        ) as v:
            v.until(0.32)
            self.play(FadeIn(ops, shift=UP * 0.15), FadeIn(ops_lab), run_time=0.9)
            v.until(0.6)
            self.play(LaggedStart(*[Create(s) for s in strikes], lag_ratio=0.3), run_time=0.9)
            v.until(0.8)
            self.play(Create(hinge), FadeIn(knee), FadeIn(hinge_lab), run_time=1.1)
        self.wipe()

        ax = axes([-1, 2, 1], [0, 4, 1], 6.8, 4.3).move_to([-2.4, -0.2, 0])
        curve = ax.plot(lambda r: r * r, x_range=[-1, 2, 0.01], color=WHITE, stroke_width=4)
        curve_lab = T("squaring", size=24).next_to(ax.c2p(1.55, 1.55 ** 2), LEFT, buff=0.3)

        def chords(m):
            knots = -1 + np.arange(3 * m + 1) / m
            return polyline(ax, [(k, k * k) for k in knots], color=C_W, stroke_width=3.5)

        def gaps(m):
            return band(ax, lambda r: r * r, square_spline(m), -1, 2, C_BAD, 0.6, n=601)

        def readout(m):
            rows = VGroup(
                VGroup(T("straight pieces per unit", size=24, color=C_DIM),
                       M(str(m), size=40, color=C_W)),
                VGroup(T("largest gap", size=24, color=C_DIM),
                       M(f"{square_gap(m):.4f}", size=40, color=C_BAD)),
            )
            for r in rows:
                r.arrange(DOWN, buff=0.14)
            return rows.arrange(DOWN, buff=0.6).move_to([4.2, 0.2, 0])

        m = 1
        ch, gp, rd = chords(m), gaps(m), readout(m)
        with self.voice(
            "So the decoder approximates. It trades each curve for m straight pieces per "
            "unit. Here is squaring, the building block for products. Each time m "
            "doubles, the gap falls by a factor of four."
        ) as v:
            self.play(Create(ax), Create(curve), FadeIn(curve_lab), run_time=1.2)
            v.until(0.2)
            self.play(Create(ch), FadeIn(rd[0]), run_time=1.1)
            self.play(FadeIn(gp), FadeIn(rd[1]), run_time=0.8)
            v.until(0.62)
            for m in (2, 4, 8):
                new_rd = readout(m)
                self.play(Transform(ch, chords(m)), Transform(gp, gaps(m)), FadeOut(rd),
                          FadeIn(new_rd), run_time=1.1)
                rd = new_rd
                self.wait(0.45)
        self.wait(0.3)
        self.wipe()

    # --------------------------------------------------------------- the statement
    def statement(self):
        self.beat("Theorem: meta universal approximation on two families")
        head = T("one fixed decoder", size=38).move_to(UP * 2.45)
        every = VGroup(*[chip(text, color=C_DIM, size=28, pad=0.6, height=0.8)
                         for text in ("every subject", "every request", "every input")])
        every.arrange(RIGHT, buff=0.5).move_to(UP * 1.25)
        formula = M(r"\bigl|\ \text{written network}-\text{target}\ \bigr|", r"\ \le\ ",
                    r"\eta", r"\ +\ ", r"\frac{5}{4m^{2}}", size=54).move_to(DOWN * 0.55)
        formula[2].set_color(C_S)
        formula[4].set_color(C_W)
        frame = boxed(formula, buff=0.3)
        # Two rows of notes: the reading error on the upper one, the mesh cost below it.
        eta_note = pointer("error in the reading it relies on", formula[2], DOWN, color=C_S,
                           size=26, length=0.95)
        m_note = pointer("cost of using $m$ pieces", formula[4], DOWN, color=C_W, size=26,
                         length=1.25)
        eta_note[1].shift(LEFT * 1.9)
        m_note[1].align_to(frame, RIGHT)

        with self.voice(
            "Put the pieces together, and here is the theorem. One fixed decoder. For "
            "every subject in the square, every request, and every input, the network "
            "it writes stays this close to the target."
        ) as v:
            v.until(0.28)
            self.play(FadeIn(head, shift=UP * 0.15), run_time=0.7)
            v.until(0.4)
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in every],
                                  lag_ratio=0.5), run_time=2.4)
            v.until(0.74)
            self.play(Write(formula), run_time=1.6)
            self.play(Create(frame), run_time=0.7)

        with self.voice(
            "Eta is the error in the reading the decoder relies on. The second term is "
            "the cost of approximating with m pieces, and that one is ours to choose."
        ) as v:
            self.play(FadeIn(eta_note), Indicate(formula[2], color=C_S, scale_factor=1.3),
                      run_time=1.0)
            v.until(0.42)
            self.play(FadeIn(m_note), Indicate(formula[4], color=C_W, scale_factor=1.2),
                      run_time=1.0)
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------------------ in action
    def in_action(self):
        rays = Rays([-3.75, -0.5, 0], reach=3.0, rise=2.1)
        floor = rays.floor()
        v, q = ValueTracker(0.5), ValueTracker(0.5)
        mesh = {"m": 1}

        def fins():
            a, b = ray_decoder(mesh["m"], v.get_value(), q.get_value())
            return VGroup(
                rays.fin(2, 1 + v.get_value(), color=C_OK, opacity=0.14),
                rays.fin(1, 1 + q.get_value(), color=C_EDIT, opacity=0.14),
                rays.fin(2, float(a * b), color=C_W, opacity=0.0, width=3),
                rays.fin(1, float(a), color=C_W, opacity=0.0, width=3))

        picture = always_redraw(fins)

        def key(color, text):
            mark = Line(ORIGIN, RIGHT * 0.45, color=color, stroke_width=5)
            return VGroup(mark, T(text, size=22, color=C_DIM)).arrange(RIGHT, buff=0.14)

        legend = VGroup(key(C_EDIT, "requested"), key(C_OK, "protected"),
                        key(C_W, "written by the decoder")).arrange(RIGHT, buff=0.45)
        legend.move_to([-3.45, -2.2, 0])
        knobs = VGroup(slider("subject", v, 0, 1, length=1.5, math=False),
                       slider("request", q, 0, 1, length=1.5, color=C_EDIT, math=False))
        knobs.arrange(RIGHT, buff=0.5).move_to([-2.85, -3.05, 0])

        col_l, col_r = 2.1, 6.3

        def table(m):
            pieces = M(str(m), size=36, color=C_W)
            limit = M(f"{bound(m):.4f}", size=36)
            for mob, y in ((pieces, 2.45), (limit, 1.05)):
                mob.move_to([col_r, y, 0], aligned_edge=RIGHT)
            return pieces, limit

        labels = VGroup(*[
            T(text, size=26, color=C_DIM).move_to([col_l, y, 0], aligned_edge=LEFT)
            for text, y in (("pieces per unit", 2.45), ("error right now", 1.75),
                            ("bound", 1.05))])
        pieces, limit = table(1)
        now = live_number(lambda: ray_error(mesh["m"], v.get_value(), q.get_value()),
                          places=4, size=36, color=C_BAD)
        now.add_updater(lambda d: d.move_to([col_r, 1.75, 0], aligned_edge=RIGHT))
        now.move_to([col_r, 1.75, 0], aligned_edge=RIGHT)

        path = ((1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.3, 0.75))
        with self.voice(
            "Here it is in action, at the coarsest setting, with one piece per unit. As "
            "the subject and the request move across their ranges, the error stays "
            "under the bound."
        ) as line:
            self.play(Create(floor), FadeIn(picture), FadeIn(legend), FadeIn(knobs),
                      run_time=1.1)
            self.play(FadeIn(labels), FadeIn(pieces), FadeIn(now), FadeIn(limit),
                      run_time=0.8)
            line.until(0.42)
            for vv, qq in path:
                self.play(v.animate.set_value(vv), q.animate.set_value(qq), run_time=1.25)

        # A log scale drawn by hand: column k holds mesh MESHES[k], height is log10.
        ax = Axes(x_range=[0, 4.8, 1], y_range=[0, 3.8, 1], x_length=4.3, y_length=2.6,
                  tips=False, axis_config={"color": C_DIM, "stroke_width": 2,
                                           "include_numbers": False, "include_ticks": False})
        ax.move_to([4.25, -1.75, 0])

        def spot(k, value):
            return ax.c2p(k + 0.4, np.log10(value) + 3.2)

        decades = ((1.0, "1"), (0.1, "0.1"), (0.01, "0.01"), (0.001, "0.001"))
        rules = VGroup(*[Line(ax.c2p(0, np.log10(val) + 3.2), ax.c2p(4.8, np.log10(val) + 3.2),
                              color=GREY_E, stroke_width=1.5) for val, _ in decades])
        y_ticks = VGroup(*[M(text, size=20, color=C_DIM).next_to(spot(-0.4, val), LEFT,
                                                                 buff=0.12)
                           for val, text in decades])
        x_ticks = VGroup(*[M(str(m), size=20, color=C_DIM).next_to(ax.c2p(k + 0.4, 0), DOWN,
                                                                   buff=0.12)
                           for k, m in enumerate(MESHES)])
        x_name = T("pieces per unit", size=20, color=C_DIM).next_to(x_ticks, DOWN, buff=0.1)
        limit_line = VMobject(color=WHITE, stroke_width=3).set_points_as_corners(
            [spot(k, bound(m)) for k, m in enumerate(MESHES)])
        found = VGroup(*[Dot(spot(k, ray_worst_error(m)), radius=0.08, color=C_BAD)
                         for k, m in enumerate(MESHES)])
        chart_key = VGroup(key(WHITE, "bound"),
                           VGroup(Dot(radius=0.08, color=C_BAD),
                                  T("largest error found", size=22, color=C_DIM)).arrange(
                                      RIGHT, buff=0.14)).arrange(RIGHT, buff=0.4)
        chart_key.next_to(ax, UP, buff=0.12)
        with self.voice(
            "Refine the decoder, and both fall together. The bound drops four times "
            "with every doubling."
        ):
            self.play(Create(ax), FadeIn(rules), FadeIn(y_ticks), FadeIn(x_ticks), FadeIn(x_name),
                      FadeIn(chart_key), Create(limit_line), FadeIn(found[0], scale=2.0),
                      run_time=1.2)
            for k, m in enumerate(MESHES[1:4], start=1):
                new_pieces, new_limit = table(m)
                mesh["m"] = m
                self.play(Transform(pieces, new_pieces), Transform(limit, new_limit),
                          FadeIn(found[k], scale=2.0),
                          v.animate.set_value(path[k % 4][0]),
                          q.animate.set_value(path[k % 4][1]), run_time=1.3)
            self.play(FadeIn(found[4], scale=2.0), run_time=0.5)
        for mob in (picture, now, *knobs):
            for sub in mob.get_family():
                sub.clear_updaters()
        self.wipe()

    # --------------------------------------------------------------- order of choice
    def order(self):
        self.beat("Corollary: one mesh for every subject and request")
        cols = (-3.9, 0.0, 4.1)
        heads = VGroup(*[T(text, size=24, color=GREY_C).move_to([x, 2.35, 0])
                         for x, text in zip(cols, ("chosen first", "fixed next",
                                                   "arrives last"))])

        def row(y, items, tag):
            chips = VGroup(*[chip(text, color=color, size=28, pad=0.6, height=0.85,
                                  text_color=color).move_to([x, y, 0])
                             for x, (text, color) in zip(cols, items)])
            arrows = VGroup(*[flow_arrow(a.get_right(), b.get_left())
                              for a, b in itertools.pairwise(chips)])
            name = T(tag, size=24, color=C_DIM).move_to([-5.95, y, 0])
            return VGroup(chips, arrows, name)

        classic = row(1.25, (("accuracy", C_OK), ("weights", C_W), ("every input", WHITE)),
                      "classical")
        meta = row(-0.55, (("accuracy", C_OK), ("decoder", C_W),
                           ("every subject and request", WHITE)), "one level up")
        with self.voice(
            "Notice the order. You name the accuracy first. That fixes the decoder. "
            "Only then do the subject and the request arrive. It is the classical "
            "theorem's order of choice, one level up."
        ) as v:
            v.until(0.12)
            self.play(FadeIn(heads[0]), FadeIn(meta[0][0], shift=UP * 0.12), FadeIn(meta[2]),
                      run_time=0.8)
            v.until(0.32)
            self.play(FadeIn(heads[1]), GrowArrow(meta[1][0]),
                      FadeIn(meta[0][1], shift=UP * 0.12), run_time=0.8)
            v.until(0.48)
            self.play(FadeIn(heads[2]), GrowArrow(meta[1][1]),
                      FadeIn(meta[0][2], shift=UP * 0.12), run_time=0.8)
            v.until(0.72)
            self.play(FadeIn(classic, shift=DOWN * 0.15), run_time=1.0)
        self.wait(0.3)
        self.wipe()

    # ---------------------------------------------------------------- second family
    def second_family(self):
        self.beat("the second family: a bilinear coefficient")
        side = 1.05
        entries = ("1", "v", "u", "u\\,v")
        cells = VGroup()
        for k, tex in enumerate(entries):
            i, j = divmod(k, 2)
            product = k == 3
            sq = Square(side_length=side, stroke_color=C_EDIT if product else C_DIM,
                        stroke_width=3 if product else 2, fill_color=PANEL, fill_opacity=1.0)
            sq.move_to([-4.3 + (j - 0.5) * side, 0.3 + (0.5 - i) * side, 0])
            cells.add(VGroup(sq, M(tex, size=36, color=C_EDIT if product else WHITE).move_to(sq)))
        cells_lab = T("a second family, built on a product", size=24, color=C_DIM)
        cells_lab.next_to(cells, UP, buff=0.3)
        rows = VGroup(
            VGroup(T("the edited behavior", size=30),
                   T("a bound of the same kind", size=26, color=C_DIM)),
            VGroup(T("inputs the edit should not touch", size=30, color=C_OK),
                   T(r"disturbed by at most $\eta$, the reading error", size=26,
                     color=C_DIM)),
            VGroup(T("a copy: the request is the subject's own reading", size=30, color=C_W),
                   T(r"within $4\eta+\dfrac{1}{8m^{2}}$ of the subject", size=26,
                     color=C_DIM)),
        )
        for r in rows:
            r.arrange(DOWN, buff=0.14, aligned_edge=LEFT)
        rows.arrange(DOWN, buff=0.55, aligned_edge=LEFT).move_to([2.3, 0.2, 0])
        with self.voice(
            "The paper proves the same kind of bound for a second family, built around a "
            "product of two coordinates. There it adds a guarantee: inputs that the edit "
            "should not touch are disturbed by no more than the reading error."
        ) as v:
            self.play(FadeIn(cells, shift=UP * 0.15), FadeIn(cells_lab), run_time=0.9)
            v.until(0.3)
            self.play(FadeIn(rows[0], shift=LEFT * 0.15), run_time=0.8)
            v.until(0.58)
            self.play(FadeIn(rows[1], shift=LEFT * 0.15), run_time=0.8)
        with self.voice(
            "And one more thing falls out. Hand the decoder the subject's own reading "
            "as the request, and it writes a copy of the subject, in the weights of the "
            "receiving network."
        ) as v:
            v.until(0.22)
            self.play(FadeIn(rows[2], shift=LEFT * 0.15), run_time=0.8)
        self.wait(0.3)
        self.leave()
