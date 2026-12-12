"""Episode 4 - Weight edits don't add.

Lean sources (AdditiveSuperposition):
  two_ray_single_subject_edit, bilinear_dense_single_subject_edit,
  axis_only_interaction_non_identifiability, dual_mode_and_ordered_history
"""
from common import *


class Main(NarratedScene):
    def construct(self):
        self.intro()
        self.two_ray_edit()
        self.task_vectors()
        self.axis_only()
        self.order()
        self.what_works()
        self.outro()

    def intro(self):
        with self.voice(
            "You have a network. You want to change one thing it does, and leave "
            "everything else alone. The obvious move is to nudge the weights. Let's see "
            "exactly how that goes wrong, and what works instead."
        ):
            self.title_card(4, "Weight edits don't add",
                            "changing one behavior without breaking another")
        self.wipe()

    # ------------------------------------------------------------ two-ray edit
    def two_ray_edit(self):
        eq = M(r"g_w(x)=\mathrm{relu}\bigl(", "w_1", r"\,(x_1+", "w_2", r"\,x_2)-1\bigr)",
               size=40).to_edge(UP, buff=0.3)
        eq[1].set_color(C_W)
        eq[3].set_color(C_W)
        beh = VGroup(
            M(r"\text{ray 1 output: }\ u=w_1-1", size=30, color=C_EDIT),
            M(r"\text{ray 2 output: }\ v=w_1w_2-1", size=30, color=C_OK),
        ).arrange(RIGHT, buff=0.9).next_to(eq, DOWN, buff=0.28)

        w1 = ValueTracker(1.0)
        mix = ValueTracker(0.0)  # 0: w2 frozen at 2 (naive);  1: w2 = 2 / w1 (compensated)

        def w2():
            return (1 - mix.get_value()) * 2.0 + mix.get_value() * 2.0 / w1.get_value()

        def u():
            return float(relu(w1.get_value() - 1))

        def v():
            return float(relu(w1.get_value() * w2() - 1))

        wax = axes([0, 3, 1], [0, 3, 1], 3.6, 3.6).move_to(LEFT * 4.0 + DOWN * 0.85)
        wlab = VGroup(M("w_1", size=30, color=C_W).next_to(wax.x_axis.get_end(), RIGHT, buff=0.12),
                      M("w_2", size=30, color=C_W).next_to(wax.y_axis.get_end(), UP, buff=0.12))
        dot = always_redraw(lambda: Dot(wax.c2p(w1.get_value(), w2()), radius=0.12, color=C_W)
                            .set_z_index(6))

        base_y, unit = -3.0, 1.1
        bx = [1.9, 4.4]
        grid = VGroup()
        for k in range(4):
            y = base_y + k * unit
            grid.add(Line([0.9, y, 0], [5.6, y, 0], color=GREY_D, stroke_width=1))
            grid.add(M(str(k), size=22, color=C_DIM).move_to([0.6, y, 0]))

        def bar(i, val_fn, col_fn):
            def make():
                h = max(val_fn() * unit, 0.02)
                r = Rectangle(width=1.0, height=h, stroke_width=0, fill_color=col_fn(),
                              fill_opacity=0.85)
                return r.move_to([bx[i], base_y + h / 2, 0])
            return always_redraw(make)

        bar1 = bar(0, u, lambda: C_EDIT)
        bar2 = bar(1, v, lambda: C_OK if abs(v() - 1) < 0.03 else C_BAD)
        n1 = DecimalNumber(0, num_decimal_places=2, font_size=30, color=C_EDIT)
        n2 = DecimalNumber(1, num_decimal_places=2, font_size=30, color=WHITE)
        n1.add_updater(lambda d: d.set_value(u()).move_to([bx[0], base_y + u() * unit + 0.28, 0]))
        n2.add_updater(lambda d: d.set_value(v()).move_to([bx[1], base_y + v() * unit + 0.28, 0]))
        cap1 = VGroup(T("ray 1", size=26), T("change to 1", size=22, color=C_EDIT)).arrange(DOWN, buff=0.06)
        cap2 = VGroup(T("ray 2", size=26), T("keep at 1", size=22, color=C_OK)).arrange(DOWN, buff=0.06)
        cap1.move_to([bx[0], base_y - 0.45, 0])
        cap2.move_to([bx[1], base_y - 0.45, 0])
        want = DashedLine([bx[0] - 0.75, base_y + unit, 0], [bx[0] + 0.75, base_y + unit, 0],
                          color=C_EDIT, stroke_width=3)
        keep = DashedLine([bx[1] - 0.75, base_y + unit, 0], [bx[1] + 0.75, base_y + unit, 0],
                          color=C_OK, stroke_width=3)

        with self.voice(
            "Here is the two-ray network from last time, written with its actual "
            "weights. There are two. The first is shared: it scales everything. The "
            "second only touches ray two."
        ) as v_:
            self.play(Write(eq), run_time=1.6)
            graph, b_w1, b_w2 = self.graph()
            self.play(FadeIn(graph, lag_ratio=0.05), run_time=1.6)
            v_.until(0.5)
            self.play(Indicate(eq[1], color=C_S, scale_factor=1.4),
                      Indicate(b_w1, color=C_S, scale_factor=1.25), run_time=1.1)
            v_.until(0.78)
            self.play(Indicate(eq[3], color=C_S, scale_factor=1.4),
                      Indicate(b_w2, color=C_S, scale_factor=1.25), run_time=1.1)
        self.play(FadeOut(graph), run_time=0.6)

        start = M(r"(w_1,\,w_2)=(1,\ 2)", size=30, color=C_W).move_to(wax.c2p(1.45, 2.6))
        with self.voice(
            "Start with the weights one and two. Ray one outputs zero. Ray two outputs "
            "one. We want ray one to output one instead, with ray two untouched."
        ) as v_:
            self.play(FadeIn(beh), Create(wax), FadeIn(wlab), run_time=1.1)
            self.add(dot)
            self.play(FadeIn(start), FadeIn(grid), FadeIn(cap1), FadeIn(cap2), run_time=0.9)
            self.add(bar1, bar2, n1, n2)
            v_.until(0.6)
            self.play(Create(want), Create(keep), run_time=0.9)

        naive = Arrow(wax.c2p(1, 2), wax.c2p(2, 2), buff=0, color=C_BAD, stroke_width=4,
                      tip_length=0.2)
        nlab = T("just raise $w_1$", size=22, color=C_BAD).next_to(naive, UP, buff=0.1)
        with self.voice(
            "Ray one depends only on the first weight. So just raise it, from one to two."
        ):
            self.play(FadeOut(start), run_time=0.3)
            self.play(w1.animate.set_value(2.0), Create(naive), run_time=2.6)
            self.play(FadeIn(nlab), run_time=0.4)

        tag = lean_tag("two_ray_single_subject_edit")
        with self.voice(
            "Ray one is now correct. But ray two has jumped from one to three. The "
            "shared weight dragged it along."
        ) as v_:
            self.play(Indicate(n1, color=C_OK), run_time=0.9)
            v_.until(0.35)
            self.play(Indicate(n2, color=C_BAD, scale_factor=1.5), FadeIn(tag), run_time=1.0)

        hyp = wax.plot(lambda x: 2 / x, x_range=[0.68, 3.0], color=C_OK, stroke_width=3,
                       stroke_opacity=0.7)
        hlab = T("ray 2 unchanged", size=22, color=C_OK).move_to(wax.c2p(2.35, 0.45))
        good = wax.plot(lambda x: 2 / x, x_range=[1.0, 2.0], color=C_OK, stroke_width=7)
        fix = M(r"w'=\Bigl(1+q,\ \ \frac{1+v}{1+q}\Bigr)", size=36)
        fix.move_to(LEFT * 2.9 + UP * 1.75)
        with self.voice(
            "To hold ray two still, the second weight has to compensate. It must divide "
            "by exactly what the first weight gained."
        ) as v_:
            self.play(w1.animate.set_value(1.0), naive.animate.set_opacity(0.35),
                      nlab.animate.set_opacity(0.35), run_time=1.2)
            mix.set_value(1.0)
            self.play(Create(hyp), FadeIn(hlab), FadeOut(beh), run_time=1.0)
            self.play(Write(fix), run_time=1.2)
            self.play(w1.animate.set_value(2.0), Create(good), run_time=2.6)

        with self.voice(
            "In weight space, the settings that keep ray two fixed form a curve. The "
            "correct edit slides along it. The naive edit drives straight off it. A "
            "straight-line change in behavior is a curve in weights, and the curve "
            "depends on where you start."
        ) as v_:
            self.play(Indicate(hyp, color=C_OK), run_time=1.2)
            v_.until(0.3)
            self.play(Indicate(n2, color=C_OK, scale_factor=1.4), run_time=1.0)
        self.wipe()

    def graph(self):
        """The fixed computation graph: w2 touches only x2, w1 scales everything."""
        def node(tex, pos, col=WHITE, w=1.25):
            r = RoundedRectangle(width=w, height=0.8, corner_radius=0.12, stroke_color=col,
                                 stroke_width=2.5, fill_color="#141a22", fill_opacity=1)
            r.move_to(pos)
            return VGroup(r, M(tex, size=32, color=col).move_to(r))

        y = -0.2
        x1 = M("x_1", size=36).move_to([-5.6, y + 1.0, 0])
        x2 = M("x_2", size=36).move_to([-5.6, y - 1.0, 0])
        r1 = T("ray 1", size=22, color=C_EDIT).next_to(x1, UP, buff=0.15)
        r2 = T("ray 2", size=22, color=C_OK).next_to(x2, DOWN, buff=0.15)
        b_w2 = node(r"\times\,w_2", [-3.5, y - 1.0, 0], C_W)
        plus = VGroup(Circle(radius=0.33, color=WHITE, stroke_width=2.5).move_to([-1.5, y, 0]),
                      M("+", size=32).move_to([-1.5, y, 0]))
        b_w1 = node(r"\times\,w_1", [0.5, y, 0], C_W)
        b_m1 = node("-1", [2.4, y, 0])
        b_re = node(r"\mathrm{relu}", [4.3, y, 0], C_S, w=1.4)
        out = M("g_w(x)", size=34).move_to([6.2, y, 0])

        def arr(a, b):
            return Arrow(a, b, buff=0.1, color=C_DIM, stroke_width=3, tip_length=0.17)

        arrows = VGroup(
            arr(x1.get_right(), plus[0].get_corner(UL)), arr(x2.get_right(), b_w2.get_left()),
            arr(b_w2.get_right(), plus[0].get_corner(DL)), arr(plus.get_right(), b_w1.get_left()),
            arr(b_w1.get_right(), b_m1.get_left()), arr(b_m1.get_right(), b_re.get_left()),
            arr(b_re.get_right(), out.get_left()),
        )
        return VGroup(arrows, x1, x2, r1, r2, b_w2, plus, b_w1, b_m1, b_re, out), b_w1, b_w2

    # ----------------------------------------------------------- task vectors
    def task_vectors(self):
        head = T("The task-vector recipe", size=34).to_edge(UP, buff=0.35)
        cols = [r"\text{const}", "B", "A", r"A\!\times\!B"]
        data = [
            (r"\text{base}", [1, 0, 0, 0], WHITE),
            (r"\text{skill }A", [1, 0, 1, 0], TEAL_C),
            (r"\text{skill }B", [1, 1, 0, 0], GOLD_C),
            (r"\text{base}+\Delta_A+\Delta_B", [1, 1, 1, 0], C_EDIT),
            (r"\text{true model with both}", [1, 1, 1, 1], C_OK),
        ]
        x0, dx, y0, dy = 0.4, 1.35, 1.55, 0.78
        hdr = VGroup(*[M(c, size=30, color=C_DIM).move_to([x0 + j * dx, y0 + dy, 0])
                       for j, c in enumerate(cols)])
        hsub = T("weight on each input feature", size=22, color=C_DIM)
        hsub.next_to(hdr, UP, buff=0.18)
        rows = VGroup()
        for i, (name, vals, col) in enumerate(data):
            y = y0 - i * dy - (0.35 if i >= 3 else 0)
            lab = M(name, size=32, color=col)
            lab.move_to([x0 - 1.0, y, 0], aligned_edge=RIGHT)
            nums = VGroup(*[M(str(val), size=36, color=col).move_to([x0 + j * dx, y, 0])
                            for j, val in enumerate(vals)])
            rows.add(VGroup(lab, nums))
        rule = Line([x0 - 5.2, y0 - 2.5 * dy - 0.17, 0], [x0 + 3.6 * dx, y0 - 2.5 * dy - 0.17, 0],
                    color=C_DIM, stroke_width=1.5)
        VGroup(hdr, hsub, rows, rule).shift(LEFT * 0.3 + DOWN * 0.1)

        with self.voice(
            "Maybe that was bad luck. Let's try a popular recipe: task vectors. Take a "
            "base model, a model with skill A, and a model with skill B."
        ) as v_:
            self.play(FadeIn(head), FadeIn(hdr), FadeIn(hsub), run_time=0.9)
            v_.until(0.5)
            self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in rows[:3]],
                                  lag_ratio=0.45), run_time=2.4)

        with self.voice(
            "Subtract the base to get two weight differences. Add both back to the base, "
            "and hope you get both skills."
        ) as v_:
            v_.until(0.4)
            self.play(Create(rule), FadeIn(rows[3], shift=UP * 0.2), run_time=1.4)

        bad = SurroundingRectangle(rows[3][1][3], color=C_BAD, buff=0.14, stroke_width=3)
        ok = SurroundingRectangle(rows[4][1][3], color=C_OK, buff=0.14, stroke_width=3)
        verdict = M(r"\text{on the input that tests the interaction:}\quad"
                    r"\text{sum}\to 0,\qquad \text{truth}\to 1", size=30)
        verdict.to_edge(DOWN, buff=0.85)
        tag = lean_tag("bilinear_dense_single_subject_edit")
        with self.voice(
            "Three of the four weights come out right. The fourth is the product of the "
            "two skills: their interaction. Neither single-skill model contains it, so "
            "the sum cannot contain it either."
        ) as v_:
            self.play(FadeIn(rows[4], shift=UP * 0.2), run_time=1.0)
            v_.until(0.3)
            self.play(Create(bad), Create(ok), Indicate(hdr[3], color=C_S), run_time=1.2)

        with self.voice(
            "On the input that tests the interaction, the true model answers one. The "
            "summed model answers zero."
        ):
            self.play(Write(verdict), FadeIn(tag), run_time=1.8)
        self.wipe()

    # -------------------------------------------------------------- axis only
    def axis_only(self):
        head = T("Can the interaction be inferred from single skills?", size=32)
        head.to_edge(UP, buff=0.35)
        sq = axes([0, 1, 1], [0, 1, 1], 3.8, 3.8, numbers=False).move_to(LEFT * 3.8 + DOWN * 0.4)
        fill = Square(side_length=3.8, stroke_width=1.5, color=C_DIM, fill_color=GREY,
                      fill_opacity=0.1).move_to(sq.c2p(0.5, 0.5))
        ex = Line(sq.c2p(0, 0), sq.c2p(1, 0), color=C_S, stroke_width=8)
        ey = Line(sq.c2p(0, 0), sq.c2p(0, 1), color=C_S, stroke_width=8)
        la = T("only skill A", size=22, color=C_S).next_to(ex, DOWN, buff=0.15)
        lb = T("only skill B", size=22, color=C_S).rotate(PI / 2).next_to(ey, LEFT, buff=0.15)
        corner = Dot(sq.c2p(1, 1), radius=0.14, color=C_BAD).set_z_index(5)
        q = M("?", size=54, color=C_BAD).next_to(corner, DL, buff=0.12)
        cl = T("both skills", size=22, color=C_BAD).next_to(corner, UP, buff=0.15)

        def card(title, sign, val, col):
            t = T(title, size=28, color=col)
            f = M(r"\cdots\ " + sign + r"\ z_1z_2\,X_{11}", size=32)
            r = M(r"\text{corner reading: }" + str(val), size=30, color=col)
            g = VGroup(t, f, r).arrange(DOWN, buff=0.2)
            box = SurroundingRectangle(g, color=col, buff=0.25, corner_radius=0.1,
                                       stroke_width=2)
            return VGroup(box, g)

        c1 = card("world one", "+", 2, C_W)
        c2 = card("world two", "-", 0, C_ALT)
        cards = VGroup(c1, c2).arrange(RIGHT, buff=0.5).move_to(RIGHT * 3.0 + UP * 0.7)
        agree = T("identical on both axes", size=28, color=C_S).next_to(cards, DOWN, buff=0.4)
        floor = M(r"\text{any predictor: error}\ \ge\ \tfrac12\ \text{ in one of the worlds}",
                  size=30, color=C_BAD).next_to(agree, DOWN, buff=0.35)
        tag = lean_tag("axis_only_interaction_non_identifiability")

        with self.voice(
            "Could a smarter rule infer the interaction from the single-skill models? "
            "No. Picture every combination of the two skills as a square. The "
            "single-skill models live on its two edges."
        ) as v_:
            self.play(FadeIn(head), FadeIn(fill), run_time=0.9)
            v_.until(0.6)
            self.play(Create(ex), Create(ey), FadeIn(la), FadeIn(lb), run_time=1.3)
            self.play(FadeIn(corner, scale=2), FadeIn(cl), FadeIn(q), run_time=0.8)

        with self.voice(
            "Here are two worlds. They agree on every model along those edges. They "
            "disagree about what happens in the corner, where both skills are present."
        ) as v_:
            self.play(FadeIn(c1, shift=UP * 0.2), FadeIn(c2, shift=UP * 0.2), run_time=1.2)
            v_.until(0.3)
            self.play(FadeIn(agree), Indicate(VGroup(ex, ey), color=C_S), run_time=1.2)

        with self.voice(
            "Any rule that only sees the edges gives the same answer in both worlds. So "
            "in one of them, it is wrong by at least one half."
        ):
            self.play(Write(floor), FadeIn(tag), run_time=1.8)
        self.wipe()

    # ------------------------------------------------------------------ order
    def order(self):
        head = T("And the order of edits matters", size=34).to_edge(UP, buff=0.35)
        defs = VGroup(M(r"T_1(x,y)=(x+1,\ y)", size=34, color=TEAL_C),
                      M(r"T_2(x,y)=(x,\ y+x)", size=34, color=GOLD_C))
        defs.arrange(RIGHT, buff=1.0).next_to(head, DOWN, buff=0.35)

        def plane(center, title):
            ax = axes([0, 1.5, 1], [0, 1.5, 1], 3.0, 3.0).move_to(center)
            t = M(title, size=28).next_to(ax, UP, buff=0.25)
            o = Dot(ax.c2p(0, 0), radius=0.09, color=WHITE).set_z_index(5)
            return ax, t, o

        axA, tA, oA = plane(LEFT * 4.6 + DOWN * 0.85, r"T_1\ \text{then}\ T_2")
        axB, tB, oB = plane(LEFT * 0.6 + DOWN * 0.85, r"T_2\ \text{then}\ T_1")
        a1 = Arrow(axA.c2p(0, 0), axA.c2p(1, 0), buff=0, color=TEAL_C, stroke_width=5, tip_length=0.2)
        a2 = Arrow(axA.c2p(1, 0), axA.c2p(1, 1), buff=0, color=GOLD_C, stroke_width=5, tip_length=0.2)
        endA = Dot(axA.c2p(1, 1), radius=0.12, color=C_S).set_z_index(5)
        labA = M("(1,1)", size=30, color=C_S).next_to(endA, UP, buff=0.12)
        loop = Arc(radius=0.24, start_angle=0.2, angle=TAU - 0.9, color=GOLD_C, stroke_width=4)
        loop.move_to(axB.c2p(0, 0) + UL * 0.2)
        stay = T("no move", size=20, color=GOLD_C).next_to(loop, UP, buff=0.08).shift(LEFT * 0.34)
        b2 = Arrow(axB.c2p(0, 0), axB.c2p(1, 0), buff=0, color=TEAL_C, stroke_width=5, tip_length=0.2)
        endB = Dot(axB.c2p(1, 0), radius=0.12, color=C_S).set_z_index(5)
        labB = M("(1,0)", size=30, color=C_S).next_to(endB, UP, buff=0.15)

        scale = VGroup(
            T("even when edits commute:", size=26, color=C_DIM),
            M(r"3\cdot(2\cdot 1)=6", size=38),
            M(r"1+(2-1)+(3-1)=4", size=38, color=C_BAD),
        ).arrange(DOWN, buff=0.3).move_to(RIGHT * 4.4 + DOWN * 0.8)
        tag = lean_tag("dual_mode_and_ordered_history")

        with self.voice(
            "It gets worse when edits are applied one after another. Take two of them. "
            "The first adds one to x. The second adds x to y."
        ) as v_:
            self.play(FadeIn(head), run_time=0.6)
            v_.until(0.45)
            self.play(Write(defs[0]), run_time=1.0)
            v_.until(0.75)
            self.play(Write(defs[1]), run_time=1.0)
            self.play(Create(axA), FadeIn(tA), FadeIn(oA), Create(axB), FadeIn(tB), FadeIn(oB),
                      run_time=1.0)

        with self.voice(
            "Starting from zero, zero: apply them in one order, and you land at one, "
            "one. In the other order, you land at one, zero."
        ) as v_:
            v_.until(0.2)
            self.play(GrowArrow(a1), run_time=0.7)
            self.play(GrowArrow(a2), FadeIn(endA, scale=2), FadeIn(labA), run_time=0.9)
            v_.until(0.6)
            self.play(Create(loop), FadeIn(stay), run_time=0.7)
            self.play(GrowArrow(b2), FadeIn(endB, scale=2), FadeIn(labB), run_time=0.9)

        with self.voice(
            "So there is no single list of displacements to add up. And even edits that "
            "do commute can refuse to add. Doubling and then tripling gives six. Adding "
            "their two displacements gives four."
        ) as v_:
            v_.until(0.3)
            self.play(FadeIn(scale[0]), run_time=0.6)
            v_.until(0.55)
            self.play(Write(scale[1]), run_time=1.0)
            v_.until(0.8)
            self.play(Write(scale[2]), FadeIn(tag), run_time=1.0)
        self.wipe()

    # ------------------------------------------------------------- what works
    def what_works(self):
        head = T("Where edits do add", size=34).to_edge(UP, buff=0.35)
        bq = axes([0, 1.3, 1], [0, 1.3, 1], 3.3, 3.3).move_to(LEFT * 4.3 + DOWN * 0.35)
        bt = T("behavior coordinates", size=26, color=C_S).next_to(bq, UP, buff=0.5)
        bl = VGroup(M("u", size=30, color=C_EDIT).next_to(bq.x_axis.get_end(), RIGHT, buff=0.1),
                    M("v", size=30, color=C_OK).next_to(bq.y_axis.get_end(), UP, buff=0.1))
        s0 = Dot(bq.c2p(0, 1), radius=0.11, color=C_S).set_z_index(5)
        shift = Arrow(bq.c2p(0, 1), bq.c2p(1, 1), buff=0, color=C_EDIT, stroke_width=6,
                      tip_length=0.22)
        sl = T("a plain shift", size=22, color=C_EDIT).next_to(shift, UP, buff=0.1)

        wq = axes([0, 3, 1], [0, 3, 1], 3.3, 3.3).move_to(RIGHT * 4.2 + DOWN * 0.35)
        wt = T("weight space", size=26, color=C_W).next_to(wq, UP, buff=0.5)
        wl = VGroup(M("w_1", size=28, color=C_W).next_to(wq.x_axis.get_end(), RIGHT, buff=0.1),
                    M("w_2", size=28, color=C_W).next_to(wq.y_axis.get_end(), UP, buff=0.1))
        w0 = Dot(wq.c2p(1, 2), radius=0.11, color=C_W).set_z_index(5)
        curve = wq.plot(lambda x: 2 / x, x_range=[1.0, 2.0], color=C_OK, stroke_width=6)
        tip = Dot(wq.c2p(2, 1), radius=0.11, color=C_OK).set_z_index(5)
        cl = T("a curve", size=22, color=C_OK).move_to(wq.c2p(2.2, 1.75))

        dec = Arrow(LEFT * 1.9 + DOWN * 0.35, RIGHT * 1.9 + DOWN * 0.35, buff=0, color=WHITE,
                    stroke_width=4, tip_length=0.22)
        dl = T("decode once", size=24).next_to(dec, UP, buff=0.15)
        df = M(r"w=\Bigl(1+u,\ \frac{1+v}{1+u}\Bigr)", size=30).next_to(dec, DOWN, buff=0.25)
        law = M(r"T_2(T_1z)\ =\ z+\Delta_1+\Delta_2\ =\ T_1(T_2z)", size=36)
        law.move_to(DOWN * 2.8 + RIGHT * 0.8)
        tag = lean_tag("dual_mode_and_ordered_history", "two_ray_single_subject_edit")

        with self.voice(
            "So when do edits add? When they are plain shifts. And that is the point of "
            "behavior coordinates. There, the edit we wanted was just a shift: change u, "
            "keep v."
        ) as v_:
            self.play(FadeIn(head), Create(bq), FadeIn(bt), FadeIn(bl), run_time=1.1)
            self.play(FadeIn(s0, scale=2), run_time=0.4)
            v_.until(0.55)
            self.play(GrowArrow(shift), FadeIn(sl), run_time=1.2)

        with self.voice(
            "Shifts add, in any order. Compose as many as you like there. Then a single, "
            "nonlinear decoding step turns the final coordinates into weights."
        ) as v_:
            self.play(Write(law), FadeIn(tag), run_time=1.6)
            v_.until(0.5)
            self.play(GrowArrow(dec), FadeIn(dl), Write(df), run_time=1.4)
            self.play(Create(wq), FadeIn(wt), FadeIn(wl), FadeIn(w0, scale=2), run_time=1.0)
            self.play(Create(curve), FadeIn(tip, scale=2), FadeIn(cl), run_time=1.2)
        self.wipe()

    # ------------------------------------------------------------------ outro
    def outro(self):
        head = T("What to remember", size=40).to_edge(UP, buff=0.55)
        rows = bullet_rows([
            ("A shared weight couples behaviors.",
             "Raising it fixed ray one, and tripled ray two."),
            ("The correct edit is a curve in weight space.",
             "One weight must divide by what the other gained."),
            ("Adding task vectors loses interactions.",
             "No rule that sees only single skills can recover them."),
            ("Edits add in behavior coordinates, not in weights.",
             "Compose them there, then decode into weights once."),
        ], size=30, buff=0.42)
        rows.next_to(head, DOWN, buff=0.55)
        with self.voice(
            "So: edit in the coordinates where edits add. Then decode into weights, once."
        ) as v_:
            self.play(FadeIn(head), run_time=0.5)
            for i, frac in enumerate([0.0, 0.25, 0.5, 0.75]):
                v_.until(frac)
                self.play(FadeIn(rows[i], shift=RIGHT * 0.3), run_time=0.7)
        nxt = T(r"Next: \ a network that writes networks", size=30, color=C_S)
        nxt.to_edge(DOWN, buff=0.55)
        with self.voice(
            "Next: that decoder has to divide and multiply. Can it be an ordinary "
            "network too?"
        ):
            self.play(FadeIn(nxt, shift=UP * 0.2), run_time=0.8)
        self.wait(0.8)
        self.wipe(run_time=1.0)
