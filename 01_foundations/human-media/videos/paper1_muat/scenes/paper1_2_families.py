"""Paper 1 film, part 2: the two families.

Source: `05_papers/paper1_muat/main.tex`, section 2, paragraphs "Two rays" and
"A bilinear coefficient". Every fin and curve is drawn from those formulas.
"""
from paper1_kit import *

U0, V0, Q = 0.3, 0.5, 0.9


class Main(SilentScene):
    def construct(self):
        self.chapter(2, "Two families")
        self.two_rays()
        self.bilinear()
        self.needs()

    # --------------------------------------------------------------------- two rays
    def two_rays(self):
        rays = Rays([1.6, -0.25, 0])
        floor = rays.floor()
        form = M(r"F_{u,v}(x)=\sigma\bigl(", r"(1+u)", r"\,x_1+", r"(1+v)", r"\,x_2-1\bigr)",
                 size=38).move_to(UP * 3.0 + RIGHT * 1.2)
        relu_note = M(r"\sigma(r)=\max(0,r)", size=26, color=C_DIM).next_to(form, DOWN, buff=0.22)
        u, v = ValueTracker(U0), ValueTracker(V0)
        fin1 = always_redraw(lambda: rays.fin(1, 1 + u.get_value()))
        fin2 = always_redraw(lambda: rays.fin(2, 1 + v.get_value()))
        sq = ParamSquare([-4.6, 0.0, 0], side=2.5)
        sq_title = T("subjects", size=24, color=C_DIM).next_to(sq.box, UP, buff=0.2)

        def mark():
            here = sq.p(u.get_value(), v.get_value())
            return VGroup(
                DashedLine(sq.p(u.get_value(), 0), here, color=C_DIM, stroke_width=1.5,
                           dash_length=0.06),
                DashedLine(sq.p(0, v.get_value()), here, color=C_DIM, stroke_width=1.5,
                           dash_length=0.06),
                Dot(here, radius=0.1, color=C_S),
            )

        dot = always_redraw(mark)

        def probe(ray, tr, name, side):
            def bar():
                base, top = rays.p(ray, 1), rays.tip(ray, 1 + tr.get_value())
                return VGroup(Line(base, top, color=C_S, stroke_width=4),
                              Dot(top, radius=0.09, color=C_S), Dot(base, radius=0.06, color=C_S))

            lab = M(name, size=34, color=C_S)
            lab.add_updater(lambda m: m.move_to(
                rays.p(ray, 1, 0.5 * tr.get_value()) + side * 0.32))
            return VGroup(always_redraw(bar), lab)

        pr1, pr2 = probe(1, u, "u", RIGHT), probe(2, v, "v", LEFT)
        s_form = M(r"S(F_{u,v})=\bigl(F_{u,v}(1,0),\ F_{u,v}(0,1)\bigr)=", r"(u,\ v)", size=34)
        s_form.move_to(DOWN * 2.3 + RIGHT * 0.6)
        s_form[1].set_color(C_S)

        self.cap("Family one. A single ReLU unit, watched along two rays.", Write(form),
                 run_time=1.6)
        self.play(FadeIn(relu_note), FadeIn(floor), run_time=1.3)
        s1, s2 = rays.fin(1, 1 + U0), rays.fin(2, 1 + V0)
        self.play(FadeIn(s1), FadeIn(s2), run_time=1.0)
        self.remove(s1, s2)
        self.add(fin1, fin2)

        self.cap(r"Each subject is a point $(u, v)$ of the unit square.", FadeIn(sq.frame),
                 FadeIn(sq_title))
        self.add(dot)
        for uu, vv, rt in ((0.9, 0.2, 1.7), (0.15, 0.85, 1.9), (U0, V0, 1.5)):
            self.play(u.animate.set_value(uu), v.animate.set_value(vv), run_time=rt)

        self.cap(r"Evaluate at the two ray tips. The readings are $u$ and $v$.")
        self.add(pr1, pr2)
        self.play(Write(s_form), run_time=1.6)
        for uu, vv, rt in ((0.75, 0.9, 1.6), (U0, V0, 1.4)):
            self.play(u.animate.set_value(uu), v.animate.set_value(vv), run_time=rt)

        # The edit operator.
        goal1 = rays.fin(1, 1 + Q, color=C_EDIT, opacity=0.0, width=4, dashed=True)
        ghost2 = rays.fin(2, 1 + V0, color=C_OK, opacity=0.0, width=4, dashed=True)
        q_lab = M("q", size=34, color=C_EDIT).next_to(rays.tip(1, 1 + Q), RIGHT, buff=0.2)
        keep = T("keep", size=24, color=C_OK).next_to(rays.tip(2, 1 + V0), LEFT, buff=0.22)
        q_arrow = Arrow(sq.p(U0, V0), sq.p(Q, V0), buff=0.14, color=C_EDIT, stroke_width=4,
                        tip_length=0.16)
        q_dot = Circle(radius=0.1, color=C_EDIT, stroke_width=3).move_to(sq.p(Q, V0))
        q_pair = M("(q,v)", size=26, color=C_EDIT).next_to(q_dot, UP, buff=0.12)
        t_form = M(r"T_q\,F_{u,v}=F_{q,v}", size=38, color=C_EDIT).move_to(s_form)
        for grp in (pr1, pr2):
            for sub in grp.get_family():
                sub.clear_updaters()
        self.cap(r"The edit: replace $u$ by a request $q$. Keep $v$.", FadeOut(pr1),
                 FadeOut(pr2), FadeOut(s_form))
        self.play(GrowArrow(q_arrow), FadeIn(q_dot), FadeIn(q_pair), Write(t_form),
                  run_time=1.2)
        self.play(Create(goal1[1]), FadeIn(q_lab), run_time=1.0)
        self.play(Create(ghost2[1]), FadeIn(keep), run_time=1.0)

        # The receiving network.
        g_form = M(r"G_{a,b}(x)=\sigma\bigl(", r"a", r"\,(x_1+", r"b", r"\,x_2)-1\bigr)",
                   size=38).move_to(form)
        g_form[1].set_color(C_W)
        g_form[3].set_color(C_W)
        a, b = ValueTracker(1 + U0), ValueTracker((1 + V0) / (1 + U0))
        g1 = always_redraw(lambda: rays.fin(1, a.get_value(), color=C_W, opacity=0.25))
        g2 = always_redraw(lambda: rays.fin(2, a.get_value() * b.get_value(), color=C_W,
                                            opacity=0.25))
        sl_a = slider("a", a, 1.0, 2.0, color=C_W).move_to([-4.6, 1.25, 0])
        sl_b = slider("b", b, 0.5, 2.0, color=C_W).move_to([-4.6, 0.45, 0])
        note = VGroup(M(r"\text{ray 1:}\quad\sigma(a\,x_1-1)", size=28, color=C_DIM),
                      M(r"\text{ray 2:}\quad\sigma(a\,b\,x_2-1)", size=28, color=C_DIM))
        note.arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([-4.6, -0.75, 0])
        before1 = rays.fin(1, 1 + U0, color=WHITE, opacity=0.0, width=2.5)
        before1[1].set_stroke(opacity=0.55)
        for m in (fin1, fin2, dot):
            m.clear_updaters()
        self.cap(r"The receiving network has two weights, $a$ and $b$.",
                 FadeOut(VGroup(sq.frame, sq_title, dot, q_arrow, q_dot, q_pair)),
                 FadeOut(relu_note), ReplacementTransform(form, g_form), run_time=1.2)
        self.play(FadeIn(sl_a), FadeIn(sl_b), FadeIn(note), run_time=1.0)
        st1 = rays.fin(1, a.get_value(), color=C_W, opacity=0.25)
        st2 = rays.fin(2, a.get_value() * b.get_value(), color=C_W, opacity=0.25)
        self.play(FadeOut(fin1), FadeOut(fin2), FadeIn(before1), FadeIn(st1), FadeIn(st2),
                  run_time=1.0)
        self.remove(st1, st2)
        self.add(g1, g2)
        self.wait(0.6)

        def gap():
            top, want = rays.tip(2, a.get_value() * b.get_value()), rays.tip(2, 1 + V0)
            if abs(top[1] - want[1]) < 0.04:
                return VGroup()
            return VGroup(Line(want, top, color=C_BAD, stroke_width=7))

        err = always_redraw(gap)
        moved = T("moved", size=24, color=C_BAD)
        moved.next_to(rays.tip(2, (1 + Q) * (1 + V0) / (1 + U0)), UP, buff=0.18)
        self.cap(r"Raising $a$ to meet the request drags the protected ray along.")
        self.add(err)
        self.play(a.animate.set_value(1 + Q), run_time=2.4)
        self.play(FadeIn(moved), run_time=0.5)

        sol = M(r"a=1+q", r"\qquad b=", r"\frac{1+v}{1+q}", size=38)
        sol.move_to(DOWN * 2.25 + RIGHT * 0.3)
        sol_box = boxed(sol[2], color=C_S)
        sol_lab = T("a quotient", size=26, color=C_S).next_to(sol_box, RIGHT, buff=0.25)
        self.cap(r"So $b$ has to absorb a quotient.", FadeOut(moved))
        self.play(b.animate.set_value((1 + V0) / (1 + Q)), run_time=2.4)
        self.play(FadeOut(t_form), Write(sol), run_time=1.4)
        self.play(Create(sol_box), FadeIn(sol_lab), run_time=0.8)

        # Weight space.
        wax = axes([1, 2, 0.5], [0.5, 2, 0.5], 3.2, 3.2, places=1, xplaces=1)
        wax.move_to([-4.55, 0.35, 0])
        wl = VGroup(M("a", size=30, color=C_W).next_to(wax.x_axis, DOWN, buff=0.15),
                    M("b", size=30, color=C_W).next_to(wax.y_axis.get_end(), UP, buff=0.12))
        fam = VGroup(*[
            wax.plot(lambda t, vv=vv: (1 + vv) / t, x_range=[1, 2, 0.02], color=C_W,
                     stroke_width=3.5 if vv == V0 else 1.5,
                     stroke_opacity=1.0 if vv == V0 else 0.45)
            for vv in (0.0, 0.25, 0.5, 0.75, 1.0)
        ])
        fam_labs = VGroup(
            M("v=0", size=22, color=C_DIM).next_to(wax.c2p(2, 0.5), RIGHT, buff=0.1),
            M("v=1", size=22, color=C_DIM).next_to(wax.c2p(2, 1.0), RIGHT, buff=0.1),
        )
        wdot = always_redraw(lambda: Dot(wax.c2p(a.get_value(), b.get_value()), radius=0.1,
                                         color=WHITE).set_z_index(4))
        for grp in (sl_a, sl_b):
            for sub in grp.get_family():
                sub.clear_updaters()
        err.clear_updaters()
        self.cap("In weight space the exact answers trace a curve.",
                 FadeOut(VGroup(sl_a, sl_b, note)), FadeOut(goal1[1]), FadeOut(q_lab),
                 FadeOut(err))
        self.play(Create(wax), FadeIn(wl), run_time=0.9)
        self.play(LaggedStart(*[Create(c) for c in fam], lag_ratio=0.15), FadeIn(fam_labs),
                  run_time=1.6)
        self.add(wdot)
        b.add_updater(lambda t: t.set_value((1 + V0) / a.get_value()))
        self.add(b)
        for target, rt in ((1.0, 2.2), (2.0, 3.0), (1.55, 1.6)):
            self.play(a.animate.set_value(target), run_time=rt)
        b.clear_updaters()
        self.wipe()

    # --------------------------------------------------------------------- bilinear
    def bilinear(self):
        l_form = M(r"L_{u,v}(X)=X_{00}+v\,X_{01}+u\,X_{10}+uv\,X_{11}", size=34)
        l_form.move_to(UP * 3.0 + RIGHT * 1.1)
        b_form = M(r"B_{u,v}(X,t)=\tfrac12\bigl\{\sigma(L_{u,v}(X)+t)+\sigma(L_{u,v}(X)-t)\bigr\}",
                   size=34).next_to(l_form, DOWN, buff=0.3)
        cells = cell_grid(1.3).move_to([-3.3, -0.3, 0])
        xlab = VGroup(*[
            M(f"X_{{{i}{j}}}", size=20, color=C_DIM).move_to(
                cells[2 * i + j].get_corner(UL) + np.array([0.36, -0.24, 0]))
            for i in range(2) for j in range(2)
        ])
        coefs = VGroup(*[M(t, size=40).move_to(cells[k].get_center() + DOWN * 0.1)
                         for k, t in enumerate(("1", "v", "u", "uv"))])
        row_w = VGroup(M("1", size=38, color=C_S).next_to(cells[0], LEFT, buff=0.4),
                       M("u", size=38, color=C_S).next_to(cells[2], LEFT, buff=0.4))
        col_w = VGroup(M("1", size=38, color=C_S).next_to(cells[0], UP, buff=0.3),
                       M("v", size=38, color=C_S).next_to(cells[1], UP, buff=0.3))
        VGroup(xlab, coefs).set_z_index(2)
        ranges = T(r"entries of $X$ in $[-1,1]$,\ \ $|t|\le 1$", size=24, color=C_DIM)
        ranges.next_to(cells, DOWN, buff=0.4)

        ax = axes([-2, 2, 1], [0, 2, 1], 4.6, 2.5).move_to([3.7, -0.35, 0])
        axl = VGroup(M("L", size=28, color=C_DIM).next_to(ax.x_axis.get_end(), RIGHT, buff=0.12),
                     T("output", size=22, color=C_DIM).next_to(ax.y_axis.get_end(), UP,
                                                               buff=0.12))
        t = ValueTracker(0.0)

        def out_curve():
            tt = abs(t.get_value())
            line = polyline(ax, [(-2, 0), (-tt, 0), (tt, tt), (2, 2)], color=WHITE,
                            stroke_width=4)
            kinks = VGroup(*[Dot(ax.c2p(x, y), radius=0.07, color=C_W)
                             for x, y in ((-tt, 0), (tt, tt))])
            return VGroup(line, kinks)

        curve = always_redraw(out_curve)
        sl_t = slider("t", t, 0.0, 1.0, length=2.2).next_to(ax, DOWN, buff=0.5)

        self.cap(r"Family two. The input is a 2 by 2 matrix $X$ and a number $t$.",
                 FadeIn(cells), FadeIn(xlab), FadeIn(ranges), run_time=1.0)
        self.cap(r"Weight the rows by $(1, u)$ and the columns by $(1, v)$.",
                 FadeIn(row_w, shift=RIGHT * 0.2), FadeIn(col_w, shift=DOWN * 0.2))
        self.play(LaggedStart(*[
            ReplacementTransform(VGroup(row_w[k // 2].copy(), col_w[k % 2].copy()), coefs[k])
            for k in range(4)
        ], lag_ratio=0.45), run_time=3.0)
        self.play(Write(l_form), run_time=1.6)

        self.cap(r"Two ReLU units read $L + t$ and $L - t$. The output is their average.",
                 Write(b_form), run_time=1.6)
        self.play(Create(ax), FadeIn(axl), FadeIn(sl_t), run_time=1.0)
        first = out_curve()
        self.play(Create(first[0]), run_time=1.0)
        self.remove(first)
        self.add(curve)
        self.play(t.animate.set_value(0.9), run_time=1.8)
        self.play(t.animate.set_value(0.35), run_time=1.2)

        probe_forms = M(r"B_{u,v}(E_{10},0)=u", r"\qquad", r"B_{u,v}(E_{01},0)=v", size=32,
                        color=C_S).move_to(ranges)
        lit = [cells[k].copy().set_fill(C_S, opacity=0.35).set_stroke(C_S, width=4)
               for k in (2, 1)]
        pd = Dot(ax.c2p(U0, U0), radius=0.1, color=C_S).set_z_index(5)
        self.cap(r"Probe one cell at a time. The readings are $u$ and $v$ again.",
                 FadeOut(ranges))
        self.play(t.animate.set_value(0.0), run_time=0.8)
        for cell in lit:
            cell.set_z_index(1)
        self.play(FadeIn(lit[0]), FadeIn(probe_forms[0]), FadeIn(pd, scale=2.0), run_time=1.0)
        self.wait(1.0)
        self.play(FadeOut(lit[0]), FadeIn(lit[1]), FadeIn(probe_forms[2]),
                  pd.animate.move_to(ax.c2p(V0, V0)), run_time=1.2)
        self.wait(0.8)

        q_row = M("q", size=38, color=C_EDIT).move_to(row_w[1])
        q_coefs = (M("q", size=40, color=C_EDIT).move_to(coefs[2]),
                   M(r"q\,v", size=40, color=C_EDIT).move_to(coefs[3]))
        prod_box = boxed(cells[3], color=C_EDIT, buff=0.0, width=4)
        prod_lab = T("a product", size=26, color=C_EDIT).next_to(cells[3], RIGHT, buff=0.25)
        self.cap(r"The edit replaces the row weight $u$ by $q$.", FadeOut(lit[1]), FadeOut(pd),
                 FadeOut(probe_forms))
        self.play(Transform(row_w[1], q_row), run_time=0.9)
        self.play(Transform(coefs[2], q_coefs[0]), Transform(coefs[3], q_coefs[1]),
                  run_time=1.2)
        self.play(Create(prod_box), FadeIn(prod_lab), run_time=0.9)

        shade = VGroup(*[
            Square(side_length=1.3, stroke_width=0, fill_color=BG, fill_opacity=0.78)
            .move_to(cells[k]) for k in (2, 3)
        ]).set_z_index(3)
        top_box = SurroundingRectangle(VGroup(cells[0], cells[1]), color=C_OK, buff=0.0,
                                       stroke_width=4)
        p0 = M(r"P_0:\ \ X_{10}=X_{11}=0", size=30, color=C_OK).next_to(cells, DOWN, buff=0.4)
        self.cap("Inputs with an empty second row never meet the edit, and must not change.",
                 FadeOut(prod_box), FadeOut(prod_lab))
        self.play(FadeIn(shade), Create(top_box), FadeIn(p0), run_time=1.3)
        self.wipe()

    # ------------------------------------------------------------------- what is needed
    def needs(self):
        left = VGroup(T("two rays", size=26, color=C_DIM),
                      M(r"b=", r"\frac{1+v}{1+q}", size=46)).arrange(DOWN, buff=0.45)
        right = VGroup(T("bilinear coefficient", size=26, color=C_DIM),
                       M(r"w_\pm=\bigl(1,\ v,\ q,\ \,", r"q\,v", r"\,,\ \pm1\bigr)", size=46))
        right.arrange(DOWN, buff=0.45)
        VGroup(left, right).arrange(RIGHT, buff=1.7, aligned_edge=UP).move_to(UP * 1.35)
        b1, b2 = boxed(left[1][1], color=C_BAD), boxed(right[1][1], color=C_BAD, buff=0.08)
        l1 = T("a quotient", size=26, color=C_BAD).next_to(b1, DOWN, buff=0.2)
        l2 = T("a product", size=26, color=C_BAD).next_to(b2, DOWN, buff=0.2)
        hinge = VMobject(color=C_W, stroke_width=5)
        hinge.set_points_as_corners([[-1.5, 0, 0], [0, 0, 0], [1.3, 1.1, 0]])
        hinge_lab = M(r"\sigma(r)=\max(0,r)", size=34)
        VGroup(hinge, hinge_lab).arrange(RIGHT, buff=0.7).move_to(DOWN * 1.75)

        self.cap("One family asks the decoder for a quotient, the other for a product.",
                 FadeIn(left), FadeIn(right), run_time=1.0)
        self.play(Create(b1), FadeIn(l1), Create(b2), FadeIn(l2), run_time=1.0)
        self.cap("A ReLU network is piecewise linear. It computes neither exactly.")
        self.play(Create(hinge), FadeIn(hinge_lab), run_time=1.4)
        self.wipe(run_time=1.0)
