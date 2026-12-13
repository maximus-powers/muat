"""Paper 1 film, part 4: the theorem.

Source: `05_papers/paper1_muat/main.tex`, Theorem 2 and Corollary 3. Errors drawn or
printed here are computed from the decoders of the paper: at single subjects and
requests in the first and third scenes, and as the worst case found on a grid of
subjects and requests in the chart (`ray_worst_error`, `bil_worst_error`).
"""
from paper1_kit import *

U0, V0, Q0 = 0.3, 0.9, 0.45
MESHES = (1, 2, 4, 8, 16, 32, 64)
ETA = 0.15


def tip_error(m: int, v: float, q: float, s2: float | None = None) -> float:
    """|G - F_{q,v}| at the tip of ray 2, where it is largest."""
    a, b = ray_decoder(m, v if s2 is None else s2, q)
    return float(abs(relu(a * b - 1) - v))


class Main(SilentScene):
    def construct(self):
        self.chapter(4, "The theorem")
        self.demo()
        self.chart()
        self.noise()
        self.statement()
        self.corollary()

    # ------------------------------------------------------------------------- demo
    def demo(self):
        rays = Rays([2.0, -0.5, 0])
        floor = rays.floor()
        info = VGroup(M(rf"(u,v)=({U0:.2f},\,{V0:.2f})", size=32, color=C_S),
                      M(rf"q={Q0:.2f}", size=32, color=C_EDIT), M("m=1", size=32))
        info.arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([-4.75, 2.05, 0])
        before = rays.fin(1, 1 + U0, color=WHITE, opacity=0.0, width=2.5)
        before[1].set_stroke(opacity=0.55)
        goal1 = rays.fin(1, 1 + Q0, color=C_EDIT, opacity=0.0, width=4, dashed=True)
        goal2 = rays.fin(2, 1 + V0, color=C_OK, opacity=0.0, width=4, dashed=True)
        a0, b0 = (float(x) for x in ray_decoder(1, V0, Q0))
        b = ValueTracker(b0)
        g1 = rays.fin(1, a0, color=C_W, opacity=0.25)
        g2 = always_redraw(lambda: rays.fin(2, a0 * b.get_value(), color=C_W, opacity=0.25))

        def gap():
            top, want = rays.tip(2, a0 * b.get_value()), rays.tip(2, 1 + V0)
            if abs(top[1] - want[1]) < 0.025:
                return VGroup()
            return VGroup(Line(want, top, color=C_BAD, stroke_width=8))

        err = always_redraw(gap)
        same = M(r"G=F_{q,v}", size=30, color=C_OK).next_to(rays.tip(1, 1 + Q0), UP, buff=0.2)
        cols = (-5.95, -4.7, -3.3)
        head = VGroup(M("m", size=28, color=C_DIM), T("error", size=24, color=C_DIM),
                      M(r"\tfrac{5}{4m^2}", size=30, color=C_DIM))
        for x, item in zip(cols, head):
            item.move_to([x, 0.55, 0])
        rule = Line([cols[0] - 0.35, 0.2, 0], [cols[2] + 0.75, 0.2, 0], color=GREY_D,
                    stroke_width=1.5)

        def row(k, m):
            vals = (str(m), f"{tip_error(m, V0, Q0):.4f}", f"{5 / (4 * m * m):.4f}")
            out = VGroup(*[M(val, size=30).move_to([x, -0.2 - 0.52 * k, 0])
                           for x, val in zip(cols, vals)])
            out[1].set_color(C_BAD)
            return out

        self.cap(r"Run it: a subject $(u, v)$, a request $q$, and the coarsest mesh, $m = 1$.",
                 FadeIn(floor), FadeIn(info), run_time=1.0)
        self.play(FadeIn(before), Create(goal1[1]), Create(goal2[1]), run_time=1.3)
        first = rays.fin(2, a0 * b0, color=C_W, opacity=0.25)
        self.play(FadeIn(g1), FadeIn(first), run_time=1.2)
        self.remove(first)
        self.add(g2)
        self.cap("On the edited ray the decoded network matches the request exactly.")
        self.play(ShowPassingFlash(g1[1].copy().set_stroke(C_OK, width=9), time_width=0.6),
                  FadeIn(same), run_time=1.5)
        self.cap(r"On the protected ray it is off, by no more than $5/(4m^2)$.")
        self.add(err)
        self.play(FadeIn(head), Create(rule), FadeIn(row(0, 1)), run_time=1.0)
        self.cap("Refine the mesh: the same two weights, a better answer.")
        m_lab = info[2]
        for k, m in enumerate((2, 4, 8), start=1):
            new_lab = M(f"m={m}", size=32).move_to(m_lab, aligned_edge=LEFT)
            self.play(b.animate.set_value(float(ray_decoder(m, V0, Q0)[1])),
                      FadeOut(m_lab), FadeIn(new_lab), FadeIn(row(k, m), shift=UP * 0.1),
                      run_time=1.5)
            m_lab = new_lab
            self.wait(0.6)

        # Every subject and every request, at m = 2.
        self.wipe(floor)

        mesh = 2
        u, v, q = ValueTracker(U0), ValueTracker(V0), ValueTracker(Q0)
        sq = ParamSquare([-4.75, 1.15, 0], side=2.1)
        sq_dot = always_redraw(lambda: Dot(sq.p(u.get_value(), v.get_value()), radius=0.1,
                                           color=C_S))
        sl_q = slider("q", q, 0.0, 1.0, length=2.1, color=C_EDIT).move_to([-4.75, -0.8, 0])
        mesh_lab = M(f"m={mesh}", size=32).move_to([-4.75, 2.75, 0])

        def scene_fins():
            uu, vv, qq = u.get_value(), v.get_value(), q.get_value()
            a, bb = (float(x) for x in ray_decoder(mesh, vv, qq))
            faint = rays.fin(1, 1 + uu, color=WHITE, opacity=0.0, width=2.5)
            faint[1].set_stroke(opacity=0.55)
            return VGroup(
                faint,
                rays.fin(1, 1 + qq, color=C_EDIT, opacity=0.0, width=4, dashed=True)[1],
                rays.fin(2, 1 + vv, color=C_OK, opacity=0.0, width=4, dashed=True)[1],
                rays.fin(1, a, color=C_W, opacity=0.25),
                rays.fin(2, a * bb, color=C_W, opacity=0.25),
            )

        fins = always_redraw(scene_fins)
        bound = 5 / (4 * mesh * mesh)
        g_left, g_len = np.array([-6.1, -2.0, 0.0]), 2.9
        track = Line(g_left, g_left + RIGHT * g_len, color=GREY_D, stroke_width=4)
        stop = Line(UP * 0.16, DOWN * 0.16, color=C_OK, stroke_width=4).move_to(track.get_end())
        stop_lab = M(rf"\tfrac{{5}}{{4m^2}}={bound:.4f}", size=26, color=C_OK)
        stop_lab.next_to(stop, UP, buff=0.12).shift(LEFT * 0.4)
        g_title = T("error on the protected ray", size=22, color=C_DIM)
        g_title.next_to(track, DOWN, buff=0.22)

        def now_error() -> float:
            return tip_error(mesh, v.get_value(), q.get_value())

        bar = always_redraw(lambda: Line(
            g_left, g_left + RIGHT * max(0.02, g_len * now_error() / bound), color=C_BAD,
            stroke_width=10))
        self.cap("The bound holds for every subject in the square and every request.",
                 FadeIn(sq.frame), FadeIn(sl_q), FadeIn(mesh_lab), FadeIn(track), FadeIn(stop),
                 FadeIn(stop_lab), FadeIn(g_title), run_time=1.0)
        self.add(fins, sq_dot, bar)
        tau = ValueTracker(0.0)

        def drive(_):
            s = tau.get_value()
            u.set_value(0.5 + 0.44 * np.sin(TAU * s + 4.2))
            v.set_value(0.5 + 0.44 * np.sin(2 * TAU * s + 1.1))
            q.set_value(0.5 - 0.46 * np.cos(1.5 * TAU * s + 0.2))

        # The driver is a separate object: an animated tracker pauses its own updaters.
        driver = VMobject()
        driver.add_updater(drive)
        self.add(driver)
        self.bring_to_back(driver)
        self.play(tau.animate.set_value(1.0), run_time=9.0, rate_func=linear)
        driver.clear_updaters()
        self.wipe()

    # ------------------------------------------------------------------------ chart
    def chart(self):
        w, h, lo, hi = 6.4, 4.3, -5.0, 0.5
        org = np.array([-5.5, -2.3, 0.0])

        def pt(m, val):
            return org + np.array([w * np.log2(m) / np.log2(MESHES[-1]),
                                   h * (np.log10(val) - lo) / (hi - lo), 0.0])

        grid, ticks = VGroup(), VGroup()
        for e in range(-5, 1):
            y = pt(1, 10.0 ** e)[1]
            grid.add(Line([org[0], y, 0], [org[0] + w, y, 0], color=C_DIM if e == -5 else GRID,
                          stroke_width=2 if e == -5 else 1.5))
            ticks.add(M(rf"10^{{{e}}}", size=24, color=C_DIM).next_to([org[0], y, 0], LEFT,
                                                                      buff=0.15))
        for m in MESHES:
            x = pt(m, 1.0)[0]
            ticks.add(Line([x, org[1], 0], [x, org[1] - 0.09, 0], color=C_DIM, stroke_width=2))
            ticks.add(M(str(m), size=24, color=C_DIM).move_to([x, org[1] - 0.32, 0]))
        ticks.add(T("mesh $m$", size=22, color=C_DIM).move_to([org[0] + w + 0.75, org[1] - 0.32,
                                                               0]))
        title = T("largest error", size=22, color=C_DIM)
        title.move_to([org[0] + 0.6, org[1] + h + 0.22, 0])

        def series(fn_bound, fn_found, color):
            line = Line(pt(1, fn_bound(1)), pt(MESHES[-1], fn_bound(MESHES[-1])), color=color,
                        stroke_width=2.5)
            dots = VGroup(*[
                Dot(pt(m, fn_found(m)), radius=0.085, color=color, stroke_color=BG,
                    stroke_width=2).set_z_index(4) for m in MESHES
            ])
            return line, dots

        ray_line, ray_dots = series(lambda m: 5 / (4 * m * m), ray_worst_error, S_W)
        bil_line, bil_dots = series(lambda m: 1 / (8 * m * m), bil_worst_error, S_B)

        def key(color, name, bound_tex):
            swatch_l = Line(LEFT * 0.3, RIGHT * 0.3, color=color, stroke_width=2.5)
            swatch_d = Dot(radius=0.085, color=color)
            rows = VGroup(
                T(name, size=26),
                VGroup(swatch_l, M(r"\text{bound}\ \ " + bound_tex, size=26, color=C_DIM))
                .arrange(RIGHT, buff=0.25),
                VGroup(swatch_d, T("worst case found", size=22, color=C_DIM))
                .arrange(RIGHT, buff=0.25),
            ).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
            rows[2].shift(RIGHT * 0.2)
            return rows

        keys = VGroup(key(S_W, "two rays", r"\tfrac{5}{4m^2}"),
                      key(S_B, "bilinear", r"\tfrac{1}{8m^2}"))
        keys.arrange(DOWN, buff=0.55, aligned_edge=LEFT).move_to([4.4, 0.75, 0])
        step = VGroup(
            Line(pt(4, 5 / 64), pt(8, 5 / 64), color=WHITE, stroke_width=2),
            Line(pt(8, 5 / 64), pt(8, 5 / 256), color=WHITE, stroke_width=2),
        )
        step_lab = M(r"\times\tfrac14", size=28).next_to(step[1], RIGHT, buff=0.12)
        step_note = M(r"m\to 2m:\quad\text{bound}\to\tfrac14\,\text{bound}", size=28)
        step_note.move_to([4.4, -1.75, 0])

        self.cap("The worst case found on a grid of subjects and requests, against the bounds.",
                 FadeIn(grid), FadeIn(ticks), FadeIn(title), run_time=1.0)
        self.play(Create(ray_line), Create(bil_line), FadeIn(keys), run_time=1.5)
        self.play(LaggedStart(*[FadeIn(d, scale=2.0) for d in ray_dots], lag_ratio=0.12),
                  LaggedStart(*[FadeIn(d, scale=2.0) for d in bil_dots], lag_ratio=0.12),
                  run_time=2.0)
        self.cap(r"Both fall like $1/m^2$: fourfold for every doubling of the mesh.")
        self.play(Create(step), FadeIn(step_lab), FadeIn(step_note), run_time=1.3)
        self.wipe()

    # ------------------------------------------------------------------------ noise
    def noise(self):
        mesh, vv, qq = 8, 0.6, Q0
        rays = Rays([2.0, -0.5, 0])
        floor = rays.floor()
        goal1 = rays.fin(1, 1 + qq, color=C_EDIT, opacity=0.0, width=4, dashed=True)[1]
        goal2 = rays.fin(2, 1 + vv, color=C_OK, opacity=0.0, width=4, dashed=True)[1]
        d1, d2 = ValueTracker(0.0), ValueTracker(0.0)

        def decoded():
            a, b = (float(x) for x in ray_decoder(mesh, vv + d2.get_value(), qq))
            return VGroup(rays.fin(1, a, color=C_W, opacity=0.25),
                          rays.fin(2, a * b, color=C_W, opacity=0.25))

        fins = always_redraw(decoded)
        lo, hi = rays.p(2, 1, vv - ETA), rays.p(2, 1, vv + ETA)
        strip = Polygon(lo + LEFT * 0.2, lo + RIGHT * 0.2, hi + RIGHT * 0.2, hi + LEFT * 0.2,
                        stroke_color=C_OK, stroke_width=1.5, fill_color=C_OK, fill_opacity=0.25)
        strip.set_z_index(-1)
        strip_lab = M(r"v\pm\eta", size=28, color=C_OK).next_to(strip, LEFT, buff=0.2)
        read = always_redraw(lambda: Dot(rays.p(2, 1, vv + d2.get_value()), radius=0.1,
                                         color=C_S).set_z_index(5))

        rows = VGroup(
            VGroup(M(r"s_1=u+\delta_1=", size=32, color=C_S),
                   live_number(lambda: U0 + d1.get_value(), places=2, size=32, color=C_S)),
            VGroup(M(r"s_2=v+\delta_2=", size=32, color=C_S),
                   live_number(lambda: vv + d2.get_value(), places=2, size=32, color=C_S)),
            VGroup(M(rf"\eta={ETA:.2f},\quad m={mesh}", size=30, color=C_DIM)),
        )
        for k, r in enumerate(rows):
            r[0].move_to([-4.9, 1.9 - 0.75 * k, 0], aligned_edge=LEFT)
            r[0].shift(LEFT * 1.4)
            if len(r) > 1:
                anchor = r[0]
                r[1].next_to(anchor, RIGHT, buff=0.15)
                r[1].add_updater(lambda d, anchor=anchor: d.next_to(anchor, RIGHT, buff=0.15))
        bound = M(r"\|G-F_{q,v}\|_D\ \le\ ", r"\eta", r"+\frac{5}{4m^2}", size=38)
        bound.move_to([-4.2, -1.3, 0])
        bound[1].set_color(C_OK)
        free = M(r"\delta_1\in\mathbb{R}", size=34, color=C_S).next_to(bound, DOWN, buff=0.4)

        self.cap(r"Now let the second reading be off by up to $\eta$.", FadeIn(floor),
                 Create(goal1), Create(goal2), FadeIn(rows[1]), FadeIn(rows[2]), run_time=1.2)
        self.add(fins, read)
        self.play(FadeIn(strip), FadeIn(strip_lab), run_time=0.8)
        for val, rt in ((ETA, 1.5), (-ETA, 2.2), (0.09, 1.4)):
            self.play(d2.animate.set_value(val), run_time=rt)
        self.cap(r"The error grows by $\eta$, and no more.")
        self.play(Write(bound), run_time=1.6)
        for val, rt in ((ETA, 1.3), (-0.05, 1.5)):
            self.play(d2.animate.set_value(val), run_time=rt)
        self.cap("The first reading may be anything at all. The request overrides it.",
                 FadeIn(rows[0]))
        for val in (6.95, -3.4, 0.66, 40.7, -0.3, 0.0):
            d1.set_value(val)
            self.wait(0.55)
        self.play(FadeIn(free), run_time=0.7)
        self.wipe()

    # -------------------------------------------------------------------- statement
    def statement(self):
        head = T("Theorem", size=40).move_to(UP * 2.95)
        every = M(r"\text{for every}\quad (u,v)\in[0,1]^2,\quad q\in[0,1],\quad m\ge 1,\quad"
                  r"\delta_1\in\mathbb{R},\quad |\delta_2|\le\eta", size=30, color=C_DIM)
        every.next_to(head, DOWN, buff=0.3)

        def panel_of(title, lines, x):
            box = RoundedRectangle(width=6.3, height=3.0, corner_radius=0.14,
                                   stroke_color=GREY_D, stroke_width=1.5,
                                   fill_color="#141a22", fill_opacity=1.0).move_to([x, 0.0, 0])
            name = T(title, size=26, color=C_S).next_to(box.get_top(), DOWN, buff=0.2)
            body = VGroup(*[M(t, size=32) for t in lines]).arrange(DOWN, buff=0.3)
            body.move_to(box.get_center() + DOWN * 0.3)
            return VGroup(box, name, body)

        ray = panel_of("two rays", (
            r"G=F_{q,v}\quad\text{on ray 1}",
            r"\|G-F_{u,v}\|_{D_2}\ \le\ \eta+\tfrac{5}{4m^2}",
            r"\|G-F_{q,v}\|_{D}\ \le\ \eta+\tfrac{5}{4m^2}",
        ), -3.35)
        bil = panel_of("bilinear coefficient", (
            r"\|N-B_{u,v}\|_{P_0}\ \le\ \eta",
            r"\|N-B_{q,v}\|_{P}\ \le\ 2\eta+\tfrac{1}{8m^2}",
        ), 3.35)
        copy = M(r"\text{copy:}\quad |\delta_1|\le\eta,\ \ q=c(s_1)\quad\Longrightarrow\quad"
                 r"\|N-B_{u,v}\|_{P}\ \le\ 4\eta+\tfrac{1}{8m^2}", size=32)
        copy.move_to(DOWN * 2.15)

        self.cap("The full statement, for both families.", FadeIn(head), FadeIn(every),
                 run_time=1.0)
        self.play(FadeIn(ray, shift=UP * 0.15), run_time=1.0)
        self.wait(2.2)
        self.play(FadeIn(bil, shift=UP * 0.15), run_time=1.0)
        self.wait(2.2)
        self.cap("A copy uses the first reading as its request. Both must be accurate.")
        self.play(Write(copy), run_time=1.8)
        self.wait(1.5)
        self.wipe()

    # -------------------------------------------------------------------- corollary
    def corollary(self):
        def row_of(items, y, colors):
            chips = VGroup(*[chip(text, color=col, size=26, pad=0.5, height=0.78)
                             for text, col in zip(items, colors)])
            chips.arrange(RIGHT, buff=0.75).move_to([0.75, y, 0])
            arrows = VGroup(*[flow_arrow(chips[k].get_right(), chips[k + 1].get_left())
                              for k in range(len(chips) - 1)])
            return chips, arrows

        meta, meta_arrows = row_of(
            (r"tolerance $\epsilon$", r"mesh $m>5/\epsilon$", r"decoder $H_m$",
             "every subject, request, input"), 0.1, (C_OK, WHITE, WHITE, C_S))
        classic, classic_arrows = row_of(
            (r"function $f$,\ tolerance $\epsilon$", r"weights $\theta$", "every input $x$"),
            2.1, (GREY_D, GREY_D, GREY_D))
        tags = VGroup(T("classical", size=22, color=C_DIM).next_to(classic, LEFT, buff=0.35),
                      T("one level up", size=22, color=C_DIM).next_to(meta, UP, buff=0.3))
        tags[1].align_to(meta, LEFT)
        table = VGroup(*[
            M(rf"\epsilon={eps:g}\ \ \Rightarrow\ \ m={int(5 / eps) + 1}", size=32)
            for eps in (0.5, 0.1, 0.01)
        ]).arrange(RIGHT, buff=0.9).move_to(DOWN * 1.7)
        table.set_color(C_DIM)

        self.cap("So the tolerance fixes the mesh, and the mesh fixes the decoder,",
                 FadeIn(meta[0]), FadeIn(tags[1]), run_time=0.9)
        self.play(GrowArrow(meta_arrows[0]), FadeIn(meta[1], shift=RIGHT * 0.2), run_time=1.0)
        self.play(FadeIn(table), run_time=0.8)
        self.play(GrowArrow(meta_arrows[1]), FadeIn(meta[2], shift=RIGHT * 0.2), run_time=1.0)
        self.cap("before any subject or request is seen.")
        self.play(GrowArrow(meta_arrows[2]), FadeIn(meta[3], shift=RIGHT * 0.2), run_time=1.2)
        self.cap("The same order of choice as the classical theorem, one level up.")
        self.play(FadeIn(classic), FadeIn(classic_arrows), FadeIn(tags[0]), run_time=1.4)
        self.wipe(run_time=1.0)
