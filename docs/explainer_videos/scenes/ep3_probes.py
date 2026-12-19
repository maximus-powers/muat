"""Episode 3 - How many questions?

Lean sources (ProbeTomography):
  drop_smoothness_spike_counterexample, lipschitz_fill_distance_bound,
  collinear_probe_collision, probe_lower_bound_collision,
  fiber_radius_pointwise_lower_bound, fiber_radius_extremum,
  two_ray_exact_geometry, one_scalar_square_lower_bound
"""
from common import *


def f_true(x):
    return 0.6 + 0.45 * np.sin(1.5 * x) + 0.1 * x


def band(ax, probes, slope=1.0, ylo=0.0, yhi=2.0, n=320, **style):
    """Region allowed by a slope limit once the probe values are known."""
    X = np.linspace(0, 4, n)
    P = np.array(probes, dtype=float)
    Y = f_true(P)
    up = np.min(Y[None, :] + slope * np.abs(X[:, None] - P[None, :]), axis=1).clip(ylo, yhi)
    lo = np.max(Y[None, :] - slope * np.abs(X[:, None] - P[None, :]), axis=1).clip(ylo, yhi)
    pts = [ax.c2p(x, u) for x, u in zip(X, up)]
    pts += [ax.c2p(x, v) for x, v in zip(X[::-1], lo[::-1])]
    kw = {"stroke_width": 1.5, "stroke_color": C_S, "fill_color": C_S, "fill_opacity": 0.22}
    kw.update(style)
    return Polygon(*pts, **kw)


class Main(NarratedScene):
    def construct(self):
        self.intro()
        self.spike_and_slope()
        self.counting()
        self.fiber()
        self.two_ray()
        self.one_scalar()
        self.outro()

    def intro(self):
        with self.voice(
            "Last time, we described a network by its signature: its answers to a fixed "
            "list of probe inputs. But a list is finite, and a function is not. So how "
            "much does a signature really tell you?"
        ):
            self.title_card(3, "How many questions?",
                            "what a finite set of probes can and cannot pin down")
        self.wipe()

    # ------------------------------------------------------- spike and slope
    def spike_and_slope(self):
        ax = axes([0, 4, 1], [0, 2, 1], 9.4, 3.7, numbers=False).move_to(DOWN * 0.55)
        xl = M("x", size=30).next_to(ax.x_axis.get_end(), RIGHT, buff=0.15)
        curve = ax.plot(f_true, x_range=[0, 4], color=C_W, stroke_width=6)
        p4 = [0.5, 1.5, 2.5, 3.5]
        p8 = [0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75]

        def dots(xs, r=0.1):
            return VGroup(*[Dot(ax.c2p(x, f_true(x)), radius=r, color=C_S).set_z_index(5)
                            for x in xs])

        d4 = dots(p4)
        stems = VGroup(*[DashedLine(ax.c2p(x, 0), ax.c2p(x, f_true(x)), color=C_S,
                                    stroke_width=2) for x in p4])
        head = T("Same answers at every probe", size=32).to_edge(UP, buff=0.4)
        fl = M("f", size=36, color=C_W).next_to(ax.c2p(4, f_true(4)), UR, buff=0.1)

        with self.voice(
            "With no further assumptions, the answer is: almost nothing. Here is a "
            "function, and here are its probes."
        ) as v:
            self.play(Create(ax), FadeIn(xl), run_time=0.9)
            self.play(Create(curve), FadeIn(fl), run_time=1.4)
            v.until(0.65)
            self.play(LaggedStart(*[Create(s) for s in stems], lag_ratio=0.15),
                      LaggedStart(*[FadeIn(d, scale=2) for d in d4], lag_ratio=0.15),
                      run_time=1.3)

        xs = 2.0
        g = DashedVMobject(ax.plot(f_true, x_range=[0, 4], color=C_BAD, stroke_width=4),
                           num_dashes=64, dashed_ratio=0.5)
        needle = Line(ax.c2p(xs, f_true(xs)), ax.c2p(xs, f_true(xs) + 1), color=C_BAD,
                      stroke_width=3)
        tip = Dot(ax.c2p(xs, f_true(xs) + 1), radius=0.09, color=C_BAD).set_z_index(5)
        hole = Circle(radius=0.09, color=C_BAD, stroke_width=3).move_to(ax.c2p(xs, f_true(xs)))
        hole.set_fill(BG, opacity=1).set_z_index(5)
        gl = M("g", size=36, color=C_BAD).next_to(tip, RIGHT, buff=0.15)
        one = Brace(needle, LEFT, buff=0.1, color=C_BAD)
        onel = M("1", size=32, color=C_BAD).next_to(one, LEFT, buff=0.1)
        xstar = M(r"x^{\ast}", size=30, color=C_BAD).next_to(ax.c2p(xs, 0), DOWN, buff=0.35)
        claim = M(r"g(x_i)=f(x_i)\ \text{ at every probe,}\qquad"
                  r"\bigl|g(x^{\ast})-f(x^{\ast})\bigr|=1", size=32)
        claim.next_to(head, DOWN, buff=0.3)
        tag = lean_tag("drop_smoothness_spike_counterexample")
        with self.voice(
            "Now here is a second function. It agrees at every single probe. But at one "
            "point that nobody asked about, it is off by a full unit. The two signatures "
            "are identical."
        ) as v:
            self.play(FadeIn(head), Create(g), run_time=1.3)
            v.until(0.38)
            self.play(Create(needle), FadeIn(tip, scale=2), FadeIn(hole), FadeIn(gl),
                      FadeIn(xstar), run_time=1.0)
            self.play(FadeIn(one), FadeIn(onel), run_time=0.6)
            v.until(0.8)
            self.play(Write(claim), FadeIn(tag), run_time=1.6)

        head2 = T("Add a promise: slope at most $L$", size=32).to_edge(UP, buff=0.4)
        cone = band(ax, [1.5])
        with self.voice(
            "To rule that out, you need a promise about how fast the function can "
            "change. Say its slope never exceeds L. Then a single probe traps the "
            "function inside a cone."
        ) as v:
            self.play(FadeOut(VGroup(g, needle, tip, hole, gl, one, onel, xstar, claim, tag)),
                      Transform(head, head2), run_time=1.0)
            v.until(0.55)
            self.play(FadeIn(cone), Indicate(d4[1], color=C_S, scale_factor=1.6),
                      run_time=1.3)

        b4 = band(ax, p4)
        with self.voice(
            "Every probe gives a cone, and the function has to lie inside all of them at "
            "once. What is left is a narrow band."
        ):
            self.play(Transform(cone, b4), run_time=2.2)

        thm = M(r"\bigl|f(x)-g(x)\bigr|\ \le\ \varepsilon+2Lh", size=44)
        thm.next_to(head, DOWN, buff=0.28)
        legend = M(r"h:\ \text{farthest any input is from a probe}\qquad"
                   r"\varepsilon:\ \text{disagreement at the probes}", size=24, color=C_DIM)
        legend.to_edge(DOWN, buff=0.75)
        tag2 = lean_tag("lipschitz_fill_distance_bound")
        with self.voice(
            "That is the whole theorem. If no input is farther than h from a probe, then "
            "two such functions that agree at the probes, to within epsilon, agree "
            "everywhere to within epsilon plus two L h."
        ) as v:
            v.until(0.12)
            self.play(Write(thm), run_time=1.6)
            self.play(FadeIn(legend), FadeIn(tag2), run_time=0.8)

        d8 = dots(p8)
        b8 = band(ax, p8)
        with self.voice("Double the probes, and the band is half as wide."):
            self.play(FadeOut(stems), FadeOut(d4), FadeIn(d8), Transform(cone, b8),
                      run_time=2.0)
        self.wipe()

    # --------------------------------------------------------------- counting
    def counting(self):
        head = T("Too few questions, or the same question twice", size=32)
        head.to_edge(UP, buff=0.4)
        ax = axes([0, 1.4, 1], [0, 1.4, 1], 4.2, 4.2).move_to(LEFT * 3.9 + DOWN * 0.45)
        lab = VGroup(M("z_1", size=30).next_to(ax.x_axis.get_end(), RIGHT, buff=0.12),
                     M("z_2", size=30).next_to(ax.y_axis.get_end(), UP, buff=0.12))
        sq = Polygon(ax.c2p(0, 0), ax.c2p(1, 0), ax.c2p(1, 1), ax.c2p(0, 1),
                     stroke_color=C_DIM, stroke_width=2, fill_color=GREY, fill_opacity=0.12)
        sql = T("all models", size=22, color=C_DIM).move_to(ax.c2p(0.72, 0.5))
        line = Line(ax.c2p(0.35, 0), ax.c2p(0.35, 1), color=C_S, stroke_width=5)
        c1 = Dot(ax.c2p(0.35, 0), radius=0.11, color=C_BAD).set_z_index(5)
        c2 = Dot(ax.c2p(0.35, 1), radius=0.11, color=C_BAD).set_z_index(5)
        br = Brace(line, LEFT, buff=0.12, color=C_BAD)
        brl = T("1 apart", size=22, color=C_BAD).next_to(br, LEFT, buff=0.08).rotate(PI / 2)
        brl.next_to(br, LEFT, buff=0.08)

        col = VGroup(
            M(r"f_z(x)=z_1x_1+z_2x_2", size=36),
            M(r"\text{probes: }\ (1,0)\ \text{ and }\ (2,0)", size=34, color=C_S),
            M(r"s=\bigl(z_1,\ 2z_1\bigr)", size=38, color=C_S),
            T("no trace of $z_2$", size=28, color=C_BAD),
        ).arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to(RIGHT * 3.0 + UP * 0.95)
        rule = M(r"M<k\ \ \Longrightarrow\ \ \exists\,c_1\neq c_2:\ \ E(c_1)=E(c_2)", size=36)
        rule.move_to(RIGHT * 3.0 + DOWN * 1.75)
        rnote = M(r"\text{for every linear } E:\mathbb{R}^{k}\to\mathbb{R}^{M}", size=26,
                  color=C_DIM).next_to(rule, DOWN, buff=0.22)
        box = SurroundingRectangle(VGroup(rule, rnote), color=C_DIM, buff=0.22,
                                   corner_radius=0.1, stroke_width=1.5)
        tag = lean_tag("collinear_probe_collision", "probe_lower_bound_collision")

        with self.voice(
            "A second limit is about counting. Take linear models with two unknown "
            "coefficients, and probe them twice, but both times along the same "
            "direction. Both readings depend only on the first coefficient."
        ) as v:
            self.play(FadeIn(head), Create(ax), FadeIn(lab), FadeIn(sq), FadeIn(sql),
                      run_time=1.2)
            self.play(Write(col[0]), run_time=1.0)
            v.until(0.4)
            self.play(FadeIn(col[1], shift=UP * 0.15), run_time=0.7)
            v.until(0.72)
            self.play(Write(col[2]), FadeIn(col[3]), run_time=1.2)

        with self.voice(
            "So every model on this vertical line has the same signature, and its two "
            "ends are a full unit apart."
        ) as v:
            self.play(Create(line), run_time=1.0)
            self.play(FadeIn(c1, scale=2), FadeIn(c2, scale=2), run_time=0.6)
            self.play(FadeIn(br), FadeIn(brl), run_time=0.6)

        with self.voice(
            "The general rule: if a family has k independent directions, and you take "
            "fewer than k linear measurements, two different models are guaranteed to "
            "collide. And as we just saw, a repeated question does not count."
        ) as v:
            self.play(Write(rule), FadeIn(rnote), run_time=1.8)
            self.play(Create(box), FadeIn(tag), run_time=0.8)
        self.wipe()

    # ------------------------------------------------------------------ fiber
    def fiber(self):
        head = T("When two models share a signature", size=32).to_edge(UP, buff=0.4)
        ctr = LEFT * 2.9 + UP * 0.15
        ang = 0.22
        half = 2.6
        axis = np.array([np.cos(ang), np.sin(ang), 0.0])
        blob = Ellipse(width=2 * half, height=2.3, color=C_S, stroke_width=2,
                       fill_color=C_S, fill_opacity=0.13).rotate(ang).move_to(ctr)
        p1 = ctr - half * axis
        p2 = ctr + half * axis
        d1 = Dot(p1, radius=0.11, color=C_W).set_z_index(5)
        d2 = Dot(p2, radius=0.11, color=C_W).set_z_index(5)
        l1 = M(r"T\theta_1", size=30, color=C_W).next_to(d1, LEFT, buff=0.15)
        l2 = M(r"T\theta_2", size=30, color=C_W).next_to(d2, RIGHT, buff=0.15)
        fl = M("H(s)", size=32, color=C_S).move_to(ctr + UP * 1.55 + LEFT * 1.6)
        chord = DashedLine(p1, p2, color=C_DIM, stroke_width=2)
        gx, gy = ValueTracker(ctr[0] + 1.3), ValueTracker(ctr[1] + 2.0)

        def gp():
            return np.array([gx.get_value(), gy.get_value(), 0.0])

        def dist(p):
            return float(np.linalg.norm(gp() - p)) / half  # width of the fiber = 2 units

        def ray(p):
            def make():
                far = dist(p) >= max(dist(p1), dist(p2)) - 1e-9
                return Line(gp(), p, color=C_BAD if far else C_DIM,
                            stroke_width=4 if far else 2)
            return always_redraw(make)

        guess = always_redraw(lambda: Dot(gp(), radius=0.12, color=C_EDIT).set_z_index(6))
        glab = always_redraw(lambda: T("your answer", size=22, color=C_EDIT)
                             .next_to(gp(), UP, buff=0.18))
        r1, r2 = ray(p1), ray(p2)

        wl = T("worst-case error", size=28, color=C_BAD)
        wn = DecimalNumber(0, num_decimal_places=2, font_size=40, color=C_BAD)
        hl = T("half the width", size=28, color=C_DIM)
        hn = DecimalNumber(1.0, num_decimal_places=2, font_size=40, color=C_DIM)
        table = VGroup(VGroup(wl, wn).arrange(DOWN, buff=0.15),
                       VGroup(hl, hn).arrange(DOWN, buff=0.15)).arrange(DOWN, buff=0.55)
        table.move_to(RIGHT * 4.3 + UP * 0.35)
        wn.add_updater(lambda d: d.set_value(max(dist(p1), dist(p2))))
        thm = M(r"\max\bigl\{d(w,T\theta_1),\ d(w,T\theta_2)\bigr\}\ \ \ge\ \ "
                r"\tfrac12\,d(T\theta_1,T\theta_2)", size=34).move_to(DOWN * 2.55)
        tag = lean_tag("fiber_radius_pointwise_lower_bound", "fiber_radius_extremum")

        with self.voice(
            "When two different models share a signature, what is the best you can do? "
            "Call everything consistent with what you observed the fiber."
        ) as v:
            self.play(FadeIn(head), run_time=0.6)
            v.until(0.5)
            self.play(FadeIn(blob), FadeIn(fl), run_time=1.0)
            self.play(FadeIn(d1, scale=2), FadeIn(d2, scale=2), FadeIn(l1), FadeIn(l2),
                      Create(chord), run_time=1.0)

        with self.voice(
            "Whatever single answer you give, it cannot be close to both ends at once. "
            "Move it toward one, and it drifts away from the other."
        ) as v:
            self.add(r1, r2, guess, glab)
            self.play(FadeIn(table), run_time=0.6)
            self.play(gx.animate.set_value(p1[0] + 0.5), gy.animate.set_value(p1[1] + 0.6),
                      run_time=2.6)
            self.play(gx.animate.set_value(p2[0] - 0.4), gy.animate.set_value(p2[1] - 0.9),
                      run_time=2.8)

        with self.voice(
            "The best you can do is stand in the middle. So your worst-case error is at "
            "least half the width of the fiber. That is a hard floor, for any method."
        ) as v:
            self.play(gx.animate.set_value(ctr[0]), gy.animate.set_value(ctr[1]),
                      run_time=2.4)
            self.play(Write(thm), FadeIn(tag), run_time=1.8)
        self.wipe()

    # ---------------------------------------------------------------- two ray
    def two_ray(self):
        z1, z2 = ValueTracker(0.35), ValueTracker(0.75)
        fam = M(r"f_z(x)=\mathrm{relu}\bigl((1+z_1)\,x_1+(1+z_2)\,x_2-1\bigr)", size=36)
        fam.to_edge(UP, buff=0.35)
        r1 = axes([0, 1, 1], [0, 1, 1], 4.4, 1.9, numbers=False).move_to(LEFT * 3.9 + UP * 1.05)
        r2 = axes([0, 1, 1], [0, 1, 1], 4.4, 1.9, numbers=False).move_to(LEFT * 3.9 + DOWN * 2.0)
        t1 = M(r"\text{ray 1: inputs }(x_1,\,0)", size=24, color=C_DIM).next_to(r1, UP, buff=0.18)
        t2 = M(r"\text{ray 2: inputs }(0,\,x_2)", size=24, color=C_DIM).next_to(r2, UP, buff=0.18)

        def hinge(ax, z, col, w=5):
            k = 1 / (1 + z)
            return polyline(ax, [(0, 0), (k, 0), (1, z)], color=col, stroke_width=w)

        h1 = always_redraw(lambda: hinge(r1, z1.get_value(), C_W))
        h2 = always_redraw(lambda: hinge(r2, z2.get_value(), C_W))
        q1 = always_redraw(lambda: Dot(r1.c2p(1, z1.get_value()), radius=0.1, color=C_S)
                           .set_z_index(5))
        q2 = always_redraw(lambda: Dot(r2.c2p(1, z2.get_value()), radius=0.1, color=C_S)
                           .set_z_index(5))
        pl1 = T("probe", size=20, color=C_S).next_to(r1.c2p(1, 0), DOWN, buff=0.15)
        pl2 = T("probe", size=20, color=C_S).next_to(r2.c2p(1, 0), DOWN, buff=0.15)

        sq = axes([0, 1, 1], [0, 1, 1], 3.4, 3.4).move_to(RIGHT * 3.7 + DOWN * 0.75)
        sqb = Square(side_length=3.4, color=C_DIM, stroke_width=1.5).move_to(sq.c2p(0.5, 0.5))
        st = T("signature space", size=26, color=C_S).next_to(sq, UP, buff=0.3)
        sl = VGroup(M("s_1=f(1,0)", size=24, color=C_S).next_to(sq, DOWN, buff=0.35),
                    M("s_2=f(0,1)", size=24, color=C_S).rotate(PI / 2).next_to(sq, LEFT, buff=0.4))
        zd = always_redraw(lambda: Dot(sq.c2p(z1.get_value(), z2.get_value()), radius=0.12,
                                       color=C_W).set_z_index(5))
        gv = always_redraw(lambda: DashedLine(sq.c2p(z1.get_value(), 0),
                                              sq.c2p(z1.get_value(), z2.get_value()),
                                              color=C_S, stroke_width=2))
        gh = always_redraw(lambda: DashedLine(sq.c2p(0, z2.get_value()),
                                              sq.c2p(z1.get_value(), z2.get_value()),
                                              color=C_S, stroke_width=2))

        with self.voice(
            "So is it hopeless? No. Here is a family of networks where two probes are "
            "exactly enough. Its inputs live on two rays, and each network is described "
            "by two behavior coordinates."
        ) as v:
            self.play(Write(fam), run_time=1.6)
            self.play(Create(r1), FadeIn(t1), Create(r2), FadeIn(t2), run_time=1.0)
            self.add(h1, h2)
            self.wait(0.3)

        with self.voice(
            "One probe, at the end of the first ray, reads off the first coordinate. "
            "The other probe reads off the second. The signature is the pair of "
            "coordinates."
        ) as v:
            self.add(q1, q2)
            self.play(FadeIn(pl1), FadeIn(pl2), Create(sq), Create(sqb), FadeIn(st),
                      FadeIn(sl), run_time=1.2)
            self.add(gv, gh, zd)
            self.play(z1.animate.set_value(0.9), run_time=2.0)
            self.play(z2.animate.set_value(0.25), run_time=2.0)
            self.play(z1.animate.set_value(0.35), z2.animate.set_value(0.75), run_time=1.6)

        za, zb = 0.9, 0.55
        g1 = hinge(r1, za, C_ALT, 4)
        g2 = hinge(r2, zb, C_ALT, 4)
        zd2 = Dot(sq.c2p(za, zb), radius=0.12, color=C_ALT).set_z_index(5)
        gap1 = Line(r1.c2p(1, 0.35), r1.c2p(1, za), color=C_EDIT, stroke_width=6)
        gap2 = Line(r2.c2p(1, 0.75), r2.c2p(1, zb), color=C_DIM, stroke_width=5)
        gl1 = M("0.55", size=24, color=C_EDIT).next_to(gap1, RIGHT, buff=0.12)
        gl2 = M("0.20", size=24, color=C_DIM).next_to(gap2, RIGHT, buff=0.12)
        hgap = Line(sq.c2p(0.35, 0.75), sq.c2p(za, 0.75), color=C_EDIT, stroke_width=6)
        vgap = Line(sq.c2p(za, 0.75), sq.c2p(za, zb), color=C_DIM, stroke_width=5)
        hl = M("0.55", size=24, color=C_EDIT).next_to(hgap, UP, buff=0.1)
        thm = M(r"\max_{x}\bigl|f_z(x)-f_{z'}(x)\bigr|\ =\ \max_i\,|z_i-z'_i|", size=34)
        thm.move_to(LEFT * 0.05 + UP * 2.35).scale(0.95)
        tag = lean_tag("two_ray_exact_geometry")
        with self.voice(
            "And there is more. Take a second network from the family. The largest gap "
            "between their outputs, anywhere on the domain, is exactly the distance "
            "between their signatures. Behavior and coordinates measure the same thing."
        ) as v:
            self.play(Create(g1), Create(g2), FadeIn(zd2, scale=2), run_time=1.2)
            v.until(0.3)
            self.play(Create(gap1), FadeIn(gl1), Create(gap2), FadeIn(gl2), run_time=1.0)
            v.until(0.55)
            self.play(Create(hgap), Create(vgap), FadeIn(hl), run_time=1.0)
            self.play(fam.animate.scale(0.8).to_edge(UP, buff=0.25), run_time=0.5)
            thm.next_to(fam, DOWN, buff=0.2)
            self.play(Write(thm), FadeIn(tag), run_time=1.6)
        self.wipe()

    # ------------------------------------------------------------- one scalar
    def one_scalar(self):
        head = T("One number is not enough", size=32).to_edge(UP, buff=0.4)
        tt = ValueTracker(0.0)
        sq = axes([0, 1, 1], [0, 1, 1], 3.6, 3.6, numbers=False).move_to(LEFT * 3.9 + DOWN * 0.3)
        sqb = Square(side_length=3.6, color=C_DIM, stroke_width=2).move_to(sq.c2p(0.5, 0.5))
        st = T("the family", size=24, color=C_DIM).next_to(sqb, UP, buff=0.2)

        def alpha(t):
            return min(1.0, 2 * t), min(1.0, 2 - 2 * t)

        def beta(t):
            return max(0.0, 1 - 2 * t), max(0.0, 2 * t - 1)

        def obs(z):
            return z[0] - 0.2 * z[1] ** 2 + 0.2

        nl = NumberLine(x_range=[0, 1.2, 0.2], length=5.4, color=C_DIM, stroke_width=2,
                        include_numbers=False, tick_size=0.07).move_to(RIGHT * 3.3 + DOWN * 0.3)
        nt = T("the single reading", size=24, color=C_S).next_to(nl, DOWN, buff=0.45)
        A = always_redraw(lambda: Dot(sq.c2p(*alpha(tt.get_value())), radius=0.13, color=TEAL_C)
                          .set_z_index(5))
        B = always_redraw(lambda: Dot(sq.c2p(*beta(tt.get_value())), radius=0.13, color=GOLD_C)
                          .set_z_index(5))
        link = always_redraw(lambda: DashedLine(sq.c2p(*alpha(tt.get_value())),
                                                sq.c2p(*beta(tt.get_value())),
                                                color=C_DIM, stroke_width=2))
        mA = always_redraw(lambda: Triangle(color=TEAL_C, fill_color=TEAL_C, fill_opacity=1)
                           .scale(0.14).rotate(PI)
                           .next_to(nl.n2p(obs(alpha(tt.get_value()))), UP, buff=0.05))
        mB = always_redraw(lambda: Triangle(color=GOLD_C, fill_color=GOLD_C, fill_opacity=1)
                           .scale(0.14)
                           .next_to(nl.n2p(obs(beta(tt.get_value()))), DOWN, buff=0.05))
        arrow = Arrow(sqb.get_right() + RIGHT * 0.2, nl.get_left() + LEFT * 0.2, buff=0,
                      color=C_S, stroke_width=3, tip_length=0.2)
        al = T("any continuous readout", size=22, color=C_S).next_to(arrow, UP, buff=0.12)
        thm = M(r"\exists\,z,z':\quad \mathrm{obs}(z)=\mathrm{obs}(z'),\qquad"
                r"\lVert z-z'\rVert_\infty=1,\qquad \text{error}\ \ge\ \tfrac12", size=32)
        thm.move_to(DOWN * 2.75 + RIGHT * 0.6)
        tag = lean_tag("one_scalar_square_lower_bound")

        with self.voice(
            "But try to get away with a single number, and it fails again. Squeeze this "
            "two-dimensional family into one continuous reading."
        ) as v:
            self.play(FadeIn(head), Create(sqb), FadeIn(st), run_time=1.0)
            self.play(GrowArrow(arrow), FadeIn(al), Create(nl), FadeIn(nt), run_time=1.2)

        with self.voice(
            "Now slide two points around the boundary, always a full unit apart. Watch "
            "their readings. They start in one order, and finish in the other."
        ) as v:
            self.add(link, A, B, mA, mB)
            self.wait(0.6)
            self.play(tt.animate.set_value(1.0), run_time=max(4.0, v.left() - 0.2),
                      rate_func=linear)

        with self.voice(
            "So somewhere in between, they must coincide. Two networks a full unit apart, "
            "sharing one reading. And by the half-width bound, no prediction can be "
            "within one half of both."
        ) as v:
            self.play(tt.animate.set_value(0.3), run_time=2.4)
            same = T("same reading", size=24, color=C_BAD).next_to(nl.n2p(0.6), UP, buff=0.55)
            self.play(FadeIn(same, shift=DOWN * 0.1), run_time=0.6)
            v.until(0.55)
            self.play(Write(thm), FadeIn(tag), run_time=1.8)
        self.wipe()

    # ------------------------------------------------------------------ outro
    def outro(self):
        head = T("What to remember", size=40).to_edge(UP, buff=0.55)
        rows = bullet_rows([
            ("No promise, no guarantee.",
             "A spike can hide between any finite set of probes."),
            (r"With a slope limit, error is at most $\varepsilon+2Lh$.",
             "Denser probes buy a proportionally tighter band."),
            ("Too few questions force collisions.",
             "Then the error is at least half the width of the fiber."),
            ("In the right family, probes are coordinates.",
             "Signature distance equals behavioral distance, exactly."),
        ], size=30, buff=0.42)
        rows.next_to(head, DOWN, buff=0.55)
        with self.voice(
            "So a signature is only as good as the promises behind it: a limit on slope, "
            "enough independent probes, and a family whose coordinates can be read off "
            "directly."
        ) as v:
            self.play(FadeIn(head), run_time=0.5)
            for i, frac in enumerate([0.0, 0.3, 0.55, 0.8]):
                v.until(frac)
                self.play(FadeIn(rows[i], shift=RIGHT * 0.3), run_time=0.7)
        nxt = T(r"Next: \ why weight edits don't add", size=30, color=C_S)
        nxt.to_edge(DOWN, buff=0.55)
        with self.voice(
            "Next: once you have those coordinates, how do you change one of them without "
            "breaking the others?"
        ):
            self.play(FadeIn(nxt, shift=UP * 0.2), run_time=0.8)
        self.wait(0.8)
        self.wipe(run_time=1.0)
