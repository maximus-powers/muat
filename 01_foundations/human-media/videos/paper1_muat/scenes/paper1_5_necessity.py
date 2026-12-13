"""Paper 1 film, part 5: where it must fail.

Source: `05_papers/paper1_muat/main.tex`, section 4 ("Necessity of the hypotheses"):
the remarks on copy noise and input norm, the lost second coordinate, Propositions
4 to 6 and the paragraph on parameter ranges. The scalar reading used to illustrate
Proposition 4 is one example of a continuous function; the argument on screen is
the one in the proof and holds for any of them.
"""
from paper1_kit import *


def reading(u, v):
    """An arbitrary continuous scalar reading of a subject, for illustration."""
    return 0.6 * u + 0.25 * v + 0.3 * np.sin(2.5 * u - 1.5 * v)


def walk_a(t: float) -> tuple[float, float]:
    """Top edge then right edge: (0, 1) to (1, 1) to (1, 0)."""
    return (2 * t, 1.0) if t <= 0.5 else (1.0, 2 - 2 * t)


def walk_b(t: float) -> tuple[float, float]:
    """Bottom edge then left edge, at the same speed: (1, 0) to (0, 0) to (0, 1)."""
    return (1 - 2 * t, 0.0) if t <= 0.5 else (0.0, 2 * t - 1)


def meeting_time() -> float:
    """Where the two readings agree, by bisection on their difference."""
    def diff(t):
        return reading(*walk_a(t)) - reading(*walk_b(t))

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if diff(lo) * diff(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


def one_unit(c: float, amp: float, n: float, t):
    """A network with a single ReLU unit, restricted to the line X = 0."""
    return c + amp * relu(n * np.asarray(t, dtype=float))


class Main(SilentScene):
    def construct(self):
        self.chapter(5, "Where it must fail")
        self.intro()
        self.scalar()
        self.erased()
        self.sign()
        self.capacity()
        self.edges()

    def tag(self, number: int) -> None:
        """Small running mark in the top right corner for the current obstacle."""
        new = T(f"obstacle {number} of 3", size=24, color=C_BAD).to_corner(UR, buff=0.3)
        old = getattr(self, "_tag", None)
        if old is not None:
            self._keep.remove(old)
            self.remove(old)
        self.play(FadeIn(new), run_time=0.5)
        self._keep.append(new)
        self._tag = new

    def panel_of(self, title, lines, x, y=0.3, width=6.3, height=3.2, size=30):
        box = RoundedRectangle(width=width, height=height, corner_radius=0.14,
                               stroke_color=GREY_D, stroke_width=1.5, fill_color="#141a22",
                               fill_opacity=1.0).move_to([x, y, 0])
        name = T(title, size=26, color=C_S).next_to(box.get_top(), DOWN, buff=0.22)
        body = VGroup(*[M(t, size=size) for t in lines]).arrange(DOWN, buff=0.3)
        body.move_to(box.get_center() + DOWN * 0.28)
        return VGroup(box, name, body)

    # ------------------------------------------------------------------------ intro
    def intro(self):
        items = (
            ("1", ["the observation", "loses information"]),
            ("2", ["the family of functions", "is ambiguous"]),
            ("3", ["the receiving network", "is too small"]),
        )
        cards = VGroup()
        for num, rows in items:
            box = RoundedRectangle(width=4.0, height=2.5, corner_radius=0.14,
                                   stroke_color=C_BAD, stroke_width=2, fill_color="#141a22",
                                   fill_opacity=1.0)
            inner = VGroup(M(num, size=48, color=C_BAD), lines(rows, size=28, color=WHITE))
            inner.arrange(DOWN, buff=0.35).move_to(box)
            cards.add(VGroup(box, inner))
        cards.arrange(RIGHT, buff=0.4).move_to(UP * 0.3)
        self.cap("Drop a hypothesis and the conclusion fails, in three distinct ways.")
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in cards], lag_ratio=0.5),
                  run_time=2.6)
        self.wipe()

    # ----------------------------------------------------- one scalar observation
    def scalar(self):
        self.tag(1)
        side, centre = 3.3, np.array([-4.0, 0.25, 0.0])
        g = np.linspace(0, 1, 160)
        uu, vv = np.meshgrid(g, g)
        field = ramp_image(reading(uu, vv), -0.1, 1.15, side).move_to(centre)
        frame = Square(side_length=side, color=C_DIM, stroke_width=2).move_to(centre)
        corner = frame.get_corner(DL)
        f_labs = VGroup(
            M("u", size=28, color=C_DIM).next_to(frame, DOWN, buff=0.14)
            .align_to(frame, RIGHT).shift(LEFT * 0.55),
            M("v", size=28, color=C_DIM).next_to(frame, LEFT, buff=0.16),
            M("o(u,v)", size=30).next_to(frame, UP, buff=0.18).align_to(frame, LEFT),
        )

        def spot(z):
            return corner + np.array([z[0] * side, z[1] * side, 0.0])

        t = ValueTracker(0.0)
        walkers = always_redraw(lambda: VGroup(
            Line(spot(walk_a(t.get_value())), spot(walk_b(t.get_value())), color=WHITE,
                 stroke_width=1.5, stroke_opacity=0.6),
            Dot(spot(walk_a(t.get_value())), radius=0.12, color=C_S),
            Dot(spot(walk_b(t.get_value())), radius=0.12, color=C_ALT),
        ))
        ax = axes([0, 1, 0.5], [-0.2, 1.2, 0.4], 5.0, 3.1, places=1, xplaces=1)
        ax.move_to([2.9, 0.7, 0])
        ax_labs = VGroup(
            T("time along the walk", size=22, color=C_DIM).next_to(ax, DOWN, buff=0.15),
            T("reading", size=22, color=C_DIM).next_to(ax.y_axis.get_end(), UP, buff=0.12),
        )

        def traces():
            now = max(t.get_value(), 0.004)
            ts = np.linspace(0, now, max(2, int(240 * now)))
            return VGroup(
                polyline(ax, [(s, reading(*walk_a(s))) for s in ts], color=C_S, stroke_width=4),
                polyline(ax, [(s, reading(*walk_b(s))) for s in ts], color=C_ALT,
                         stroke_width=4),
            )

        curves = always_redraw(traces)
        star = meeting_time()
        level = reading(*walk_a(star))
        meet = VGroup(
            DashedLine(ax.c2p(star, -0.2), ax.c2p(star, 0.95), color=C_DIM, stroke_width=1.5,
                       dash_length=0.06),
            Dot(ax.c2p(star, level), radius=0.1, color=WHITE).set_z_index(5),
            M("o(z)=o(z')", size=30).move_to(ax.c2p(0.2, 1.07)),
        )
        za, zb = walk_a(star), walk_b(star)
        z_labs = VGroup(M("z", size=34, color=C_S).next_to(spot(za), UP, buff=0.2),
                        M("z'", size=34, color=C_ALT).next_to(spot(zb), DOWN, buff=0.2))

        self.cap("Obstacle one: the observation loses information.")
        self.cap("Give the decoder one continuous reading of the subject, not two.",
                 FadeIn(field), Create(frame), FadeIn(f_labs), run_time=1.3)
        self.cap("Walk two subjects around the square, always a full unit apart.")
        self.add(walkers)
        self.play(Create(ax), FadeIn(ax_labs), run_time=1.0)
        self.add(curves)
        self.play(t.animate.set_value(1.0), run_time=6.0, rate_func=linear)
        curves.clear_updaters()
        self.cap("Their readings trade places, so at some moment they agree.")
        self.play(t.animate.set_value(star), run_time=2.0)
        walkers.clear_updaters()
        self.play(FadeIn(meet), FadeIn(z_labs), run_time=1.0)

        # Two candidate truths, one guess.
        left, right = np.array([0.9, -2.3, 0.0]), np.array([4.9, -2.3, 0.0])
        base = Line(left, right, color=C_DIM, stroke_width=2)
        truths = VGroup(Dot(left, radius=0.09, color=C_ALT), Dot(right, radius=0.09, color=C_S),
                        M("0", size=26, color=C_DIM).next_to(left, LEFT, buff=0.15),
                        M("1", size=26, color=C_DIM).next_to(right, RIGHT, buff=0.15))
        y = ValueTracker(0.2)

        def guess():
            here = left + (right - left) * y.get_value()
            near_left = y.get_value() < 0.5
            return VGroup(
                Line(left, here, color=GREY_D if near_left else C_BAD, stroke_width=7),
                Line(here, right, color=C_BAD if near_left else GREY_D, stroke_width=7),
                Dot(here, radius=0.11, color=WHITE),
            )

        bars = always_redraw(guess)
        worst = VGroup(T("worse of the two errors", size=22, color=C_DIM),
                       live_number(lambda: max(y.get_value(), 1 - y.get_value()), places=2,
                                   size=32, color=C_BAD))
        worst[0].move_to([-4.0, -2.3, 0])
        worst[1].next_to(worst[0], RIGHT, buff=0.25)
        self.cap(r"Same reading, values one unit apart: any answer errs by at least $1/2$.",
                 FadeOut(ax_labs[0]), FadeOut(f_labs[0]), FadeIn(base), FadeIn(truths),
                 FadeIn(worst))
        self.add(bars)
        for val, rt in ((0.85, 1.8), (0.5, 1.4)):
            self.play(y.animate.set_value(val), run_time=rt)
        self.wipe()

    # ------------------------------------------------- erased or corrupted readings
    def erased(self):
        left = self.panel_of("second reading erased by noise", (
            r"(u,v)=(0,0),\ \ \delta_2=0\ \ \longrightarrow\ \ s=(0,0)",
            r"(u,v)=(0,1),\ \ \delta_2=-1\ \ \longrightarrow\ \ s=(0,0)",
            r"\text{at the tip of ray 2:}\quad 0\ \ \text{and}\ \ 1",
            r"\text{error}\ \ge\ \tfrac12",
        ), -3.4, height=3.6)
        right = self.panel_of("a copy with a corrupted first reading", (
            r"(u,v)=(1,0),\ \ \delta_1=-1\ \ \longrightarrow\ \ s=(0,0)",
            r"\text{copy at}\ (E_{10},0):\ \ 0",
            r"\text{subject at}\ (E_{10},0):\ \ 1",
            r"\text{error}\ =\ 1\quad\text{for every}\ m",
        ), 3.4, height=3.6)
        for pan in (left, right):
            pan[2][-1].set_color(C_BAD)
        self.cap("The same happens if noise can erase the second reading.", FadeIn(left[:2]),
                 run_time=0.9)
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in left[2]], lag_ratio=0.5),
                  run_time=3.0)
        self.cap("And a copy with a corrupted first reading is off by 1 at every mesh.",
                 FadeIn(right[:2]), run_time=0.9)
        self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in right[2]], lag_ratio=0.5),
                  run_time=3.0)
        self.wipe()

    # ------------------------------------------------------------ unknown interaction
    def sign(self):
        self.tag(2)
        side = 2.35
        g = np.linspace(0, 1, 120)
        uu, vv = np.meshgrid(g, g)
        squares, frames, names, marks, agree = Group(), VGroup(), VGroup(), VGroup(), VGroup()
        for k, lam in enumerate((1.0, -1.0)):
            centre = np.array([-5.15 + 2.95 * k, 0.55, 0.0])
            squares.add(heat_image(lam * uu * vv, 1.0, side).move_to(centre))
            fr = Square(side_length=side, color=C_DIM, stroke_width=2).move_to(centre)
            frames.add(fr)
            names.add(M(r"+\,uv" if lam > 0 else r"-\,uv", size=34).next_to(fr, UP, buff=0.18))
            marks.add(VGroup(
                Dot(fr.get_corner(UR), radius=0.1, color=WHITE).set_z_index(4),
                M("+1" if lam > 0 else "-1", size=30).next_to(fr.get_corner(UR), UP, buff=0.14),
            ))
            agree.add(VGroup(Line(fr.get_corner(UL), fr.get_corner(DL), color=C_OK,
                                  stroke_width=6),
                             Line(fr.get_corner(DL), fr.get_corner(DR), color=C_OK,
                                  stroke_width=6)))
        axes_lab = VGroup(M("u", size=26, color=C_DIM).next_to(frames[0], DOWN, buff=0.14),
                          M("v", size=26, color=C_DIM).next_to(frames[0], LEFT, buff=0.14))

        cells = cell_grid(1.2).move_to([3.5, 0.55, 0])
        coefs = VGroup(*[M(tx, size=36).move_to(cells[k]) for k, tx in
                         enumerate(("1", "v", "u", r"\pm uv"))]).set_z_index(2)
        cell_title = T("coefficients of $X$", size=24, color=C_DIM).next_to(cells, UP, buff=0.2)

        def lit(*idx, color=C_S):
            return VGroup(*[cells[k].copy().set_fill(color, opacity=0.35)
                            .set_stroke(color, width=4).set_z_index(1) for k in idx])

        corner = M(r"(u,v)=(1,1),\ \text{input}\ (E_{11},0):\qquad \sigma(+1)=1,\qquad"
                   r"\sigma(-1)=0", size=32).move_to(DOWN * 2.05)
        joint = M(r"\text{input}\ (E_{00}+E_{11},0):\qquad \sigma(1+1)=2,\qquad"
                  r"\sigma(1-1)=0", size=32).move_to(DOWN * 2.05)

        self.cap("Obstacle two: the family of functions is ambiguous.")
        self.cap(r"Let the interaction coefficient be $+uv$ or $-uv$.", FadeIn(cells),
                 FadeIn(coefs), FadeIn(cell_title), run_time=1.0)
        self.play(FadeIn(squares), Create(frames), FadeIn(names), FadeIn(axes_lab),
                  run_time=1.4)
        self.cap("On both axes the laws agree. Both probes read the same everywhere.")
        self.play(Create(agree), run_time=1.3)
        p1, p2 = lit(2), lit(1)
        self.play(FadeIn(p1), run_time=0.6)
        self.wait(0.7)
        self.play(FadeOut(p1), FadeIn(p2), run_time=0.6)
        self.wait(0.7)
        self.cap(r"At the corner $(1, 1)$ the two values differ by 1: error at least $1/2$.",
                 FadeOut(p2))
        p3 = lit(3, color=C_BAD)
        self.play(FadeIn(marks), FadeIn(p3), Write(corner), run_time=1.8)
        self.cap("A probe that touches the interaction tells them apart.", FadeOut(corner),
                 FadeOut(p3))
        p4 = lit(0, 3, color=C_OK)
        self.play(FadeIn(p4), Write(joint), run_time=1.6)
        self.wipe()

    # ----------------------------------------------------------------------- capacity
    def capacity(self):
        self.tag(3)
        ax = axes([-1, 1, 1], [0, 0.75, 0.25], 5.2, 3.0, places=2).move_to([-3.4, 0.25, 0])
        tl = M("t", size=28, color=C_DIM).next_to(ax.x_axis.get_end(), RIGHT, buff=0.12)
        vee = polyline(ax, [(-1, 0.5), (0, 0), (1, 0.5)], color=WHITE, stroke_width=5)
        vee_lab = M(r"B_z(0,t)=\tfrac12|t|", size=30).move_to(ax.c2p(0.5, 0.68))
        unit_lab = M(r"g(p)=c+A\,\sigma(n\cdot p+b)", size=30, color=C_W)
        unit_lab.next_to(ax, DOWN, buff=0.5)
        c, amp, n = ValueTracker(0.0), ValueTracker(0.5), ValueTracker(1.0)
        ts = np.linspace(-1, 1, 81)

        def values():
            return one_unit(c.get_value(), amp.get_value(), n.get_value(), ts)

        def misses():
            got = one_unit(c.get_value(), amp.get_value(), n.get_value(), [-1.0, 0.0, 1.0])
            return [abs(got[0] - 0.5), abs(got[1]), abs(got[2] - 0.5)]

        def candidate():
            got = values()
            line = polyline(ax, list(zip(ts, got)), color=C_W, stroke_width=4)
            bars = VGroup()
            for t0, want in ((-1.0, 0.5), (0.0, 0.0), (1.0, 0.5)):
                have = float(one_unit(c.get_value(), amp.get_value(), n.get_value(), t0))
                if abs(have - want) > 0.01:
                    bars.add(Line(ax.c2p(t0, want), ax.c2p(t0, have), color=C_BAD,
                                  stroke_width=7))
            return VGroup(line, bars)

        cand = always_redraw(candidate)
        worst = VGroup(T("largest error at the three points", size=22, color=C_DIM),
                       live_number(lambda: max(misses()), places=3, size=34, color=C_BAD))
        worst.arrange(RIGHT, buff=0.25).move_to([-3.4, 2.4, 0])
        anchor = worst[0]
        worst[1].add_updater(lambda d: d.next_to(anchor, RIGHT, buff=0.25))

        self.cap("Obstacle three: the receiving network is too small.")
        self.cap("One ReLU unit is monotone along a line. Here the target is a V.",
                 Create(ax), FadeIn(tl), run_time=1.0)
        self.play(Create(vee), FadeIn(vee_lab), run_time=1.2)
        first = candidate()
        self.play(Create(first[0]), FadeIn(unit_lab), run_time=1.2)
        self.remove(first)
        self.add(cand)
        self.play(FadeIn(worst), run_time=0.6)
        self.cap(r"Whatever its weights, the error is at least $1/4$.")
        for cc, aa, nn, rt in ((0.125, 0.375, 1.0, 1.3), (0.25, 0.25, 1.0, 1.3),
                               (0.25, 0.25, -1.0, 1.8), (0.0, 0.5, -1.0, 1.3),
                               (0.25, 0.0, -1.0, 1.3)):
            self.play(c.animate.set_value(cc), amp.animate.set_value(aa),
                      n.animate.set_value(nn), run_time=rt)
            self.wait(0.35)

        # Discrete weights.
        sq = ParamSquare([2.5, 0.55, 0], side=2.0)
        sq_title = T("subjects", size=22, color=C_DIM).next_to(sq.box, UP, buff=0.18)
        lattice = VGroup(*[Dot([5.6, 1.75 - 0.6 * k, 0], radius=0.09, color=C_DIM)
                           for k in range(5)])
        lat_title = T("allowed weights", size=22, color=C_DIM).next_to(lattice, UP, buff=0.25)
        chosen = lattice[2]
        starts = [sq.p(a, b) for a, b in ((0.15, 0.85), (0.8, 0.8), (0.5, 0.5), (0.2, 0.2),
                                          (0.85, 0.15))]
        seeds = VGroup(*[Dot(p, radius=0.07, color=C_S) for p in starts])
        arrows = VGroup(*[Arrow(p, chosen.get_center(), buff=0.12, color=C_W, stroke_width=2.5,
                                tip_length=0.14) for p in starts])
        rule = VGroup(
            M(r"d\ \text{continuous},\quad Q\ \text{discrete}", size=28),
            M(r"\Longrightarrow\quad d\ \text{constant on}\ [0,1]^2", size=28),
        ).arrange(DOWN, buff=0.2).move_to([3.7, -1.5, 0])
        floor = M(r"\text{error}\ \ge\ \tfrac12", size=34, color=C_BAD)
        floor.next_to(rule, DOWN, buff=0.28)
        self.cap("With discrete weights, a continuous decoder cannot respond at all.",
                 FadeIn(sq.frame), FadeIn(sq_title), FadeIn(lattice), FadeIn(lat_title),
                 run_time=1.0)
        self.play(FadeIn(seeds, scale=2.0), run_time=0.6)
        self.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.2),
                  chosen.animate.set_color(C_W).scale(1.5), run_time=1.8)
        self.play(Write(rule), run_time=1.5)
        self.cap(r"Every subject gets the same network: error at least $1/2$.", FadeIn(floor))
        self.wipe()

    # -------------------------------------------------------------------------- edges
    def edges(self):
        old = getattr(self, "_tag", None)
        if old is not None:
            self._keep.remove(old)
            self.play(FadeOut(old), run_time=0.4)
        tiles = VGroup(
            self.panel_of("request outside its range", (
                r"q=-1:\qquad a=1+q=0",
                r"G(0,1)=0\qquad F_{-1,1}(0,1)=1",
            ), -3.4, 1.45, height=2.3, size=30),
            self.panel_of("subject outside its range", (
                r"v=2:\qquad \hat v=c(2)=1",
                r"N(E_{01},0)=1\qquad B_{0,2}(E_{01},0)=2",
            ), 3.4, 1.45, height=2.3, size=30),
            self.panel_of("no mesh", (
                r"m=0,\ \ s=(0,1),\ \ q=0:",
                r"G(0,1)=0\qquad F_{0,1}(0,1)=1",
            ), -3.4, -1.15, height=2.3, size=30),
            self.panel_of("input outside the box", (
                r"(u,v)=(0,0),\ \ s=(0,1),\ \ q=0:",
                r"N(tE_{01},0)=t\qquad B_{0,0}(tE_{01},0)=0",
            ), 3.4, -1.15, height=2.3, size=30),
        )
        self.cap("The stated ranges matter too. Outside them the bound is lost.")
        self.play(LaggedStart(*[FadeIn(t, shift=UP * 0.15) for t in tiles], lag_ratio=0.6),
                  run_time=4.5)
        self.wait(2.0)
        self.wipe(run_time=1.0)
