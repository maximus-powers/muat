"""Section 4.1: what survives perfect identification?

Source: the subsection "What survives perfect identification?". The unit
f_w(x) = (w1 x1 + w2 x2)^2 is determined at every input by its readings at (1, 0),
(0, 1) and (1, 1). Proposition 6 (a sharp one-unit obstruction): along
u_theta = (cos(theta / 2), sin(theta / 2)) the readings return to their start at
theta = 2 pi while the weights arrive at -u_0, so for every continuous decoder into
the single unit some angle and some unit input have error at least one. With the
features x1^2, x2^2, (x1 + x2)^2 the weights (s1 - c, s2 - c, c),
c = (s3 - s1 - s2) / 2, have zero error. The readings loop is drawn in the
coordinates (s1 - s2, s3 - 1) = (cos theta, sin theta). The decoder that keeps its
first answer is one example of a continuous decoder.

Proposition 7 (one continuous scalar observation): some two subjects at distance one
share the reading, so the error is at least 1/2 for one of them. Proposition 8 (an
unknown interaction): two laws that differ only in the sign of the product term give
the same two probe readings, and the error is at least 1/2 for one of them.
Proposition 9 (two restrictions on the receiving network): a single ReLU unit misses
the target by at least 1/4. The single reading drawn in the first panel, the sum of
the two coordinates, is one example of a continuous reading.
"""
from paper1_kit import *

COLUMNS = (-4.7, 0.0, 4.7)
CY = -0.15


def one_unit(t: float) -> float:
    """A single ReLU unit that comes within 1/4 of the target at t = -1, 0, 1."""
    return 0.25 + 0.25 * relu(t)


def target_v(t: float) -> float:
    """The bilinear target on the zero matrix: (relu(t) + relu(-t)) / 2."""
    return bil_value(bil_coeffs(0.5, 0.5), np.zeros(4), t)


class Main(NarratedScene):
    section = "4.1"

    def construct(self):
        self.enter_section(
            "Section four: limits and costs. A guarantee is only as useful as the map of "
            "where it stops, and four questions organize this section. What can still "
            "fail when identification is perfect? What does noise cost? When is a small "
            "receiver enough? And which resources are necessary?", after="3")
        self.circle()
        self.obstacles()

    def panel(self, k: int, title: str, floor: str) -> VGroup:
        box = card(4.35, 4.9).move_to([COLUMNS[k], CY, 0])
        head = T(f"{k + 1}\\ \\ $\\cdot$\\ \\ {title}", size=26)
        head.move_to(box.get_top() + DOWN * 0.42)
        foot = T(floor, size=26, color=C_BAD).move_to(box.get_bottom() + UP * 0.42)
        return VGroup(box, head, foot)

    # ------------------------------------------------ one quadratic unit, and a loop
    def circle(self):
        self.beat("Proposition 6: a sharp one-unit obstruction")
        theta = ValueTracker(0.0)
        rad = 1.3
        left, right = np.array([-4.9, -0.35, 0.0]), np.array([-1.2, -0.35, 0.0])

        def on(center, angle):
            return center + rad * np.array([np.cos(angle), np.sin(angle), 0.0])

        law = M(r"f_w(x)=(w_1x_1+w_2x_2)^{2}", size=40).move_to([-3.05, 2.6, 0])
        probes = T(r"three probes, $(1,0)$, $(0,1)$, $(1,1)$, give $f_w$ at every input",
                   size=24, color=C_S).next_to(law, DOWN, buff=0.22)
        loop = Circle(radius=rad, color=GREY_D, stroke_width=2).move_to(left)
        ring = Circle(radius=rad, color=GREY_D, stroke_width=2).move_to(right)
        heads = VGroup(T("the three readings", size=24, color=C_S).next_to(loop, UP, buff=0.2),
                       T("the weights of the unit", size=24, color=C_W).next_to(ring, UP,
                                                                                buff=0.2))
        starts = VGroup(Dot(on(left, 0), radius=0.07, color=GREY_B),
                        Dot(on(right, 0), radius=0.07, color=GREY_B))

        def moving():
            a = max(theta.get_value(), 0.02)
            seen = Arc(radius=rad, start_angle=0, angle=a, arc_center=left, color=C_S,
                       stroke_width=5)
            made = Arc(radius=rad, start_angle=0, angle=a / 2, arc_center=right, color=C_W,
                       stroke_width=5)
            return VGroup(
                seen, made,
                Dot(on(left, a), radius=0.11, color=C_S).set_z_index(4),
                Arrow(right, on(right, a / 2), buff=0, color=C_W, stroke_width=5,
                      tip_length=0.2))

        picture = always_redraw(moving)
        angle = VGroup(M(r"\theta=", size=30, color=C_DIM),
                       live_number(lambda: np.degrees(theta.get_value()), places=0, size=30,
                                   color=C_DIM), M(r"{}^{\circ}", size=30, color=C_DIM))
        angle.arrange(RIGHT, buff=0.08).move_to([-3.05, -2.05, 0])
        # The number grows from one digit to three, so the degree mark follows its end.
        angle[2].add_updater(lambda m: m.next_to(angle[1], RIGHT, buff=0.04)
                             .align_to(angle[1], UP))
        ends = VGroup(T("one full loop: back at the start", size=22, color=C_S),
                      T("half a turn: at the opposite point", size=22, color=C_W))
        ends[0].next_to(loop, DOWN, buff=0.75)
        ends[1].next_to(ring, DOWN, buff=0.75)
        ends.shift(DOWN * 0.25)

        col = 3.85
        fixed = Arrow(right, on(right, 0) * 0.82 + right * 0.18, buff=0, color=WHITE,
                      stroke_width=5, tip_length=0.2)
        steps = VGroup(
            lines(["a continuous decoder gives", "one answer at both ends"], size=24,
                  color=WHITE, edge=LEFT),
            lines(["so somewhere its answer is", "perpendicular to the true weights"],
                  size=24, color=WHITE, edge=LEFT),
            T("there the error is at least $1$", size=28, color=C_BAD),
        ).arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to([col, 0.85, 0])
        example = T("for example: a decoder that keeps its first answer", size=20,
                    color=C_DIM).next_to(steps, DOWN, buff=0.3, aligned_edge=LEFT)
        fix = VGroup(
            T(r"three features $x_1^2,\ x_2^2,\ (x_1+x_2)^2$", size=24, color=C_OK),
            T(r"weights $(s_1-c,\ s_2-c,\ c)$,\ \ $c=\tfrac12(s_3-s_1-s_2)$", size=24,
              color=C_OK),
            T("linear in the readings, zero error", size=24, color=C_OK),
        ).arrange(DOWN, buff=0.16, aligned_edge=LEFT).move_to([col, -2.45, 0])
        fix_frame = boxed(fix, color=C_OK, buff=0.22)

        with self.voice(
            "Here is the sharpest example in the paper. Take one unit that squares a "
            "weighted sum of two inputs. Three probes determine this function "
            "completely: from three readings you can compute its value at every input. "
            "Identification is perfect."
        ) as v:
            v.until("Take one unit that squares")
            self.play(Write(law), run_time=1.3)
            v.until("Three probes determine")
            self.play(FadeIn(probes, shift=UP * 0.1), run_time=0.8)

        with self.voice(
            "Now let the weight vector turn through half a circle. The function, and so "
            "the readings, travel once around a loop and come back to where they started, "
            "because a weight vector and its negative square to the same function. But "
            "the weights themselves arrive at the opposite point."
        ) as v:
            self.play(FadeIn(loop), FadeIn(ring), FadeIn(heads), FadeIn(starts),
                      FadeIn(picture), FadeIn(angle), run_time=1.0)
            v.until("turn through half a circle")
            self.play(theta.animate.set_value(TAU), run_time=max(4.0, v.left() - 4.5),
                      rate_func=smooth)
            v.until("because a weight vector")
            self.play(FadeIn(ends[0]), run_time=0.6)
            v.until("arrive at the opposite point")
            self.play(FadeIn(ends[1]), run_time=0.6)

        corner = Square(side_length=0.22, color=C_BAD, stroke_width=3).move_to(
            right + np.array([0.11, 0.11, 0.0]))
        with self.voice(
            "A continuous decoder has to return the same weights at the start and at the "
            "end of that loop. So somewhere along the way its answer is perpendicular to "
            "the true weights, and there the unit it writes is off by at least one, the "
            "full size of the target. No continuous decoder into this single unit does "
            "better than writing zero."
        ) as v:
            v.until("has to return the same weights")
            self.play(FadeIn(steps[0], shift=LEFT * 0.12), GrowArrow(fixed), FadeIn(example),
                      run_time=0.9)
            v.until("So somewhere along the way")
            self.play(theta.animate.set_value(PI), FadeIn(steps[1], shift=LEFT * 0.12),
                      run_time=1.6)
            self.play(Create(corner), run_time=0.5)
            v.until("is off by at least one")
            self.play(FadeIn(steps[2], shift=LEFT * 0.12), run_time=0.7)

        with self.voice(
            "The fix is not more probes. Give the receiver three squaring features, and "
            "the right weights are a linear function of the same three readings, with "
            "zero error. The obstruction was never about information. It is the shape "
            "of the fiber of one prescribed unit."
        ) as v:
            v.until("Give the receiver three squaring")
            self.play(FadeIn(fix[0], shift=UP * 0.1), run_time=0.7)
            v.until("the right weights are a linear")
            self.play(FadeIn(fix[1], shift=UP * 0.1), run_time=0.7)
            v.until("with zero error")
            self.play(FadeIn(fix[2], shift=UP * 0.1), Create(fix_frame), run_time=0.8)
        for sub in (*picture.get_family(), *angle.get_family()):
            sub.clear_updaters()
        self.wait(0.4)
        self.wipe()

    # ------------------------------------------------------------ three obstacles
    def obstacles(self):
        self.beat("failures of the observation and of the receiver")
        frames = VGroup(
            self.panel(0, "the probes lose information", r"error at least $\frac12$"),
            self.panel(1, "the family is ambiguous", r"error at least $\frac12$"),
            self.panel(2, "the receiver is too small", r"error at least $\frac14$"))

        # 1: one reading in place of two
        side = 2.3
        corner = np.array([COLUMNS[0] - side / 2, CY - side / 2 + 0.1, 0.0])

        def at(u, v):
            return corner + side * np.array([u, v, 0.0])

        square = Square(side_length=side, color=C_DIM, stroke_width=2).move_to(at(0.5, 0.5))
        levels = VGroup(*[
            Line(at(max(0, c - 1), min(1, c)), at(min(1, c), max(0, c - 1)), color=C_S,
                 stroke_width=1.5, stroke_opacity=0.35)
            for c in np.arange(0.25, 2.0, 0.25) if abs(c - 1) > 1e-9
        ])
        shared = Line(at(0, 1), at(1, 0), color=C_S, stroke_width=4)
        pair = VGroup(Dot(at(0, 1), radius=0.11, color=WHITE),
                      Dot(at(1, 0), radius=0.11, color=C_ALT)).set_z_index(4)
        same = T("one reading: these two look alike", size=20, color=C_S)
        same.move_to([COLUMNS[0], at(0, 1)[1] + 0.32, 0])

        # 2: the probes never touch the term that differs
        cell = 0.72

        def rule(x, sign):
            grid = VGroup()
            for k, tex in enumerate(("1", "v", "u", sign + "uv")):
                i, j = divmod(k, 2)
                kind = C_BAD if k == 3 else C_S if k in (1, 2) else C_DIM
                sq = Square(side_length=cell, stroke_color=kind, stroke_width=2.5,
                            fill_color=PANEL, fill_opacity=1.0)
                sq.move_to([x + (j - 0.5) * cell, CY + 0.25 + (0.5 - i) * cell, 0])
                grid.add(VGroup(sq, M(tex, size=26, color=kind if k else C_DIM).move_to(sq)))
            return grid

        rules = VGroup(rule(COLUMNS[1] - 0.95, "+"), rule(COLUMNS[1] + 0.95, "-"))
        probed = T("probed", size=20, color=C_S).move_to([COLUMNS[1], CY + 1.35, 0])
        unseen = T("never probed, and different", size=20, color=C_BAD)
        unseen.move_to([COLUMNS[1], CY - 0.95, 0])

        # 3: one unit against a V
        def spot(t, y):
            return np.array([COLUMNS[2] + 1.5 * t, CY - 0.85 + 3.0 * y, 0.0])

        base = Line(spot(-1, 0), spot(1, 0), color=GREY_D, stroke_width=2)
        ts = (-1.0, 0.0, 1.0)
        vee = VMobject(color=WHITE, stroke_width=5).set_points_as_corners(
            [spot(t, target_v(t)) for t in ts])
        unit = VMobject(color=C_W, stroke_width=4).set_points_as_corners(
            [spot(t, one_unit(t)) for t in ts])
        misses = VGroup(*[Line(spot(t, target_v(t)), spot(t, one_unit(t)), color=C_BAD,
                               stroke_width=5)
                          for t in ts if abs(target_v(t) - one_unit(t)) > 1e-9])
        vee_lab = T("target", size=20).next_to(spot(1, 0.5), UP, buff=0.1)
        unit_lab = T("one unit", size=20, color=C_W).move_to(spot(0.65, 0.09))

        needs = VGroup(*[
            lines(rows, size=24, color=C_OK).move_to(frame[0])
            for rows, frame in zip((("probes that", "separate", "distinct models"),
                                    ("a target map", "well defined", "on behavior"),
                                    ("a receiver with", "enough capacity")), frames)])
        with self.voice(
            "Other failures show up earlier, in the observations or in what the receiver "
            "can reach. On the two families of section three, the paper pins down three "
            "requirements: probes faithful enough to separate distinct models, a target "
            "map that is well defined on behavior, and enough capacity in the receiving "
            "architecture. Drop any one of the three, and an exact failure floor kicks in."
        ) as v:
            cues = ("probes faithful enough", "a target map that", "and enough capacity")
            for cue, frame, need in zip(cues, frames, needs, strict=True):
                v.until(cue)
                self.play(FadeIn(frame[0]), FadeIn(need, shift=UP * 0.1), run_time=0.7)

        self.beat("Proposition 7: one scalar observation")
        with self.voice(
            "First, the probes might lose information. Give the decoder only one "
            "measurement instead of two, and pairs of very different models become "
            "indistinguishable, forcing any decoder to be off by at least one half on one "
            "of them."
        ) as v:
            self.play(FadeOut(needs[0]), FadeIn(frames[0][1]), FadeIn(square), FadeIn(levels),
                      run_time=0.9)
            v.until("and pairs of very different")
            self.play(Create(shared), FadeIn(pair, scale=2.0), FadeIn(same), run_time=1.0)
            v.until("forcing any decoder")
            self.play(FadeIn(frames[0][2], shift=UP * 0.1), run_time=0.7)

        self.beat("Proposition 8: an unknown interaction")
        with self.voice(
            "Second, the family itself can be ambiguous. If two distinct candidate rules "
            "agree on every single probe, no decoder on earth can tell which one it's "
            "looking at."
        ) as v:
            self.play(FadeOut(needs[1]), FadeIn(frames[1][1]), FadeIn(rules), run_time=0.9)
            v.until("If two distinct candidate")
            self.play(FadeIn(probed), run_time=0.5)
            v.until("no decoder on earth")
            self.play(FadeIn(unseen), FadeIn(frames[1][2], shift=UP * 0.1), run_time=0.8)

        self.beat("Proposition 9: limits of the receiver")
        with self.voice(
            "Third, the receiving architecture can simply lack capacity. A single ReLU "
            "unit can never bend into this V shape no matter how you tune its weights, "
            "leaving an unavoidable error of at least one quarter."
        ) as v:
            self.play(FadeOut(needs[2]), FadeIn(frames[2][1]), FadeIn(base), Create(vee),
                      FadeIn(vee_lab), run_time=1.0)
            v.until("A single ReLU unit")
            self.play(Create(unit), FadeIn(unit_lab), run_time=1.0)
            v.until("leaving an unavoidable")
            self.play(FadeIn(misses), FadeIn(frames[2][2], shift=UP * 0.1), run_time=0.8)
        self.wait(0.5)
        self.leave(stay=True)
