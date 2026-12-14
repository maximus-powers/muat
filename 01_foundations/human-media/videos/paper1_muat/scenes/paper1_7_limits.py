"""Section 4.3: sharp obstructions and necessity of the hypotheses.

Source: the subsection "Sharp Obstructions and Necessity of the Hypotheses". Proposition (one
continuous scalar observation): some two subjects at distance one share the reading,
so the error is at least 1/2 for one of them. Proposition (an unknown interaction):
two laws that differ only in the sign of the product term give the same two probe
readings, and the error is at least 1/2 for one of them. Proposition (two restrictions
on the receiving network): a single ReLU unit misses the target by at least 1/4.

The single reading drawn in the first panel, the sum of the two coordinates, is one
example of a continuous reading.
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
    section = "4.3"

    def construct(self):
        self.next_subsection("That brings us to the final part of section four: the exact "
                             "checklist of conditions that makes uniform weight synthesis "
                             "possible.")
        self.obstacles()

    def panel(self, k: int, title: str, floor: str) -> VGroup:
        box = card(4.35, 4.9).move_to([COLUMNS[k], CY, 0])
        head = T(f"{k + 1}\\ \\ $\\cdot$\\ \\ {title}", size=26)
        head.move_to(box.get_top() + DOWN * 0.42)
        foot = T(floor, size=26, color=C_BAD).move_to(box.get_bottom() + UP * 0.42)
        return VGroup(box, head, foot)

    # ------------------------------------------------------------ three obstacles
    def obstacles(self):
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
            "In our two families the square closes uniformly, and that rests on three "
            "sharp conditions: probes faithful enough to separate distinct models, a "
            "target map that is well defined on behavior, and enough capacity in the "
            "receiving architecture. Each one is necessary: drop any one of the three, and "
            "an exact failure floor kicks in."
        ) as v:
            cues = ("probes faithful enough", "a target map that", "and enough capacity")
            for cue, frame, need in zip(cues, frames, needs, strict=True):
                v.until(cue)
                self.play(FadeIn(frame[0]), FadeIn(need, shift=UP * 0.1), run_time=0.7)

        self.beat("Proposition: one continuous scalar observation")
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

        self.beat("Proposition: an unknown interaction")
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

        self.beat("Proposition: two restrictions on the receiving network")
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
        self.leave()
