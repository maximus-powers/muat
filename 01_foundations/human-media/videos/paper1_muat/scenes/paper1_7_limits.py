"""Part 7: where the result has to fail, and the summary.

Source: the section "Necessity of the hypotheses" and the appendix. Proposition (one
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
    def construct(self):
        self.chapter(7, "Where it has to fail")
        self.obstacles()
        self.recap()
        self.credits()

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

        with self.voice(
            "A theorem is only as trustworthy as its failure cases, so the paper proves "
            "those as well. Three things can break the result."
        ) as v:
            v.until(0.62)
            self.play(LaggedStart(*[FadeIn(f[0]) for f in frames], lag_ratio=0.25),
                      run_time=1.2)

        with self.voice(
            "First, the probes can lose information. Give the decoder one reading in "
            "place of two, and some pair of very different subjects looks identical. "
            "Whatever it writes, it is wrong by at least one half for one of them."
        ) as v:
            self.play(FadeIn(frames[0][1]), FadeIn(square), FadeIn(levels), run_time=0.9)
            v.until(0.42)
            self.play(Create(shared), FadeIn(pair, scale=2.0), FadeIn(same), run_time=1.0)
            v.until(0.72)
            self.play(FadeIn(frames[0][2], shift=UP * 0.1), run_time=0.7)

        with self.voice(
            "Second, the family can be ambiguous. If two candidate rules agree at every "
            "probe, no decoder can know which one it is facing."
        ) as v:
            self.play(FadeIn(frames[1][1]), FadeIn(rules), run_time=0.9)
            v.until(0.36)
            self.play(FadeIn(probed), run_time=0.5)
            v.until(0.6)
            self.play(FadeIn(unseen), FadeIn(frames[1][2], shift=UP * 0.1), run_time=0.8)

        with self.voice(
            "Third, the receiving network can be too small. A single ReLU unit cannot "
            "make this V shape, whatever weights it is given. It is always off by at "
            "least one quarter."
        ) as v:
            self.play(FadeIn(frames[2][1]), FadeIn(base), Create(vee), FadeIn(vee_lab),
                      run_time=1.0)
            v.until(0.34)
            self.play(Create(unit), FadeIn(unit_lab), run_time=1.0)
            v.until(0.72)
            self.play(FadeIn(misses), FadeIn(frames[2][2], shift=UP * 0.1), run_time=0.8)
        self.wait(0.4)
        self.wipe()

    # --------------------------------------------------------------------- recap
    def recap(self):
        def row(y, items, tag):
            chips = VGroup(*[chip(text, color=color, size=24, pad=0.55, height=0.8,
                                  text_color=color) for text, color in items])
            chips.arrange(RIGHT, buff=0.8).move_to([0, y, 0])
            arrows = VGroup(*[flow_arrow(a.get_right(), b.get_left())
                              for a, b in itertools.pairwise(chips)])
            name = T(tag, size=22, color=GREY_C).next_to(chips[0], UP, buff=0.14,
                                                         aligned_edge=LEFT)
            return VGroup(chips, arrows, name)

        classic = row(1.95, (("a function", WHITE), ("weights", C_W), ("every input", WHITE)),
                      "classical")
        meta = row(0.4, (("an operation on networks", WHITE), ("decoder weights", C_W),
                         ("every subject and request", WHITE)), "this paper")
        how = VGroup(*[chip(text, color=color, size=24, pad=0.55, height=0.8,
                            text_color=color)
                       for text, color in (("reads behavior through probes", C_S),
                                           ("writes weights", C_W),
                                           ("error chosen in advance", C_OK))])
        how.arrange(RIGHT, buff=0.4).move_to([0, -1.05, 0])

        with self.voice(
            "So here is the whole picture. The classical theorem says a network can "
            "stand in for a function. This one says that, under explicit conditions, a "
            "network can stand in for an operation on networks. It reads behavior "
            "through a few probes, and writes weights, to an accuracy chosen in advance."
        ) as v:
            v.until(0.12)
            self.play(FadeIn(classic, shift=UP * 0.12), run_time=0.9)
            v.until(0.36)
            self.play(FadeIn(meta, shift=UP * 0.12), run_time=0.9)
            v.until(0.66)
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in how],
                                  lag_ratio=0.6), run_time=2.6)

        proved = VGroup(T(r"$\checkmark$", size=34, color=C_OK),
                        T("proved for two small families, with explicit bounds and limits",
                          size=26)).arrange(RIGHT, buff=0.25)
        open_q = VGroup(T("?", size=34, color=C_S),
                        T("how far it stretches on large models: a separate, empirical question",
                          size=26, color=C_DIM)).arrange(RIGHT, buff=0.25)
        VGroup(proved, open_q).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to(
            [0, -2.65, 0])
        with self.voice(
            "It is proved for two small families, with explicit bounds and explicit "
            "limits. How far it stretches on large models is an empirical question, and "
            "a separate one."
        ) as v:
            self.play(FadeIn(proved, shift=UP * 0.12), run_time=0.8)
            v.until(0.5)
            self.play(FadeIn(open_q, shift=UP * 0.12), run_time=0.8)
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------------------- credits
    def credits(self):
        title = T("A Meta Universal Approximation Theorem", size=50)
        rule = Line(LEFT * 2.6, RIGHT * 2.6, color=C_S, stroke_width=3)
        lean = VGroup(T(r"$\checkmark$", size=34, color=C_OK),
                      T("36 named results, machine-checked in Lean 4", size=30))
        lean.arrange(RIGHT, buff=0.25)
        short = VGroup(
            M(r"e+2Lh", size=34), M(r"\eta+\frac{5}{4m^{2}}", size=34),
            M(r"\frac{\delta^{2}}{1-c^{2}}", size=34), M(r"1-\frac{K}{N}", size=34),
        ).arrange(RIGHT, buff=1.0).set_color(C_DIM)
        paper = T("full statements and proofs: in the paper", size=28, color=C_DIM)
        VGroup(title, rule, lean, short, paper).arrange(DOWN, buff=0.5).move_to(UP * 0.1)

        with self.voice(
            "The paper's results, thirty six named statements in all, have been checked "
            "by machine in the Lean proof assistant. The formulas you saw here are the "
            "short list. The full statements and proofs are in the paper."
        ) as v:
            self.play(Write(title), Create(rule), run_time=1.5)
            v.until(0.2)
            self.play(FadeIn(lean, shift=UP * 0.12), run_time=0.8)
            v.until(0.58)
            self.play(LaggedStart(*[FadeIn(f, shift=UP * 0.1) for f in short],
                                  lag_ratio=0.25), run_time=1.4)
            v.until(0.8)
            self.play(FadeIn(paper), run_time=0.7)
        self.wait(2.5)
        self._marks.append(self.now() - 0.05)
        self.wipe(run_time=1.2)
        self.wait(0.3)
