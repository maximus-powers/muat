"""Paper 1 film, part 6: summary.

Source: `05_papers/paper1_muat/main.tex`, abstract, Theorem 2 and the appendix (the
index of machine-checked statements).
"""
from paper1_kit import *


class Main(SilentScene):
    def construct(self):
        self.chapter(6, "Summary")
        self.recap()
        self.end_card()

    def recap(self):
        names = ("subject", "two evaluations", "ReLU decoder", "weights", "receiving network")
        colors = (WHITE, C_S, WHITE, C_W, C_W)
        chips = VGroup(*[chip(n, color=c, size=26, pad=0.5, height=0.8)
                         for n, c in zip(names, colors)])
        chips.arrange(RIGHT, buff=0.65).move_to(UP * 2.0)
        arrows = VGroup(*[flow_arrow(chips[k].get_right(), chips[k + 1].get_left())
                          for k in range(len(chips) - 1)])
        req = chip("request $q$", color=C_EDIT, size=24, height=0.7)
        req.next_to(chips[2], DOWN, buff=0.45)
        req[1].set_color(C_EDIT)
        req_arrow = flow_arrow(req.get_top(), chips[2].get_bottom(), color=C_EDIT)
        bounds = VGroup(
            M(r"\text{two rays:}\quad \text{error}\ \le\ \eta+\tfrac{5}{4m^2}", size=36),
            M(r"\text{bilinear:}\quad \text{error}\ \le\ 2\eta+\tfrac{1}{8m^2}", size=36),
        ).arrange(RIGHT, buff=1.1).move_to(DOWN * 0.45)
        fails = VGroup(*[chip(t, color=C_BAD, size=24, height=0.75) for t in (
            "observation loses information", "family is ambiguous",
            "receiving network too small")])
        fails.arrange(RIGHT, buff=0.45).move_to(DOWN * 2.0)

        self.cap("Two evaluations, one ReLU decoder, a fixed number of weights.")
        self.play(LaggedStart(*[FadeIn(c, shift=RIGHT * 0.15) for c in chips], lag_ratio=0.3),
                  LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.3), run_time=2.4)
        self.play(FadeIn(req), GrowArrow(req_arrow), run_time=0.8)
        self.cap(r"Error of order $1/m^2$ plus the observation error, uniformly.")
        self.play(LaggedStart(*[Write(b) for b in bounds], lag_ratio=0.6), run_time=2.6)
        self.cap("Drop a hypothesis, and one of three obstacles appears.")
        self.play(LaggedStart(*[FadeIn(f, shift=UP * 0.15) for f in fails], lag_ratio=0.4),
                  run_time=2.0)
        self.wipe(run_time=1.0)

    def end_card(self):
        keep = list(self._keep)
        self._keep.clear()
        ttl = T("A Meta Universal Approximation Theorem", size=54)
        rule = Line(LEFT * 2.4, RIGHT * 2.4, color=C_S, stroke_width=3)
        lean = lines(["The statements are machine-checked in Lean 4.",
                      "The index is in the appendix of the paper."], size=28)
        VGroup(ttl, rule, lean).arrange(DOWN, buff=0.42)
        self.play(*[FadeOut(k) for k in keep], Write(ttl), Create(rule), run_time=1.8)
        self.play(FadeIn(lean, shift=UP * 0.2), run_time=0.9)
        self.wait(3.5)
        self._marks.append(self.now() - 0.05)
        self.wipe(run_time=1.2)
