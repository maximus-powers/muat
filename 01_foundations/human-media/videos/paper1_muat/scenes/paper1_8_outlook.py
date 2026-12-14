"""Section 5: related literature and outlook, with the summary.

Source: the section "Related Literature and Outlook" and the appendix "Machine-Checked
Formalization Index". The four groups of the first scene follow the section's
paragraphs on approximation, identification through observations, symmetry and weight
space, and synthesis and controlled modification. Every name and year on screen is an
entry of the paper's reference list, which has 51 entries; the paper cites Cayley,
Yoneda and Lawvere in section 2.1. The outlook paragraph: to extend the theorem to
another family, identify behavioral coordinates on which the requested operation
depends and exhibit an admissible weight map stable in those coordinates. The appendix
lists 72 named results checked in Lean 4.
"""
from paper1_kit import *

RESULTS, REFERENCES = 72, 51             # counts stated in the paper's appendix and list
GROUPS = (
    ("approximation", C_W,
     ("Cybenko 1989", "Hornik, Stinchcombe and White 1989", "Chen and Chen 1995")),
    ("identification through observations", C_S,
     ("Cayley 1854, Yoneda 1954, Lawvere 1973", "Ho and Kalman 1966",
      "Kriegeskorte et al. 2008")),
    ("symmetry and weight space", C_ALT,
     ("Hecht-Nielsen 1990", "Sussmann 1992", "Kaushik et al. 2025")),
    ("synthesis and controlled modification", C_EDIT,
     ("Ha et al. 2017", "Meng et al. 2022", "Charakorn et al. 2025")),
)


class Main(NarratedScene):
    section = "5"

    def construct(self):
        self.enter_section("Section five, the last: the earlier work, and the outlook.",
                           after="4")
        self.lineage()
        self.recap()
        self.credits()

    # -------------------------------------------------------------- where it stands
    def lineage(self):
        self.beat("related literature")
        spots = [np.array([x, y, 0.0]) for y in (1.45, -0.85) for x in (-3.35, 3.35)]
        cards = VGroup()
        for spot, (title, color, names) in zip(spots, GROUPS):
            box = card(6.3, 2.05).move_to(spot)
            head = T(title, size=26, color=color).move_to(box.get_top() + DOWN * 0.38)
            body = lines(names, size=22, color=WHITE, buff=0.12).move_to(
                box.get_center() + DOWN * 0.28)
            cards.add(VGroup(box, head, body))
        count = T(f"{REFERENCES} references in the paper", size=22, color=GREY_C)
        count.move_to([0, 2.85, 0])

        with self.voice(
            "This result stands on a long line of work, and the paper's last section "
            "places it there. Universal approximation, for functions and then for "
            "operators. The study of what observations can identify. The symmetries of "
            "weight space. And the recent networks that write or edit the weights of "
            "other networks."
        ) as v:
            v.until(0.12)
            self.play(FadeIn(count), run_time=0.6)
            for box, until in zip(cards, (0.32, 0.52, 0.68, 0.8)):
                v.until(until)
                self.play(FadeIn(box, shift=UP * 0.12), run_time=0.8)

        steps = VGroup(*[chip(text, color=color, size=24, pad=0.55, height=0.8,
                              text_color=color)
                         for text, color in (("probe readings", C_S),
                                             ("weights for a named receiver", C_W),
                                             ("error bounded in advance", C_OK))])
        steps.arrange(RIGHT, buff=0.8).move_to([0, -2.9, 0])
        arrows = VGroup(*[flow_arrow(a.get_right(), b.get_left())
                          for a, b in itertools.pairwise(steps)])
        added = T("added here", size=22, color=GREY_C).next_to(steps[0], UP, buff=0.14,
                                                               aligned_edge=LEFT)
        with self.voice(
            "What this paper adds is the full path in one statement: from probe "
            "readings, to weights for a named receiver, with the error bounded in "
            "advance."
        ) as v:
            self.play(FadeIn(added), run_time=0.5)
            v.until(0.4)
            self.play(FadeIn(steps[0], shift=UP * 0.12), run_time=0.6)
            v.until(0.56)
            self.play(GrowArrow(arrows[0]), FadeIn(steps[1], shift=UP * 0.12), run_time=0.7)
            v.until(0.8)
            self.play(GrowArrow(arrows[1]), FadeIn(steps[2], shift=UP * 0.12), run_time=0.7)
        self.wait(0.3)
        self.wipe()

    # --------------------------------------------------------------------- recap
    def recap(self):
        self.beat("the whole picture")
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
        extend = VGroup(T(r"$\rightarrow$", size=34, color=C_EDIT),
                        lines(["to go further: find the coordinates of behavior the request "
                               + "depends on,",
                               "and a stable way to write weights from them"], size=26,
                              edge=LEFT)).arrange(RIGHT, buff=0.25)
        open_q = VGroup(T("?", size=34, color=C_S),
                        T("how far it stretches on large models: a separate, empirical question",
                          size=26, color=C_DIM)).arrange(RIGHT, buff=0.25)
        VGroup(proved, extend, open_q).arrange(DOWN, buff=0.26, aligned_edge=LEFT).move_to(
            [0, -2.75, 0])
        self.beat("outlook")
        with self.voice(
            "It is proved for two small families, with explicit bounds and explicit "
            "limits. The recipe for the next family is stated plainly: find the "
            "coordinates of behavior that the request depends on, and a stable way to "
            "write weights from them. How far that stretches on large models is an "
            "empirical question, and a separate one."
        ) as v:
            self.play(FadeIn(proved, shift=UP * 0.12), run_time=0.8)
            v.until(0.24)
            self.play(FadeIn(extend, shift=UP * 0.12), run_time=0.8)
            v.until(0.7)
            self.play(FadeIn(open_q, shift=UP * 0.12), run_time=0.8)
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------------------- credits
    def credits(self):
        self.beat("machine-checked formalization")
        title = T("A Meta Universal Approximation Theorem", size=50)
        rule = Line(LEFT * 2.6, RIGHT * 2.6, color=C_S, stroke_width=3)
        lean = VGroup(T(r"$\checkmark$", size=34, color=C_OK),
                      T(f"{RESULTS} named results, machine-checked in Lean 4", size=30))
        lean.arrange(RIGHT, buff=0.25)
        short = VGroup(
            M(r"e+2Lh", size=34), M(r"\eta+\frac{5}{4m^{2}}", size=34),
            M(r"\frac{\delta^{2}}{1-c^{2}}", size=34),
            M(r"\left\lceil\log_{2}\left\lceil\frac{1}{2\varepsilon}\right\rceil\right\rceil",
              size=34),
            M(r"1-\frac{K}{N}", size=34),
        ).arrange(RIGHT, buff=0.8).set_color(C_DIM)
        paper = T("full statements and proofs: in the paper", size=28, color=C_DIM)
        VGroup(title, rule, lean, short, paper).arrange(DOWN, buff=0.5).move_to(UP * 0.1)

        with self.voice(
            "The paper lists seventy-two named results, and each one has been checked "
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
        with self.voice(
            "One network that reads, writes, and edits another. For two small families, "
            "that is now a theorem, with its laws worked out."
        ) as v:
            self.play(Indicate(title, color=C_S, scale_factor=1.04), run_time=1.6)
        self.wait(2.5)
        self._marks.append(self.now() - 0.05)
        self.leave(run_time=1.2)
