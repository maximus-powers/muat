"""Section 3.2: weight selection for a prescribed receiver.

Source: the subsection "Weight selection for a prescribed receiver". Proposition 5
(receiver certificate): continuous weights with residual a, and a receiver whose
output moves little when the weights move little, give in every uniformly dense
decoder class one decoder with uniform error below a + t, for each t > 0. An exact
selection has a = 0. Corollary 2 (activation-agnostic pullback synthesis) is that
exact case: a continuous exact selection, a receiver uniformly continuous near it and
a dense decoder class. Density is classical for one hidden layer with a continuous
nonpolynomial activation. Table 1 lists six receivers read through two probes. In the
first two the construction also gives explicit weights and a rate. Corollary 3 (two
probes for smooth receiving units): a tanh(bx) with a, b > 0 (probes at 1 and 2) and
a SiLU(bx), a GELU(bx) with ab != 0 (probes at 1 and -1). The paragraph "Scalar
softmax pooling over two tokens": v {x2 + (x1 - x2) s(q0 k (x1 - x2))} depends on the
query and key only through q0 k, the readings at (1, 1) and (1, 0) are v and
v s(q0 k), and v = y1, q0 k = log(y2 / (y1 - y2)).

The lengths of the two parts of the error bar are schematic.
"""
from paper1_kit import *

SMOOTH = (("sigmoid", lambda x: 1 / (1 + np.exp(-x))), ("tanh", np.tanh), ("GELU", gelu),
          ("SiLU", silu))
# The second corollary's units: name, activation, probe inputs, recovery formula, the
# heights its panel spans, and the weights it needs.
UNITS = (("tanh", np.tanh, (1.0, 2.0), tanh_weights, (-2.0, 2.0), r"needs $a>0$ and $b>0$"),
         ("SiLU", silu, (1.0, -1.0), silu_weights, (-0.7, 2.9), r"needs $ab\neq 0$"),
         ("GELU", gelu, (1.0, -1.0), gelu_weights, (-0.7, 2.9), r"needs $ab\neq 0$"))
# Table 1 of the paper: receiver, probe inputs, recovered coordinates, guarantee.
TABLE = (
    ("two-ray ReLU", r"$(1,0),\ (0,1)$", r"$u,\ v\in[0,1]$", "explicit bound"),
    ("bilinear ReLU", r"$(E_{10},0),\ (E_{01},0)$", r"$u,\ v\in[0,1]$", "explicit bound"),
    (r"$\tanh$ unit", r"$1,\ 2$", r"$a,\ b>0$", "uniform synthesis"),
    ("SiLU unit", r"$1,\ -1$", r"$a,\ b$ with $ab\neq 0$", "uniform synthesis"),
    ("Gaussian GELU unit", r"$1,\ -1$", r"$a,\ b$ with $ab\neq 0$", "uniform synthesis"),
    ("scalar softmax pooling", r"$(1,1),\ (1,0)$", r"$q_0k$ and $v\neq 0$",
     "uniform synthesis"),
)


def activation_cards(xs, y: float, width: float = 1.7, height: float = 1.5) -> VGroup:
    """One small card per smooth activation, each a VGroup(box, curve, name)."""
    cards = VGroup()
    for x, (name, act) in zip(xs, SMOOTH, strict=True):
        box = card(width, height).move_to([x, y, 0])
        heights = [float(act(r)) for r in np.linspace(-4, 4, 81)]
        curve = mini_curve(act, width - 0.4, height - 0.55, x_range=(-4, 4),
                           y_range=(min(heights), max(heights))).move_to(box)
        cards.add(VGroup(box, curve,
                         T(name, size=22, color=C_DIM).next_to(box, DOWN, buff=0.14)))
    return cards


class Main(NarratedScene):
    section = "3.2"

    def construct(self):
        self.next_subsection(
            "In theorem one, the receiver was a linear head on features we were free to "
            "choose. What if the receiving architecture is prescribed? Then the decoder "
            "has to select weights inside it, and the second part of section three says "
            "when that works.")
        self.certificate()
        self.other_activations()
        self.table()
        self.smooth_units()
        self.pooling()

    # --------------------------------------------------------------- the certificate
    def certificate(self):
        self.beat("Proposition 5: receiver certificate")
        y = 1.75
        steps = VGroup(*[chip(text, color=color, size=24, pad=0.5, height=0.75,
                              text_color=color)
                         for text, color in (("observation", C_S),
                                             ("selected weights", C_W),
                                             ("realized function", WHITE),
                                             ("target", C_EDIT))])
        steps.arrange(RIGHT, buff=1.0).move_to([0, y, 0])
        arrows = VGroup(*[flow_arrow(a.get_right(), b.get_left())
                          for a, b in itertools.pairwise(steps[:3])])
        miss = M(r"\le a", size=30, color=C_BAD).move_to(
            (steps[2].get_right() + steps[3].get_left()) / 2)
        rule_lab = T("a continuous selection rule", size=20, color=C_DIM).next_to(
            VGroup(steps[0], steps[1]), UP, buff=0.16)

        left, y_bar, tall = -6.2, -0.55, 0.6
        len_a, len_t = 3.4, 2.2

        def seg(x0, length, color):
            box = Rectangle(width=length, height=tall, stroke_width=0, fill_color=color,
                            fill_opacity=0.75)
            return box.move_to([x0, y_bar, 0], aligned_edge=LEFT)

        seg_a, seg_t = seg(left, len_a, C_BAD), seg(left + len_a, len_t, C_W)
        name_a = VGroup(M("a", size=34), T("residual of the selection", size=22, color=C_DIM))
        name_a.arrange(DOWN, buff=0.1).next_to(seg_a, DOWN, buff=0.16)
        name_t = VGroup(M("t", size=34), T("the decoder's share", size=22, color=C_DIM))
        name_t.arrange(DOWN, buff=0.1).next_to(seg_t, DOWN, buff=0.16)
        stays = T("stays, even for a perfect decoder", size=22, color=C_BAD).next_to(
            seg_a, UP, buff=0.14)
        total = M(r"\text{error of one decoder}", r"\ <\ ", "a", "+", "t", size=40)
        total.move_to([3.4, y_bar, 0])
        total[2].set_color(C_BAD)
        total[4].set_color(C_W)
        frame = boxed(total, buff=0.22)
        stable = T("needs a stable receiver: nearby weights, nearby functions", size=22,
                   color=C_OK).move_to([0, -2.45, 0])
        exact = T("exact selection: $a=0$, and the error is as small as you like", size=26)
        exact.move_to([0, -3.15, 0])

        with self.voice(
            "Start with a certificate. Suppose some rule selects weights continuously "
            "from the observation, and the receiver built from those weights misses the "
            "target by at most a. That residual belongs to the selection, not to the "
            "decoder: it stays even if the decoder reproduces the rule perfectly."
        ) as v:
            v.until("some rule selects weights")
            self.play(FadeIn(steps[0]), GrowArrow(arrows[0]), FadeIn(steps[1]),
                      FadeIn(rule_lab), run_time=1.0)
            v.until("and the receiver built")
            self.play(GrowArrow(arrows[1]), FadeIn(steps[2]), run_time=0.8)
            v.until("misses the target")
            self.play(FadeIn(steps[3]), FadeIn(miss, scale=1.3), run_time=0.8)
            v.until("That residual belongs")
            self.play(FadeIn(seg_a), FadeIn(name_a), run_time=0.8)
            v.until("it stays even if")
            self.play(FadeIn(stays, shift=UP * 0.1), run_time=0.6)

        with self.voice(
            "If the receiver is also stable, so that nearby weights give nearby "
            "functions, then every universal approximator contains one decoder whose "
            "total error is below a plus t, for any margin t you like. And when the "
            "selection is exact, a is zero, so the error can be made as small as you "
            "want."
        ) as v:
            v.until("nearby weights give nearby")
            self.play(FadeIn(stable, shift=UP * 0.1), run_time=0.7)
            v.until("total error is below")
            self.play(FadeIn(seg_t), FadeIn(name_t), Write(total), run_time=1.3)
            self.play(Create(frame), run_time=0.6)
            v.until("And when the selection is exact")
            self.play(FadeIn(exact, shift=UP * 0.1), run_time=0.7)
            self.play(seg_a.animate.set_opacity(0.15), stays.animate.set_opacity(0.3),
                      run_time=0.8)
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------------ the second theorem
    def other_activations(self):
        self.beat("Corollary 2: pullback synthesis")
        head = T("exact selection, for any activation", size=36).move_to(UP * 2.55)
        claim = T("one fixed decoder, within any tolerance, for every subject and request",
                  size=28).move_to(UP * 1.6)
        claim_box = boxed(claim, buff=0.22)
        texts = (["the right weights change continuously", "with the readings and the request",
                  "(over a compact range)"],
                 ["the receiver is stable: a small change", "in weights is a small change",
                  "in behavior"],
                 ["the decoder family can approximate", "any continuous map"])
        needs = VGroup()
        for x, rows in zip((-4.55, 0.0, 4.55), texts):
            box = card(4.3, 1.45, color=C_OK, stroke=2).move_to([x, -0.05, 0])
            needs.add(VGroup(box, lines(rows, size=22, color=WHITE, buff=0.1).move_to(box)))
        needs_lab = T("it needs", size=24, color=C_OK).next_to(needs, UP, buff=0.14,
                                                               aligned_edge=LEFT)
        cards = activation_cards((1.35, 2.95, 4.55, 6.15), -1.85, width=1.4, height=1.15)
        source = lines(["classical universal approximation", "supplies such decoder families"],
                       size=24, edge=RIGHT).next_to(cards, LEFT, buff=0.45)
        trade = VGroup(
            T("Corollary 2: such a decoder exists", size=24),
            T("explicit weights and a rate: section 3.3", size=24, color=C_W)).arrange(
                RIGHT, buff=0.9)
        trade.move_to([0, -3.4, 0])

        with self.voice(
            "The exact case is the paper's second corollary, and it does not care which "
            "activation the receiver uses: one fixed decoder, within any tolerance you "
            "choose, for every subject and every request at once."
        ) as v:
            self.play(FadeIn(head, shift=UP * 0.15), run_time=0.8)
            v.until("one fixed decoder")
            self.play(FadeIn(claim), Create(claim_box), run_time=1.1)

        with self.voice(
            "It asks for three things. The right weights must change continuously with "
            "the probe readings and the request. The receiving network must be stable, so "
            "that a small change in weights is a small change in behavior. And the decoder "
            "family must be able to approximate any continuous map, which classical "
            "universal approximation provides for sigmoid, hyperbolic tangent, SiLU, and "
            "GELU networks."
        ) as v:
            self.play(FadeIn(needs_lab), run_time=0.5)
            for cue, need in zip(("The right weights must", "The receiving network must",
                                  "And the decoder family"), needs, strict=True):
                v.until(cue)
                self.play(FadeIn(need, shift=UP * 0.12), run_time=0.8)
            v.until("which classical universal")
            self.play(FadeIn(source), run_time=0.6)
            self.play(LaggedStart(*[FadeIn(shape, shift=UP * 0.1) for shape in cards],
                                  lag_ratio=0.4), run_time=2.0)

        with self.voice(
            "Notice what kind of statement this is. It guarantees that such a decoder "
            "exists. It does not hand you its weights, or a rate. For that, the paper "
            "builds one by hand, and that is where this section ends."
        ) as v:
            self.play(FadeIn(trade[0], shift=UP * 0.1), run_time=0.8)
            v.until("For that, the paper builds")
            self.play(FadeIn(trade[1], shift=UP * 0.1), run_time=0.8)
        self.wait(0.3)
        self.wipe()

    # -------------------------------------------------------------------- Table 1
    def table(self):
        self.beat("Table 1: two-probe receivers")
        cols = (-6.3, -2.35, 0.95, 4.05)
        top = 2.15
        heads = VGroup(*[T(text, size=22, color=GREY_C).move_to([x, top, 0], aligned_edge=LEFT)
                         for x, text in zip(cols, ("receiver", "two probe inputs",
                                                   "what they recover", "guarantee"))])
        rule = Line([-6.4, top - 0.36, 0], [6.4, top - 0.36, 0], color=GREY_B, stroke_width=2)
        rows = VGroup()
        for k, entry in enumerate(TABLE):
            y = top - 0.95 - 0.8 * k
            ink = (C_W, C_S, WHITE, C_OK if entry[3].startswith("explicit") else C_DIM)
            row = VGroup(*[T(text, size=26, color=color).move_to([x, y, 0], aligned_edge=LEFT)
                           for x, text, color in zip(cols, entry, ink)])
            row.add(Line([-6.4, y - 0.4, 0], [6.4, y - 0.4, 0], color=GREY_E, stroke_width=1))
            rows.add(row)

        with self.voice(
            "The paper then checks six small receivers, each read through exactly two "
            "probes. Two are built on ReLU, and for those the construction also gives "
            "explicit weights and a rate. Three are single smooth units, on hyperbolic "
            "tangent, SiLU and GELU. And the last is a softmax pooling over two tokens, "
            "a first step toward attention."
        ) as v:
            self.play(FadeIn(heads), Create(rule), run_time=0.8)
            v.until("Two are built on ReLU")
            self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rows[:2]],
                                  lag_ratio=0.4), run_time=1.0)
            v.until("Three are single smooth units")
            self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rows[2:5]],
                                  lag_ratio=0.4), run_time=1.3)
            v.until("And the last is a softmax")
            self.play(FadeIn(rows[5], shift=UP * 0.1), run_time=0.7)
        self.wait(0.5)
        self.wipe()

    # ---------------------------------------------------------- the second corollary
    def smooth_units(self):
        self.beat("Corollary 3: two probes for smooth units")
        a, b = ValueTracker(1.2), ValueTracker(0.8)
        wide, tall, reach = 3.3, 1.4, (-2.5, 2.5)
        head = T("two probe activations recover both weights", size=36).move_to(UP * 2.6)
        truth = VGroup(T(r"one unit $a\,\sigma(bx)$ with amplitude $a=$", size=28),
                       live_number(a.get_value, size=34),
                       T("and stretch $b=$", size=28), live_number(b.get_value, size=34))
        truth.arrange(RIGHT, buff=0.14).move_to(UP * 1.85)

        def panel(x: float, name, act, inputs, recover, heights, need):
            mid = np.array([x, -0.2, 0.0])
            box = card(4.2, 3.0).move_to([x, -0.45, 0])

            def spot(at: float, value: float) -> np.ndarray:
                return mid + np.array([wide * ((at - reach[0]) / (reach[1] - reach[0]) - 0.5),
                                       tall * ((value - heights[0]) / (heights[1] - heights[0])
                                               - 0.5), 0.0])

            def unit(at):
                return scaled_unit(act, a.get_value(), b.get_value(), at)

            def readings() -> list[float]:
                return [float(unit(at)) for at in inputs]

            title = VGroup(T(name, size=26),
                           T(f"probes at ${inputs[0]:g}$ and ${inputs[1]:g}$", size=22,
                             color=C_S)).arrange(RIGHT, buff=0.3)
            title.move_to(box.get_top() + DOWN * 0.3)
            cross = VGroup(Line(spot(reach[0], 0), spot(reach[1], 0)),
                           Line(spot(0, heights[0]), spot(0, heights[1])))
            cross.set_stroke(GREY_D, 1.5)
            curve = always_redraw(lambda: mini_curve(unit, wide, tall, x_range=reach,
                                                     y_range=heights, stroke=4).shift(mid))
            marks = always_redraw(lambda: VGroup(*[
                VGroup(Line(spot(at, 0), spot(at, value), color=C_S, stroke_width=2.5),
                       Dot(spot(at, value), radius=0.08, color=C_S))
                for at, value in zip(inputs, readings())]))
            got = VGroup(T("recovered", size=22, color=C_DIM), *[
                VGroup(M(f"{name}=", size=30, color=C_S),
                       live_number(lambda k=k: recover(*readings())[k], size=30,
                                   color=C_S)).arrange(RIGHT, buff=0.1)
                for k, name in enumerate("ab")])
            got.arrange(RIGHT, buff=0.3).move_to(box.get_bottom() + UP * 0.32)
            needs = T(need, size=24, color=C_OK).next_to(box, DOWN, buff=0.2)
            return VGroup(box, title, cross, curve), VGroup(marks, got), needs

        panels = [panel(x, *unit) for x, unit in zip((-4.55, 0.0, 4.55), UNITS, strict=True)]
        proof = VGroup(T(r"$\checkmark$", size=30, color=C_OK),
                       T("recovery formulas machine-checked in Lean 4", size=24, color=C_DIM))
        proof.arrange(RIGHT, buff=0.2).move_to([0, -3.5, 0])

        with self.voice(
            "Take the three smooth units first. Each has two weights, an amplitude and a "
            "stretch, and is built on hyperbolic tangent, SiLU, or GELU. In every case, "
            "two probe activations recover both weights exactly, by a formula you can "
            "write down."
        ) as v:
            self.play(FadeIn(truth), run_time=0.8)
            for cue, (frame, _, _) in zip(("built on hyperbolic", "SiLU", "or GELU"), panels,
                                          strict=True):
                v.until(cue)
                self.play(FadeIn(frame), run_time=0.6)
            v.until("In every case")
            self.play(FadeIn(head, shift=UP * 0.15),
                      *[FadeIn(found) for _, found, _ in panels], run_time=0.9)
            for aa, bb in ((0.7, 1.4), (1.6, 0.5)):
                self.play(a.animate.set_value(aa), b.animate.set_value(bb), run_time=1.6)

        with self.voice(
            "The fine print is short. For hyperbolic tangent, both weights must be "
            "positive, which picks one side of the sign symmetry from section two. For "
            "SiLU and GELU, neither weight can be zero. These recovery formulas are "
            "machine-checked too."
        ) as v:
            v.until("both weights must be")
            self.play(FadeIn(panels[0][2], shift=UP * 0.1), run_time=0.7)
            self.play(a.animate.set_value(1.2), b.animate.set_value(0.8), run_time=1.6)
            v.until("For SiLU and GELU")
            self.play(FadeIn(panels[1][2], shift=UP * 0.1),
                      FadeIn(panels[2][2], shift=UP * 0.1), run_time=0.7)
            v.until("These recovery formulas")
            self.play(FadeIn(proof, shift=UP * 0.1), run_time=0.7)
        for frame, found, _ in panels:
            for sub in (*frame.get_family(), *found.get_family(), *truth.get_family()):
                sub.clear_updaters()
        self.wait(0.3)
        self.wipe()

    # ----------------------------------------------------- softmax pooling, two tokens
    def pooling(self):
        self.beat("softmax pooling over two tokens")
        alpha, value = ValueTracker(0.8), ValueTracker(1.5)

        def readings() -> tuple[float, float]:
            return pool_readings(alpha.get_value(), value.get_value())

        law = M(r"\text{output}", "=", "v", r"\,\bigl(", "s", r"\,x_1+(1-", "s", r")\,x_2\bigr)",
                size=40).move_to([-3.4, 2.1, 0])
        share = M("s", "=", r"\frac{1}{1+e^{-q_0k\,(x_1-x_2)}}", size=38)
        share.next_to(law, DOWN, buff=0.4, aligned_edge=LEFT)
        for part in (law[4], law[6], share[0]):
            part.set_color(C_ALT)
        law[2].set_color(C_W)
        notes = VGroup(
            T("$s$: the share of attention on token 1", size=22, color=C_ALT),
            T("$v$: the value weight", size=22, color=C_W),
        ).arrange(DOWN, buff=0.14, aligned_edge=LEFT).next_to(share, DOWN, buff=0.4,
                                                              aligned_edge=LEFT)
        gauge = lines(["the query $q_0$ and the key $k$ act only through $q_0k$:",
                       "$(q_0,\\ k)$ and $(c\\,q_0,\\ k/c)$ give the same function"], size=22,
                      color=C_DIM, edge=LEFT).next_to(notes, DOWN, buff=0.4, aligned_edge=LEFT)

        col = 3.6
        truth = VGroup(T("true weights:", size=24, color=C_DIM),
                       M("v=", size=30, color=C_W),
                       live_number(value.get_value, size=30, color=C_W),
                       M("q_0k=", size=30), live_number(alpha.get_value, size=30))
        truth.arrange(RIGHT, buff=0.14).move_to([col, 2.3, 0])

        def probe_card(y, title, formula, k):
            box = card(5.6, 1.15, color=C_S).move_to([col, y, 0])
            name = T(title, size=24, color=C_S).move_to(box.get_left() + RIGHT * 0.25 + UP * 0.25,
                                                        aligned_edge=LEFT)
            what = M(formula, size=28).move_to(box.get_left() + RIGHT * 0.25 + DOWN * 0.25,
                                               aligned_edge=LEFT)
            num = live_number(lambda: readings()[k], size=32, color=C_S)
            num.add_updater(lambda d: d.move_to(box.get_right() + LEFT * 0.3, aligned_edge=RIGHT))
            num.move_to(box.get_right() + LEFT * 0.3, aligned_edge=RIGHT)
            return VGroup(box, name, what, num)

        cards = [probe_card(1.05, "equal tokens $(1,\\ 1)$", r"y_1=v", 0),
                 probe_card(-0.35, "tokens $(1,\\ 0)$", r"y_2=v\,s(q_0k)", 1)]
        got = VGroup(T("recovered:", size=24, color=C_DIM),
                     M("v=y_1=", size=30, color=C_S),
                     live_number(lambda: pool_weights(*readings())[1], size=30, color=C_S))
        got.arrange(RIGHT, buff=0.14).move_to([col, -1.55, 0])
        got2 = VGroup(M(r"q_0k=\log\frac{y_2}{y_1-y_2}=", size=30, color=C_S),
                      live_number(lambda: pool_weights(*readings())[0], size=30, color=C_S))
        got2.arrange(RIGHT, buff=0.14).next_to(got, DOWN, buff=0.3)
        then = T("then Corollary 2 applies", size=22, color=C_OK).next_to(got2, DOWN, buff=0.3)

        with self.voice(
            "The last row deserves a closer look. Two tokens are pooled by a softmax: "
            "each gets a share of the attention, and the output is their weighted mix, "
            "times a value weight. The query and the key only ever act through their "
            "product, so no probe can separate them, and none needs to."
        ) as v:
            v.until("Two tokens are pooled")
            self.play(Write(law), run_time=1.4)
            v.until("each gets a share")
            self.play(Write(share), FadeIn(notes), run_time=1.3)
            v.until("The query and the key only")
            self.play(FadeIn(gauge, shift=UP * 0.1), run_time=0.8)

        with self.voice(
            "Two probes are enough for what does matter. Feed two equal tokens, and the "
            "shares cancel: the reading is the value weight itself. Feed a one and a "
            "zero, and the reading is the value weight times the share. Their ratio "
            "gives that product back through a logarithm, and the corollary does the "
            "rest."
        ) as v:
            self.play(FadeIn(truth), run_time=0.7)
            v.until("Feed two equal tokens")
            self.play(FadeIn(cards[0], shift=LEFT * 0.12), run_time=0.8)
            v.until("Feed a one and a zero")
            self.play(FadeIn(cards[1], shift=LEFT * 0.12), run_time=0.8)
            v.until("Their ratio gives")
            self.play(FadeIn(got), FadeIn(got2), run_time=0.8)
            self.play(alpha.animate.set_value(-1.2), value.animate.set_value(0.7), run_time=1.6)
            v.until("and the corollary does")
            self.play(FadeIn(then), alpha.animate.set_value(1.6),
                      value.animate.set_value(2.2), run_time=1.6)
        for mob in (truth, got, got2, *cards):
            for sub in mob.get_family():
                sub.clear_updaters()
        self.wait(0.4)
        self.leave(stay=True)
