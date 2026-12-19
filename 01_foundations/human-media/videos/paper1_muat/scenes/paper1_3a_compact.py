"""Section 3.1: a common panel and feature bank.

Source: the opening of the section "Synthesizing the Receiver" and the subsection "A
common panel and feature bank". Theorem 1 (meta universal approximation theorem for
compact families): for compact metric spaces of inputs and requests, a compact family
of continuous functions, a continuous target and a dictionary with dense span, every
tolerance has a finite panel, a finite bank and a continuous coefficient map, and
every uniformly dense matrix-decoder class contains one decoder whose realized
network is uniformly within the tolerance of the target. The proof uses a finite
spatial net (uniform continuity on the compact family), finite combinations from the
dictionary at finitely many centres, and a continuous blend of their coefficients.
Corollary 1 is the scalar case. The remarks after it compare with the operator
approximation of Chen and Chen and with DeepONet, where the source also enters
through point values, and note that the bank may grow with the accuracy and that a
prescribed panel is decided by the criterion of section 2.2.

The curves of the family, the target and the features are schematic.
"""
from paper1_kit import *

MEMBERS = ((1.0, 0.0, 0.0), (1.25, 0.7, 0.06), (0.8, 1.5, -0.05), (1.1, 2.3, 0.1),
           (0.9, 3.1, -0.08), (1.35, 4.0, 0.03), (0.7, 5.0, 0.0))
PANEL_X = (0.12, 0.37, 0.63, 0.88)


def member(k: int):
    """A schematic member of the family: a smooth curve on [0, 1]."""
    rate, phase, lift = MEMBERS[k]
    return lambda x: 0.5 + lift + 0.28 * np.sin(4.2 * rate * x + phase)


def wanted(x):
    """A schematic target for the first member."""
    return 0.5 + 0.3 * np.sin(4.2 * x + 0.9) * np.exp(-0.6 * x)


def feature(k: int, count: int = 5):
    """A schematic feature: a logistic step centred on the k-th of `count` sites."""
    centre = (k + 0.5) / count
    return lambda x: 1.0 / (1.0 + np.exp(-18.0 * (x - centre)))


def bundle(width: float, height: float, members=None, stroke: float = 2,
           opacity: float = 0.6) -> VGroup:
    members = range(len(MEMBERS)) if members is None else members
    return VGroup(*[mini_curve(member(k), width, height, stroke=stroke).set_stroke(
        opacity=opacity) for k in members])


class Main(NarratedScene):
    section = "3.1"

    def construct(self):
        self.enter_section(
            "Section three: synthesizing the receiver. Now we write weights. The claim: "
            "for a whole compact family of functions, one fixed decoder reads finitely "
            "many probe values and writes the weights of a receiving network that matches "
            "the requested target for every member of the family, within any tolerance "
            "chosen in advance. First the general theorem, then how to choose weights "
            "when the receiver is prescribed, and finally a construction explicit enough "
            "to count every unit.", after="2")
        self.cast()
        self.statement()
        self.why()
        self.context()

    # ------------------------------------------------------------- the ingredients
    def cast(self):
        self.beat("the setting: a compact family")
        cy = -0.4
        xs = (-4.65, 0.0, 4.65)

        def frame(x, title, foot):
            box = card(4.2, 3.7).move_to([x, cy, 0])
            head = T(title, size=26).move_to(box.get_top() + DOWN * 0.4)
            note = lines(foot, size=22).move_to(box.get_bottom() + UP * 0.55)
            return VGroup(box, head, note)

        family = VGroup(frame(xs[0], "a compact family of subjects",
                              ["every function the decoder", "may be shown"]),
                        bundle(3.3, 1.7).move_to([xs[0], cy + 0.25, 0]))
        one = mini_curve(member(0), 3.3, 1.7, stroke=3).move_to([xs[1], cy + 0.25, 0])
        goal = DashedVMobject(mini_curve(wanted, 3.3, 1.7, color=C_EDIT, stroke=4),
                              num_dashes=24).move_to([xs[1], cy + 0.25, 0])
        target = VGroup(frame(xs[1], "a continuous target",
                              ["depends continuously on", "the subject and the request"]),
                        one, goal)
        ask = chip("request $q$", color=C_EDIT, size=24, text_color=C_EDIT)
        ask.next_to(target[0][0], UP, buff=0.6)
        ask_arrow = flow_arrow(ask.get_bottom(), target[0][0].get_top(), color=C_EDIT)
        bank_curves = VGroup(*[mini_curve(feature(k), 3.3, 1.5, color=C_W, stroke=2.5)
                               for k in range(5)]).move_to([xs[2], cy + 0.25, 0])
        bank = VGroup(frame(xs[2], "a dictionary of features",
                            ["their combinations approximate", "any continuous function"]),
                      bank_curves)

        with self.voice(
            "The setting is as general as approximation theory allows. The subjects form "
            "a compact family of continuous functions: think of every function a decoder "
            "might be shown. Requests come from a compact set too, and the target depends "
            "continuously on both. On the receiving side there is a dictionary of "
            "features, rich enough that their combinations approximate any continuous "
            "function."
        ) as v:
            v.until("The subjects form")
            self.play(FadeIn(family, shift=UP * 0.12), run_time=0.9)
            v.until("Requests come from")
            self.play(FadeIn(target[0]), Create(one), FadeIn(ask), GrowArrow(ask_arrow),
                      run_time=1.0)
            v.until("and the target depends")
            self.play(Create(goal), run_time=0.9)
            v.until("On the receiving side")
            self.play(FadeIn(bank[0]), LaggedStart(*[Create(c) for c in bank_curves],
                                                   lag_ratio=0.2), run_time=1.4)
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------------------ Theorem 1
    def statement(self):
        self.beat("Theorem 1: compact families")
        y = 1.0
        xs = (-5.6, -3.05, -0.35, 2.25, 5.25)
        subj_box = card(1.9, 1.3).move_to([xs[0], y, 0])
        subj = VGroup(subj_box, mini_curve(member(0), 1.5, 0.8, stroke=3).shift(
            subj_box.get_center()))
        marks = VGroup(*[Dot(subj_box.get_center() + np.array(
            [1.5 * (x - 0.5), 0.8 * (float(member(0)(x)) - 0.5), 0.0]), radius=0.055,
            color=C_S).set_z_index(3) for x in PANEL_X])
        read_box = card(1.5, 1.3, color=C_S).move_to([xs[1], y, 0])
        bars = VGroup(*[Rectangle(width=0.14, height=0.9 * float(member(0)(x)), stroke_width=0,
                                  fill_color=C_S, fill_opacity=0.9) for x in PANEL_X])
        bars.arrange(RIGHT, buff=0.09, aligned_edge=DOWN).move_to(read_box)
        dec_box = card(1.9, 1.3, color=WHITE, stroke=2.5).move_to([xs[2], y, 0])
        dec = VGroup(dec_box, T("decoder $H$", size=26).move_to(dec_box))
        rng = np.random.default_rng(3)
        cells = weight_cells(rng.uniform(0.15, 0.95, 12), cols=4, side=0.26).move_to([xs[3], y, 0])
        recv_box = card(2.7, 1.3, color=C_W, stroke=2.5).move_to([xs[4], y, 0])
        recv = VGroup(recv_box, M(r"\sum_{k=1}^{M}W_{ik}\,b_k(x)", size=26).move_to(recv_box))
        ask = chip("request $q$", color=C_EDIT, size=22, height=0.55, text_color=C_EDIT)
        ask.move_to([xs[2], y + 1.45, 0])
        a_ask = flow_arrow(ask.get_bottom(), dec_box.get_top(), color=C_EDIT)
        names = VGroup(*[
            T(text, size=20, color=color).move_to([x, y - 0.95, 0])
            for x, text, color in zip(xs, ("subject $f$", "values at the panel",
                                           "one fixed network", "weights $W$",
                                           "receiving network"),
                                      (C_DIM, C_S, C_DIM, C_W, C_W))])
        arrows = VGroup(flow_arrow(subj_box.get_right(), read_box.get_left(), color=C_S),
                        flow_arrow(read_box.get_right(), dec_box.get_left()),
                        flow_arrow(dec_box.get_right(), cells.get_left()),
                        flow_arrow(cells.get_right(), recv_box.get_left()))
        finite = VGroup(*[chip(text, color=color, size=26, pad=0.55, height=0.75)
                          for text, color in (("a finite panel $P$", C_S),
                                              ("a finite bank $b_1,\\dots,b_M$", C_W),
                                              ("one decoder $H$", WHITE))])
        finite.arrange(RIGHT, buff=0.6).move_to([0, -0.85, 0])
        bound = M(r"\sup_{f,\,q}\ \bigl\|\,R_*\bigl(H(S_Pf,\,q)\bigr)-T(f,q)\,\bigr\|_\infty",
                  r"\ <\ ", r"\varepsilon", size=42).move_to([0, -2.15, 0])
        bound[2].set_color(C_OK)
        frame = boxed(bound, buff=0.24)
        every = T("for every subject, every request, every input and every output coordinate",
                  size=22, color=C_DIM).next_to(frame, DOWN, buff=0.2)
        dense = T("any universal approximator can serve as the decoder", size=22, color=C_OK)
        dense.next_to(every, DOWN, buff=0.14)

        with self.voice(
            "Theorem one, the meta universal approximation theorem for compact families. "
            "For every tolerance epsilon there are a finite panel of probe points and a "
            "finite bank of features, such that a single decoder reads the probe values "
            "and the request, and writes the matrix of weights on that bank."
        ) as v:
            v.until("a finite panel of probe points")
            self.play(FadeIn(finite[0], shift=UP * 0.12), FadeIn(subj), FadeIn(names[0]),
                      FadeIn(marks, scale=2.0), run_time=0.9)
            v.until("finite bank of features")
            self.play(FadeIn(finite[1], shift=UP * 0.12), FadeIn(recv), FadeIn(names[4]),
                      run_time=0.9)
            v.until("such that a single decoder")
            self.play(FadeIn(finite[2], shift=UP * 0.12), GrowArrow(arrows[0]),
                      FadeIn(read_box), FadeIn(bars), FadeIn(names[1]), GrowArrow(arrows[1]),
                      FadeIn(dec), FadeIn(names[2]), run_time=1.1)
            v.until("and the request")
            self.play(FadeIn(ask, shift=DOWN * 0.15), GrowArrow(a_ask), run_time=0.6)
            v.until("writes the matrix")
            self.play(GrowArrow(arrows[2]), FadeIn(cells, scale=0.7), FadeIn(names[3]),
                      GrowArrow(arrows[3]), run_time=1.0)

        with self.voice(
            "The network built from those weights stays within epsilon of the target, for "
            "every subject in the family, every request and every input, all at once. And "
            "the decoder can be any architecture that is a universal approximator: the "
            "theorem only uses that its class is dense."
        ) as v:
            v.until("stays within epsilon")
            self.play(Write(bound), run_time=1.6)
            self.play(Create(frame), run_time=0.6)
            v.until("for every subject in the family")
            self.play(FadeIn(every), run_time=0.7)
            v.until("And the decoder can be any")
            self.play(FadeIn(dense), run_time=0.7)
        self.wait(0.4)
        self.wipe()

    # --------------------------------------------------------- why the theorem holds
    def why(self):
        self.beat("why: compactness, density, continuity")
        cy = -0.1
        xs = (-4.65, 0.0, 4.65)

        def frame(k, title, foot):
            box = card(4.25, 4.3).move_to([xs[k], cy, 0])
            head = T(f"{k + 1}\\ \\ $\\cdot$\\ \\ {title}", size=28).move_to(
                box.get_top() + DOWN * 0.42)
            note = lines(foot, size=22, color=C_OK).move_to(box.get_bottom() + UP * 0.6)
            return VGroup(box, head, note)

        frames = [frame(0, "compactness",
                        ["a finite panel is enough:", "close readings, close targets"]),
                  frame(1, "density", ["a finite bank is enough", "for each target"]),
                  frame(2, "continuity",
                        ["blend the coefficients,", "then approximate the blend"])]
        mid = cy + 0.35

        few = bundle(3.2, 1.7, members=(0, 2, 5), stroke=2.5, opacity=0.9)
        few.move_to([xs[0], mid, 0])
        stems = VGroup()
        for x in PANEL_X:
            px = xs[0] + 3.2 * (x - 0.5)
            stems.add(DashedLine([px, mid - 1.0, 0], [px, mid + 1.0, 0], color=C_S,
                                 stroke_width=2, dash_length=0.06))

        goal = mini_curve(wanted, 3.2, 1.7, color=C_EDIT, stroke=4).move_to([xs[1], mid, 0])
        made = mini_curve(lambda x: wanted(x) + 0.025 * np.sin(31 * x), 3.2, 1.7, color=C_W,
                          stroke=2.5).move_to([xs[1], mid, 0])

        def tent(centre):
            return lambda x: max(0.0, 1.0 - abs(x - centre) / 0.3)

        tents = VGroup(*[mini_curve(tent(c), 3.2, 1.2, color=C_S, stroke=3)
                         for c in (0.2, 0.5, 0.8)]).move_to([xs[2], mid + 0.2, 0])
        tent_lab = T("weights near each reading", size=20, color=C_DIM).next_to(
            tents, DOWN, buff=0.14)

        with self.voice(
            "Why is it true? Three moves. Compactness means the family cannot wiggle "
            "arbitrarily, so a fine enough finite panel tells its members apart as well "
            "as we need: subjects with close readings have close targets. Density means "
            "each target is matched by finitely many features. And because everything "
            "varies continuously, the coefficients blend into one continuous map from "
            "readings to weights, which a universal approximator can match as closely as "
            "we like."
        ) as v:
            v.until("Compactness means")
            self.play(FadeIn(frames[0][:2]), Create(few), run_time=1.0)
            v.until("a fine enough finite panel")
            self.play(LaggedStart(*[Create(s) for s in stems], lag_ratio=0.2),
                      FadeIn(frames[0][2]), run_time=1.0)
            v.until("Density means")
            self.play(FadeIn(frames[1][:2]), Create(goal), run_time=0.9)
            self.play(Create(made), FadeIn(frames[1][2]), run_time=1.0)
            v.until("And because everything")
            self.play(FadeIn(frames[2][:2]), LaggedStart(*[Create(t) for t in tents],
                                                         lag_ratio=0.3), FadeIn(tent_lab),
                      run_time=1.1)
            v.until("which a universal approximator")
            self.play(FadeIn(frames[2][2]), run_time=0.7)
        self.wait(0.3)
        self.wipe()

    # ---------------------------------------------------------- where the theorem sits
    def context(self):
        self.beat("remarks, and Corollary 1")
        cy = 0.75

        def side(x, title, flow, color):
            box = card(6.1, 2.6, color=color).move_to([x, cy, 0])
            head = T(title, size=26, color=color).move_to(box.get_top() + DOWN * 0.4)
            steps = VGroup(*[chip(text, color=ink, size=22, pad=0.4, height=0.6, text_color=ink)
                             for text, ink in flow]).arrange(RIGHT, buff=0.55)
            steps.move_to(box.get_center() + DOWN * 0.3)
            arrow = flow_arrow(steps[0].get_right(), steps[1].get_left())
            return VGroup(box, head, steps, arrow)

        left = side(-3.3, "operator networks: Chen and Chen, DeepONet",
                    (("values at points", C_S), ("values of the output", WHITE)), GREY_B)
        right = side(3.3, "this theorem",
                     (("values at points", C_S), ("weights of a receiver", C_W)), C_W)
        notes = VGroup(
            T("the bank may grow as the tolerance shrinks, and with the output dimension",
              size=24),
            T("with a prescribed panel, the criterion of section 2.2 decides what is attainable",
              size=24),
            T("Corollary 1: for scalar outputs, one coefficient vector", size=24, color=C_DIM),
        ).arrange(DOWN, buff=0.28).move_to([0, -2.2, 0])

        with self.voice(
            "This sits next to a classical line of work. Operator networks, from Chen and "
            "Chen to DeepONet, also read a function through its values at points. The "
            "difference is the output: here the decoder emits the weights of a receiving "
            "network. Two caveats keep it honest. The bank of features may have to grow "
            "as the tolerance shrinks. And if the panel is prescribed, the criterion from "
            "section two decides what is attainable."
        ) as v:
            v.until("Operator networks")
            self.play(FadeIn(left, shift=UP * 0.12), run_time=0.9)
            v.until("The difference is the output")
            self.play(FadeIn(right, shift=UP * 0.12), run_time=0.9)
            v.until("The bank of features may")
            self.play(FadeIn(notes[0], shift=UP * 0.1), run_time=0.7)
            v.until("And if the panel is prescribed")
            self.play(FadeIn(notes[1], shift=UP * 0.1), FadeIn(notes[2]), run_time=0.8)
        self.wait(0.4)
        self.leave(stay=True)
