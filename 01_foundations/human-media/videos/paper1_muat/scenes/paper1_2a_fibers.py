"""Section 2.1: external probes and realization fibers.

Source: the subsection "External probes and realization fibers". A realization sends
weights to the function they compute, and two weight settings are identified when
their outputs agree at every input. The paper's example is the bias-free layer
V tanh(W x): flipping both signs keeps every output, the midpoint (0, 0) of the two
settings realizes the zero function, and positive rescaling fails because it would
need tanh(2) = 2 tanh(1). The appendix "Geometry, Stability and Endpoint Examples"
treats the other symmetries drawn in the comparison scene: for the sigmoid and
Gaussian linear units the change |act(a x) / a - act(x)| is at most
(4 / b) exp(-b x / 2) with b = min(a, 1), drawn here for a = 2, and replacing
(W_Q, W_K) by (W_Q M, W_K M^-T) keeps every attention logit.

Descent: a map on weights factors through behavior exactly when it is constant on the
fibers, so every readout and every target is defined on behavior. The restricted
Yoneda functor (the nerve of the probes) is faithful exactly when the probes jointly
separate parallel maps, and a decoder on the attained profiles with the right labels
exists uniquely if and only if equal profiles give equal labels. Cayley's regular
action is the predecessor the paper names.

The weight arrays, reading bars and network icons are schematic.
"""
from paper1_kit import *

FLIP = ((1.0, 1.0), (-1.0, -1.0))          # (W, V) and its sign flip
RESCALED = (2.0, 0.5)                      # the positive rescaling that fails


def reading_bars(heights=(0.3, 0.62, 0.48)) -> VGroup:
    """A probe profile, drawn as a few bars."""
    bars = VGroup(*[Rectangle(width=0.15, height=h, stroke_width=0, fill_color=C_S,
                              fill_opacity=0.9) for h in heights])
    return bars.arrange(RIGHT, buff=0.09, aligned_edge=DOWN)


class Main(NarratedScene):
    section = "2.1"

    def construct(self):
        self.enter_section(
            "Section two: what observations determine. Before a decoder can write "
            "anything, we need to know what it can learn about a network from the "
            "outside. The claim is that behavior, not weights, is the right thing to "
            "read, and that a finite set of probes pins behavior down to a resolution we "
            "can compute.", after="1")
        self.realization()
        self.others()
        self.quotient()
        self.nerve()
        self.descent()

    # ------------------------------------------------------- weights and the function
    def realization(self):
        self.beat("realization and its fibers")
        unit, center = 1.05, np.array([-4.3, -0.3, 0.0])

        def at(w, v):
            return center + unit * np.array([w, v, 0.0])

        frame = VGroup(Line(at(-1.7, 0), at(2.3, 0), color=GREY_D, stroke_width=2),
                       Line(at(0, -1.7), at(0, 1.7), color=GREY_D, stroke_width=2))
        w_lab = T("weight in, $W$", size=20, color=C_DIM).next_to(at(2.3, 0), DOWN, buff=0.14)
        w_lab.shift(LEFT * 0.75)
        v_lab = T("weight out, $V$", size=20, color=C_DIM).next_to(at(0, 1.7), UP, buff=0.1)
        plane_lab = T("weight space", size=26, color=C_W).move_to(center + DOWN * 2.45)

        ax = axes([-3, 3, 1], [-1.2, 1.2, 1], 5.2, 3.2, numbers=False).move_to([3.5, -0.3, 0])
        ax_lab = T(r"behavior: the function $x\mapsto V\tanh(Wx)$", size=24)
        ax_lab.next_to(ax, UP, buff=0.22)
        send = flow_arrow([-1.75, 0.55, 0], [0.75, 0.55, 0])
        send_lab = T("realization", size=22, color=C_DIM).next_to(send, UP, buff=0.08)

        def curve(w, v, color, stroke):
            return ax.plot(lambda x: tanh_layer(v, w, x), x_range=[-3, 3, 0.02], color=color,
                           stroke_width=stroke)

        def dot(w, v, color, text, side):
            mark = Dot(at(w, v), radius=0.1, color=color).set_z_index(4)
            return VGroup(mark, M(text, size=24, color=color).next_to(mark, side, buff=0.12))

        one = dot(*FLIP[0], WHITE, r"(1,\ 1)", UR)
        two = dot(*FLIP[1], C_ALT, r"(-1,\ -1)", DL)
        mid = dot(0.0, 0.0, C_BAD, r"(0,\ 0)", UL)
        far = dot(*RESCALED, C_EDIT, r"(2,\ \tfrac12)", UP)
        chord = DashedLine(at(*FLIP[0]), at(*FLIP[1]), color=C_DIM, stroke_width=2,
                           dash_length=0.08)
        c_one = curve(*FLIP[0], WHITE, 5)
        c_two = curve(*FLIP[1], C_ALT, 2.5)
        c_mid = curve(0.0, 0.0, C_BAD, 4)
        c_far = curve(*RESCALED, C_EDIT, 3.5)
        same = T("flip both signs: the same function", size=24, color=C_OK)
        zero = T("average the two: the zero function", size=24, color=C_BAD)
        VGroup(same, zero).arrange(DOWN, buff=0.16).next_to(ax, DOWN, buff=0.3)
        fiber = T("one fiber: all weights that compute this function", size=22, color=C_DIM)
        fiber.next_to(plane_lab, DOWN, buff=0.14).shift(RIGHT * 0.6)

        with self.voice(
            "A network's weights are coordinates, and the function it computes is the "
            "thing itself. The map from one to the other forgets a lot. Take a single "
            "hyperbolic tangent unit, with one weight going in and one coming out. Flip "
            "the sign of both, and every output stays exactly the same."
        ) as v:
            self.play(Create(frame), FadeIn(w_lab), FadeIn(v_lab), FadeIn(plane_lab),
                      run_time=1.0)
            v.until("and the function it computes")
            self.play(Create(ax), FadeIn(ax_lab), GrowArrow(send), FadeIn(send_lab),
                      run_time=1.0)
            v.until("Take a single hyperbolic")
            self.play(FadeIn(one, scale=1.5), Create(c_one), run_time=1.1)
            v.until("Flip the sign of both")
            self.play(FadeIn(two, scale=1.5), Create(c_two), run_time=1.1)
            self.play(FadeIn(same, shift=UP * 0.1), run_time=0.6)

        with self.voice(
            "All the weight settings that compute one function form a fiber, and a fiber "
            "is not a flat, friendly set. Average these two settings and you land on zero "
            "weights, which compute the zero function. The midpoint of two right answers "
            "has left the fiber."
        ) as v:
            v.until("form a fiber")
            self.play(FadeIn(fiber), Indicate(VGroup(one[0], two[0]), color=C_OK,
                                               scale_factor=1.4), run_time=1.0)
            v.until("Average these two")
            self.play(Create(chord), FadeIn(mid, scale=1.5), run_time=0.9)
            v.until("which compute the zero")
            self.play(Create(c_mid), FadeIn(zero, shift=UP * 0.1), run_time=1.0)

        half, whole = 0.5 * float(np.tanh(2.0)), float(np.tanh(1.0))
        numbers = T(rf"at $x=1$:\ \ $\tfrac12\tanh 2={half:.2f}$,\ \ $\tanh 1={whole:.2f}$",
                    size=24, color=C_EDIT).move_to(zero)
        with self.voice(
            "And unlike a ReLU unit, you cannot slide along the fiber by rescaling. Double "
            "the weight going in and halve the weight coming out, and you get a different "
            "function: that trade would need the hyperbolic tangent of two to be twice "
            "the hyperbolic tangent of one, and it isn't."
        ) as v:
            v.until("Double the weight going in")
            self.play(FadeIn(far, scale=1.5), Create(c_far), run_time=1.1)
            v.until("that trade would need")
            self.play(FadeOut(zero), FadeIn(numbers), run_time=0.7)
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------- the symmetry depends on the activation
    def others(self):
        self.beat("Appendix B: other symmetries")
        cy, width, height = -0.3, 3.25, 4.7
        xs = (-5.16, -1.72, 1.72, 5.16)
        pic_y = cy + 0.75

        def panel(x, title):
            box = card(width, height).move_to([x, cy, 0])
            return VGroup(box, T(title, size=28).move_to(box.get_top() + DOWN * 0.4))

        def notes(x, first, second, colors):
            top = lines(first, size=22, color=colors[0]).move_to([x, cy - 0.75, 0])
            low = lines(second, size=22, color=colors[1]).move_to([x, cy - 1.65, 0])
            return VGroup(top, low)

        def base(x):
            return Line([x - 1.3, pic_y, 0], [x + 1.3, pic_y, 0], color=GREY_D, stroke_width=2)

        head = T("which symmetries a network has depends on its activation", size=30)
        head.move_to([1.2, 2.85, 0])
        frames = VGroup(panel(xs[0], "tanh"), panel(xs[1], "ReLU"),
                        panel(xs[2], "GELU and SiLU"), panel(xs[3], "attention"))

        # tanh: the sign flip is exact, and the midpoint of the two settings is zero.
        def tanh_curve(v, w, color, stroke):
            return mini_curve(lambda x: tanh_layer(v, w, x), 2.6, 1.5, x_range=(-3, 3),
                              y_range=(-1.15, 1.15), color=color, stroke=stroke).move_to(
                                  [xs[0], pic_y, 0])

        tanh_one = tanh_curve(1.0, 1.0, WHITE, 5)
        tanh_two = tanh_curve(-1.0, -1.0, C_ALT, 2.5)
        tanh_mid = tanh_curve(0.0, 0.0, C_BAD, 4)
        tanh_notes = notes(xs[0], ["flip both signs:", "the same function"],
                           ["average the two:", "the zero function"], (C_OK, C_BAD))

        # ReLU: the rescaling is exact.
        relu_curve = VMobject(color=WHITE, stroke_width=5).set_points_as_corners(
            [[xs[1] - 1.3, pic_y - 0.55, 0], [xs[1], pic_y - 0.55, 0],
             [xs[1] + 1.1, pic_y + 0.55, 0]])
        relu_notes = notes(xs[1], ["scale in by $s$, out by $1/s$:", "the same function"],
                           ["raw weight size:", "unbounded"], (C_OK, C_BAD))

        # GELU and SiLU: the same rescaling changes the output, less and less.
        scale, reach, top = 2.0, 10.0, 0.25
        ax = axes([0, reach, 5], [0, top, top], 2.5, 1.5, numbers=False)
        ax.move_to([xs[2], pic_y, 0])
        grid = np.linspace(0, reach, 201)
        gaps = VGroup(
            polyline(ax, [(x, float(rescale_gap(silu, scale, x))) for x in grid], color=WHITE,
                     stroke_width=4),
            polyline(ax, [(x, float(rescale_gap(gelu, scale, x))) for x in grid], color=C_ALT,
                     stroke_width=4))
        tail = [x for x in grid if tail_envelope(scale, x) <= top]
        bound = DashedVMobject(polyline(ax, [(x, float(tail_envelope(scale, x))) for x in tail],
                                        color=C_DIM, stroke_width=2.5), num_dashes=14)
        bound_lab = T("bound", size=18, color=C_DIM).next_to(
            ax.c2p(tail[0], top), RIGHT, buff=0.3).shift(DOWN * 0.12)
        ax_lab = T("input to the unit", size=18, color=C_DIM).next_to(ax, DOWN, buff=0.08)
        gap_labs = VGroup(*[
            VGroup(Line(ORIGIN, RIGHT * 0.3, color=color, stroke_width=4),
                   T(name, size=18, color=color)).arrange(RIGHT, buff=0.1)
            for name, color in (("SiLU", WHITE), ("GELU", C_ALT))
        ]).arrange(RIGHT, buff=0.35).next_to(ax_lab, DOWN, buff=0.1)
        smooth_notes = notes(xs[2], ["the same rescaling:", "no longer exact"],
                             ["on large inputs the change", "dies off exponentially"],
                             (C_BAD, C_OK))
        smooth_notes[0].shift(DOWN * 0.2)
        smooth_notes[1].shift(DOWN * 0.1)

        # Attention: queries and keys change basis together.
        rng = np.random.default_rng(12)
        blocks = VGroup(*[weight_cells(rng.uniform(0.15, 0.95, 9), cols=3, side=0.26)
                          for _ in range(2)])
        blocks[0].move_to([xs[3] - 0.85, pic_y - 0.05, 0])
        blocks[1].move_to([xs[3] + 0.85, pic_y - 0.05, 0])
        block_labs = VGroup(T("queries", size=20, color=C_DIM).next_to(blocks[0], UP, buff=0.12),
                            T("keys", size=20, color=C_DIM).next_to(blocks[1], UP, buff=0.12))
        turn = VGroup(
            M("\\times\\,M", size=28, color=C_EDIT).next_to(blocks[0], DOWN, buff=0.14),
            M("\\times\\,M^{-\\top}", size=28, color=C_EDIT).next_to(blocks[1], DOWN, buff=0.1))
        attn_notes = notes(xs[3], ["change basis in both:", "every score unchanged"],
                           ["any invertible", "matrix $M$ works"], (C_OK, C_DIM))
        attn_notes.shift(DOWN * 0.12)

        with self.voice(
            "Every architecture has fibers of its own, and the paper's appendix works "
            "through the main cases. The hyperbolic tangent unit is the one we just saw."
        ) as v:
            self.play(FadeIn(head), LaggedStart(*[FadeIn(f[0]) for f in frames],
                                                 lag_ratio=0.2), run_time=1.2)
            v.until("The hyperbolic tangent unit")
            self.play(FadeIn(frames[0][1]), Create(base(xs[0])), Create(tanh_one),
                      Create(tanh_two), FadeIn(tanh_notes[0]), run_time=1.0)
            self.play(ReplacementTransform(tanh_one.copy(), tanh_mid), FadeIn(tanh_notes[1]),
                      run_time=0.9)

        with self.voice(
            "For ReLU units, rescaling the weights into and out of a unit is an exact "
            "symmetry. For smooth "
            "modern activations like GELU and SiLU, it isn't quite exact, though the "
            "discrepancy fades exponentially fast on large inputs. And inside attention "
            "layers, queries and keys can change basis together while every single "
            "attention score remains unchanged."
        ) as v:
            self.play(FadeIn(frames[1][1]), Create(base(xs[1]).shift(DOWN * 0.55)),
                      Create(relu_curve), FadeIn(relu_notes), run_time=1.0)
            v.until("For smooth modern")
            self.play(FadeIn(frames[2][1]), Create(ax), FadeIn(ax_lab), run_time=0.8)
            self.play(Create(gaps[0]), Create(gaps[1]), FadeIn(gap_labs),
                      FadeIn(smooth_notes[0]), run_time=1.4)
            v.until("though the discrepancy")
            self.play(Create(bound), FadeIn(bound_lab), FadeIn(smooth_notes[1]), run_time=1.0)
            v.until("And inside attention")
            self.play(FadeIn(frames[3][1]), FadeIn(blocks), FadeIn(block_labs), run_time=0.8)
            v.until("can change basis")
            self.play(FadeIn(turn, shift=UP * 0.1), FadeIn(attn_notes), run_time=0.9)
        self.wait(0.4)
        self.wipe()

    # ----------------------------------------------------------- what the paper does
    def quotient(self):
        self.beat("the behavioral quotient")
        cy = 0.25
        rng = np.random.default_rng(11)

        def frame(x, title):
            box = card(5.9, 3.9).move_to([x, cy, 0])
            return VGroup(box, T(title, size=30).move_to(box.get_top() + DOWN * 0.45))

        def bars_of(heights=(0.3, 0.62, 0.48)):
            grp = VGroup(*[Rectangle(width=0.15, height=h, stroke_width=0, fill_color=C_S,
                                     fill_opacity=0.9) for h in heights])
            return grp.arrange(RIGHT, buff=0.09, aligned_edge=DOWN)

        x1 = -3.3
        w_a = weight_cells(rng.uniform(0.15, 0.95, 9), cols=3, side=0.24)
        w_b = weight_cells(rng.uniform(0.15, 0.95, 9), cols=3, side=0.24, color=C_ALT)
        w_a.move_to([x1 - 1.2, cy + 0.45, 0])
        w_b.move_to([x1 + 1.2, cy + 0.45, 0])
        r_a = bars_of().move_to([x1 - 1.2, cy - 0.85, 0])
        r_b = bars_of().move_to([x1 + 1.2, cy - 0.85, 0])
        compare = VGroup(
            frame(x1, "to compare: use behavior"), w_a, w_b,
            M(r"\neq", size=40, color=C_DIM).move_to([x1, cy + 0.45, 0]), r_a, r_b,
            M("=", size=40, color=C_OK).move_to([x1, cy - 0.85, 0]),
            T("same readings for every equivalent array", size=22, color=C_DIM).move_to(
                [x1, cy - 1.6, 0]))

        x2 = 3.3
        stack = VGroup(*[weight_cells(rng.uniform(0.15, 0.95, 6), cols=3, side=0.22)
                         for _ in range(3)]).arrange(DOWN, buff=0.16)
        stack.move_to([x2 - 1.75, cy + 0.1, 0])
        for k in (0, 2):
            stack[k].set_opacity(0.3)
        pick = boxed(stack[1], color=C_EDIT, buff=0.1)
        band_pts = np.linspace(0, 1, 41)

        def spot(x, value):
            return np.array([x2 + 0.35 + 2.0 * x, cy - 0.45 + 1.1 * value, 0.0])

        def shape(x):
            return 0.2 + 0.6 * relu(x - 0.3)

        tube = Polygon(*[spot(x, shape(x) + 0.12) for x in band_pts],
                       *[spot(x, shape(x) - 0.12) for x in band_pts[::-1]],
                       stroke_width=0, fill_color=C_OK, fill_opacity=0.22)
        made = VMobject(color=C_W, stroke_width=4).set_points_as_corners(
            [spot(x, shape(x) + 0.03 * np.sin(9 * x)) for x in band_pts])
        write = VGroup(
            frame(x2, "to write: fix one, check the function"), stack, pick,
            flow_arrow(pick.get_right(), spot(0, 0.35) + LEFT * 0.1), tube, made,
            T("one representative, error measured on outputs", size=22,
              color=C_DIM).move_to([x2, cy - 1.6, 0]))

        with self.voice(
            "So the paper never compares weights. It compares behavior: two weight "
            "settings count as the same exactly when their outputs agree at every input. "
            "Anything we get by evaluating the network, a probe reading or a target, "
            "depends only on that class, so it is well defined on behavior. And when "
            "weights do have to be written, we pick one representative of the fiber and "
            "measure the error on the function, never on the array."
        ) as v:
            v.until("It compares behavior")
            self.play(FadeIn(compare, shift=UP * 0.15), run_time=0.9)
            v.until("And when weights do have")
            self.play(FadeIn(write, shift=UP * 0.15), run_time=0.9)
        self.wait(0.3)
        self.wipe()

    # --------------------------------------------------------- probes, after Yoneda
    def nerve(self):
        self.beat("the nerve of the probes")
        head = T("known by how it responds", size=36, color=C_S).move_to([0, 2.65, 0])
        notes = (("Cayley, 1854", "an element of a group,", "by how it acts"),
                 ("Yoneda, 1954", "any mathematical object,", "by all the maps into it"),
                 ("here", "a network,", "by finitely many probes"))
        cards = VGroup()
        for x, (who, what, how) in zip((-4.5, 0.0, 4.5), notes):
            box = card(3.9, 1.6, color=C_S if who == "here" else GREY_D).move_to([x, 1.2, 0])
            name = T(who, size=26).move_to(box.get_top() + DOWN * 0.36)
            body = lines([what, how], size=22).move_to(box.get_center() + DOWN * 0.26)
            cards.add(VGroup(box, name, body))

        with self.voice(
            "This is the Yoneda idea from our opening grid. Cayley saw its first case in "
            "1854: an element of a group is recovered from how it acts. Yoneda's lemma, a "
            "century later, says that any mathematical object is determined by all the "
            "maps into it. We only get finitely many."
        ) as v:
            self.play(FadeIn(head, shift=UP * 0.12), run_time=0.8)
            for cue, one in zip(("Cayley saw", "Yoneda's lemma", "We only get finitely"),
                                cards, strict=True):
                v.until(cue)
                self.play(FadeIn(one, shift=UP * 0.12), run_time=0.7)

        y = -1.15
        boxes = [chip(tex, color=color, size=30, pad=0.7, height=0.75, math=True,
                      text_color=ink).move_to([x, y, 0])
                 for tex, color, ink, x in (("P", C_S, C_S, -3.6), ("A", GREY_B, WHITE, 0.0),
                                            ("B", GREY_B, WHITE, 3.6))]
        probe = flow_arrow(boxes[0].get_right(), boxes[1].get_left(), color=C_S)
        probe_lab = VGroup(M("h", size=28, color=C_S), T("a probe", size=22, color=C_S))
        probe_lab.arrange(RIGHT, buff=0.15).next_to(probe, UP, buff=0.1)
        tops = [boxes[1].get_right() + UP * 0.12, boxes[2].get_left() + UP * 0.12]
        lows = [boxes[1].get_right() + DOWN * 0.12, boxes[2].get_left() + DOWN * 0.12]
        maps = VGroup(CurvedArrow(*tops, angle=-0.55, color=WHITE, stroke_width=3,
                                  tip_length=0.18),
                      CurvedArrow(*lows, angle=0.55, color=C_ALT, stroke_width=3,
                                  tip_length=0.18))
        map_labs = VGroup(M("g", size=28).next_to(maps[0], UP, buff=0.06),
                          M("g'", size=28, color=C_ALT).next_to(maps[1], DOWN, buff=0.06))
        rule = M(r"g\circ h=g'\circ h\ \ \text{for every probe }h", r"\quad\Longrightarrow\quad",
                 "g=g'", size=36).move_to([0, -2.95, 0])
        rule[2].set_color(C_OK)
        frame = boxed(rule, buff=0.22)
        with self.voice(
            "So the paper asks what survives when the probes are restricted. The answer "
            "is a clean criterion: a restricted family of probes still tells two maps "
            "apart exactly when the probes jointly separate them. If two maps agree "
            "after every probe, they are the same map."
        ) as v:
            v.until("a restricted family of probes")
            self.play(LaggedStart(*[FadeIn(b, scale=0.8) for b in boxes], lag_ratio=0.2),
                      GrowArrow(probe), FadeIn(probe_lab), run_time=1.2)
            v.until("still tells two maps")
            self.play(Create(maps[0]), Create(maps[1]), FadeIn(map_labs), run_time=1.0)
            v.until("If two maps agree")
            self.play(Write(rule), run_time=1.5)
            self.play(Create(frame), run_time=0.6)
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------- when a decoder can exist
    def descent(self):
        self.beat("descent: when a decoder exists")
        y = 0.55
        subjects = VGroup(*[
            VGroup(card(1.7, 1.3), net_icon(color=color).scale(0.6)).move_to([-5.2, y + dy, 0])
            for color, dy in ((WHITE, 1.05), (C_ALT, -1.05))])
        for one in subjects:
            one[1].move_to(one[0])
        sub_lab = T("two subjects", size=22, color=C_DIM).next_to(subjects, DOWN, buff=0.18)
        seen_box = card(1.7, 1.5, color=C_S).move_to([-1.9, y, 0])
        seen = VGroup(seen_box, reading_bars().move_to(seen_box.get_center() + UP * 0.15),
                      T("profile", size=20, color=C_S).move_to(seen_box.get_bottom() + UP * 0.24))
        dec_box = card(1.9, 1.4, color=WHITE, stroke=2.5).move_to([1.3, y, 0])
        dec = VGroup(dec_box, T("decoder", size=28).move_to(dec_box))
        label = chip("label", color=C_EDIT, size=28, pad=0.7, height=0.9, text_color=C_EDIT)
        label.move_to([4.6, y, 0])
        label_lab = T("for example, a target function", size=20, color=C_DIM)
        label_lab.next_to(label, DOWN, buff=0.18)
        reads = VGroup(*[flow_arrow(one[0].get_right(), seen_box.get_left(), color=C_S)
                         for one in subjects])
        a_in = flow_arrow(seen_box.get_right(), dec_box.get_left())
        a_out = flow_arrow(dec_box.get_right(), label.get_left())
        same = T("the same profile", size=22, color=C_S).next_to(seen_box, UP, buff=0.16)
        rule = T("a decoder with the right answers exists, and is unique, exactly when",
                 size=28).move_to([0, -2.1, 0])
        rule2 = T("equal profiles always carry equal labels", size=32, color=C_OK)
        rule2.next_to(rule, DOWN, buff=0.18)
        later = T("continuity and approximation by a network: section 3", size=22,
                  color=C_DIM).next_to(rule2, DOWN, buff=0.22)

        with self.voice(
            "That settles when a decoder can exist at all. A decoder reads a probe "
            "profile and returns a label, such as a target function. Two subjects with "
            "the same profile get the same answer, like it or not. So a decoder with the "
            "right answers exists, and is unique, exactly when equal profiles always carry "
            "equal labels. Whether it can also be continuous, and approximated by a "
            "network, is the business of section three."
        ) as v:
            v.until("A decoder reads")
            self.play(FadeIn(seen), GrowArrow(a_in), FadeIn(dec), run_time=0.9)
            self.play(GrowArrow(a_out), FadeIn(label), FadeIn(label_lab), run_time=0.8)
            v.until("Two subjects with")
            self.play(FadeIn(subjects), FadeIn(sub_lab), GrowArrow(reads[0]),
                      GrowArrow(reads[1]), FadeIn(same), run_time=1.0)
            v.until("So a decoder with")
            self.play(FadeIn(rule, shift=UP * 0.1), run_time=0.7)
            v.until("exactly when equal profiles")
            self.play(FadeIn(rule2, shift=UP * 0.1), run_time=0.7)
            v.until("Whether it can also")
            self.play(FadeIn(later), run_time=0.6)
        self.wait(0.4)
        self.leave(stay=True)
