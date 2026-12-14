"""Section 3: constructive weight synthesis.

Source: the section "Constructive Weight Synthesis: A Meta Universal Approximation
Theorem". The two-ray family, its two probes and the request; the spline lemma (the
interpolant of r^2 with mesh 1/m lies within 1/(4m^2) of it); the first theorem's bound
on the two rays, 5/(4m^2) with exact readings and eta + 5/(4m^2) when the second
reading is off by at most eta; the first corollary's order of choice; the second family
with its protected inputs (eta), its edit (2 eta + 1/(8m^2)) and its copy estimate
4 eta + 1/(8m^2), which holds when both readings are within eta and the first reading
is used as the request; and the subsection "Synthesis through a continuous weight map":
the second theorem's three hypotheses and the second corollary's units a tanh(bx) with
a, b > 0 (probes at 1 and 2) and a SiLU(bx), a GELU(bx) with ab != 0 (probes at 1, -1).

"Largest error found" is a maximum over a finite grid of subjects, requests and
inputs, so it is a lower estimate of the supremum that the bound controls.
"""
from paper1_kit import *

MESHES = (1, 2, 4, 8, 16)


def bound(m: int, eta: float = 0.0) -> float:
    return eta + 5 / (4 * m * m)


def square_gap(m: int) -> float:
    """Largest distance between the spline S_m and r^2 on [-1, 2], on a fine grid."""
    r = np.linspace(-1, 2, 96 * m + 1)
    return float(np.max(square_spline(m)(r) - r * r))


SMOOTH = (("sigmoid", lambda x: 1 / (1 + np.exp(-x))), ("tanh", np.tanh), ("GELU", gelu),
          ("SiLU", silu))
# The second corollary's units: name, activation, probe inputs, recovery formula, the
# heights its panel spans, and the weights it needs.
UNITS = (("tanh", np.tanh, (1.0, 2.0), tanh_weights, (-2.0, 2.0), r"needs $a>0$ and $b>0$"),
         ("SiLU", silu, (1.0, -1.0), silu_weights, (-0.7, 2.9), r"needs $ab\neq 0$"),
         ("GELU", gelu, (1.0, -1.0), gelu_weights, (-0.7, 2.9), r"needs $ab\neq 0$"))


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
    section = "3"

    def construct(self):
        self.enter_section(
            "Section three: constructive weight synthesis. Returning to our opening grid, "
            "we can actually close its bottom-right square, the one for neural networks: "
            "one fixed decoder takes two probe activations and writes working weights for "
            "a brand-new network, matching the target map within any tolerance you choose "
            "in advance.", after="2")
        self.family()
        self.bending()
        self.statement()
        self.in_action()
        self.order()
        self.second_family()
        self.other_activations()
        self.smooth_units()

    # ------------------------------------------------------------------ the family
    def family(self):
        self.beat("the first family: two rays")
        rays = Rays([-3.5, -1.0, 0], reach=3.3, rise=2.3)
        floor = rays.floor()
        u, v, q = ValueTracker(0.35), ValueTracker(0.6), 0.9
        fins = always_redraw(lambda: VGroup(rays.fin(2, 1 + v.get_value()),
                                            rays.fin(1, 1 + u.get_value())))
        d_labs = VGroup(
            T("direction 1", size=22, color=C_DIM).next_to(rays.p(1, 0.85), DOWN, buff=0.22),
            T("direction 2", size=22, color=C_DIM).next_to(rays.p(2, 1.0), DOWN, buff=0.22))
        names = VGroup(*[chip(name, size=30, pad=0.7, height=0.9)
                         for name in ("the two-ray family", "the bilinear family")])
        names.arrange(RIGHT, buff=0.7).move_to([0, 0.4, 0])

        sq = ParamSquare([4.2, 0.15, 0], side=2.8)
        sq_title = T("the family: one point per subject", size=24, color=C_DIM)
        sq_title.next_to(sq.box, UP, buff=0.3)
        sq_labs = VGroup(
            T("first coordinate", size=22, color=C_DIM).next_to(sq.box, DOWN, buff=0.2),
            T("second coordinate", size=22, color=C_DIM).rotate(PI / 2).next_to(
                sq.box, LEFT, buff=0.2))
        dot = always_redraw(lambda: Dot(sq.p(u.get_value(), v.get_value()), radius=0.1,
                                        color=WHITE).set_z_index(4))

        def probe_marks():
            out = VGroup()
            for ray, tr in ((1, u), (2, v)):
                tip = rays.tip(ray, 1 + tr.get_value())
                out.add(Line(rays.p(ray, 1), tip, color=C_S, stroke_width=4),
                        Dot(tip, radius=0.085, color=C_S),
                        DecimalNumber(tr.get_value(), num_decimal_places=2, font_size=26,
                                      color=C_S).next_to(tip, UR if ray == 1 else UL,
                                                         buff=0.1))
            here = sq.p(u.get_value(), v.get_value())
            out.add(DashedLine(here, sq.p(u.get_value(), 0), color=C_S, stroke_width=2),
                    DashedLine(here, sq.p(0, v.get_value()), color=C_S, stroke_width=2))
            return out

        marks = always_redraw(probe_marks)

        with self.voice(
            "To prove this capability with zero hand-waving and every constant explicit, "
            "we build the full construction on two clean model families. The first is the "
            "simplest non-linear building block: a single ReLU unit, watched along two "
            "input directions."
        ) as v_:
            v_.until("we build the full")
            self.play(LaggedStart(*[FadeIn(n, shift=UP * 0.12) for n in names],
                                  lag_ratio=0.5), run_time=1.2)
            v_.until("The first is")
            self.play(FadeOut(names), run_time=0.5)
            self.play(Create(floor), FadeIn(d_labs), run_time=1.1)
            self.play(FadeIn(fins), run_time=0.9)

        with self.voice(
            "Every model in this family corresponds to a point inside this square, and two "
            "probes placed at the ends of those two directions read off its two "
            "coordinates directly."
        ) as v_:
            self.play(FadeIn(sq.box), FadeIn(sq_title), FadeIn(sq_labs), FadeIn(dot),
                      run_time=0.9)
            for uu, vv in ((0.15, 0.9), (0.85, 0.25), (0.35, 0.6)):
                self.play(u.animate.set_value(uu), v.animate.set_value(vv), run_time=1.0)
            v_.until("and two probes placed")
            self.play(FadeIn(marks), run_time=0.8)
            self.play(u.animate.set_value(0.7), v.animate.set_value(0.4), run_time=1.1)
            self.play(u.animate.set_value(0.35), v.animate.set_value(0.6), run_time=1.1)

        goal_dot = Dot(sq.p(q, 0.6), radius=0.1, color=C_EDIT).set_z_index(4)
        move = Arrow(sq.p(0.35, 0.6), sq.p(q, 0.6), buff=0.14, color=C_EDIT, stroke_width=4,
                     tip_length=0.18)
        goal_fin = rays.fin(1, 1 + q, color=C_EDIT, opacity=0.1, dashed=True)
        wanted = T("requested", size=22, color=C_EDIT).next_to(rays.tip(1, 1 + q), UP,
                                                               buff=0.15)
        keep_fin = rays.fin(2, 1.6, color=C_OK)
        keep_lab = T("must not change", size=22, color=C_OK).next_to(rays.tip(2, 1.6), UP,
                                                                     buff=0.62)
        with self.voice(
            "Our goal is to move the first coordinate to a new target value, while leaving "
            "the model's behavior along the second direction completely untouched."
        ) as v_:
            v_.until("to move the first coordinate")
            self.play(GrowArrow(move), FadeIn(goal_dot), run_time=0.9)
            self.play(FadeIn(goal_fin), FadeIn(wanted), run_time=0.9)
            v_.until("while leaving")
            self.play(FadeIn(keep_fin), FadeIn(keep_lab), run_time=0.9)
        for m in (fins, dot, marks):
            m.clear_updaters()
        self.wipe()

    # ------------------------------------------------- what a ReLU network can do
    def bending(self):
        self.beat("the spline construction")
        ops = VGroup(*[chip(tex, size=56, pad=0.6, height=1.25, math=True)
                       for tex in (r"\times", r"\div")]).arrange(RIGHT, buff=0.45)
        ops.move_to([-4.65, 0.75, 0])
        ops_lab = T("what the exact weights use", size=24, color=C_DIM)
        ops_lab.next_to(ops, UP, buff=0.3)
        smooth = T("continuous in the probe readings", size=24, color=C_OK)
        smooth.next_to(ops, DOWN, buff=0.3)

        cards = activation_cards((-1.2, 0.75, 2.7, 4.65), 0.75)
        any_lab = T("by the classical theorem, any of these can approximate that map",
                    size=24, color=C_DIM).next_to(cards, UP, buff=0.3)

        hinge_box = card(2.3, 1.5, color=C_W, stroke=2.5).move_to([-0.9, -1.95, 0])
        hinge = mini_curve(relu, 1.7, 0.95, x_range=(-2, 2), y_range=(0, 2), color=C_W,
                           stroke=5).move_to(hinge_box)
        knee = Dot(hinge.get_bottom(), radius=0.08, color=C_W)
        hinge_name = T("ReLU", size=22, color=C_W).next_to(hinge_box, LEFT, buff=0.25)
        why = lines(["our choice: every error constant", "explicit and machine-checked"],
                    size=24, edge=LEFT).next_to(hinge_box, RIGHT, buff=0.4)
        with self.voice(
            "Exact weights that do this certainly exist, and the map from probe readings "
            "to those weights is continuous. So a decoder built from any standard "
            "activation, like sigmoid, hyperbolic tangent, GELU, or SiLU, can approximate "
            "that map, and a second theorem at the end of this section turns that into a "
            "guarantee. But to make every error constant explicit, we first build the "
            "decoder from ReLU units, which approximate multiplication and division by "
            "piecing together straight lines."
        ) as v:
            self.play(FadeIn(ops, shift=UP * 0.15), FadeIn(ops_lab), run_time=0.9)
            v.until("is continuous")
            self.play(FadeIn(smooth, shift=UP * 0.1), run_time=0.6)
            v.until("So a decoder built")
            self.play(FadeIn(any_lab), run_time=0.7)
            for cue, shape in zip(("like sigmoid", "hyperbolic tangent", "GELU", "or SiLU"),
                                  cards, strict=True):
                v.until(cue)
                self.play(FadeIn(shape, shift=UP * 0.1), run_time=0.4)
            v.until("But to make every error")
            self.play(*[part.animate.set_stroke(opacity=0.45) for shape in cards
                        for part in shape[:2]],
                      *[shape[2].animate.set_opacity(0.45) for shape in cards],
                      any_lab.animate.set_opacity(0.45), run_time=0.7)
            v.until("we first build the decoder")
            self.play(FadeIn(hinge_box), Create(hinge), FadeIn(knee), FadeIn(hinge_name),
                      FadeIn(why, shift=LEFT * 0.12), run_time=1.0)
            v.until("approximate multiplication")
            self.play(Indicate(ops, color=C_W, scale_factor=1.08), run_time=0.9)
            v.until("by piecing together")
            self.play(Indicate(VGroup(hinge, knee), color=WHITE, scale_factor=1.15),
                      run_time=0.9)
        self.wipe()

        ax = axes([-1, 2, 1], [0, 4, 1], 6.8, 4.3).move_to([-2.4, -0.2, 0])
        curve = ax.plot(lambda r: r * r, x_range=[-1, 2, 0.01], color=WHITE, stroke_width=4)
        curve_lab = T("squaring", size=24).next_to(ax.c2p(1.55, 1.55 ** 2), LEFT, buff=0.3)

        def chords(m):
            knots = -1 + np.arange(3 * m + 1) / m
            return polyline(ax, [(k, k * k) for k in knots], color=C_W, stroke_width=3.5)

        def gaps(m):
            return band(ax, lambda r: r * r, square_spline(m), -1, 2, C_BAD, 0.6, n=601)

        def readout(m):
            rows = VGroup(
                VGroup(T("straight pieces per unit", size=24, color=C_DIM),
                       M(str(m), size=40, color=C_W)),
                VGroup(T("largest gap", size=24, color=C_DIM),
                       M(f"{square_gap(m):.4f}", size=40, color=C_BAD)),
            )
            for r in rows:
                r.arrange(DOWN, buff=0.14)
            return rows.arrange(DOWN, buff=0.6).move_to([4.2, 0.2, 0])

        m = 1
        ch, gp, rd = chords(m), gaps(m), readout(m)
        with self.voice(
            "So the decoder approximates those smooth curves using m straight segments per "
            "unit. Take squaring, the core building block for multiplication: every time "
            "you double m, the approximation error drops by a factor of four."
        ) as v:
            self.play(Create(ax), Create(curve), FadeIn(curve_lab), run_time=1.2)
            v.until("using m straight")
            self.play(Create(ch), FadeIn(rd[0]), run_time=1.1)
            self.play(FadeIn(gp), FadeIn(rd[1]), run_time=0.8)
            v.until("every time you double")
            for m in (2, 4, 8):
                new_rd = readout(m)
                self.play(Transform(ch, chords(m)), Transform(gp, gaps(m)), FadeOut(rd),
                          FadeIn(new_rd), run_time=1.1)
                rd = new_rd
                self.wait(0.45)
        self.wait(0.3)
        self.wipe()

    # --------------------------------------------------------------- the statement
    def statement(self):
        self.beat("Theorem 1: meta universal approximation on two families")
        head = T("one fixed decoder", size=38).move_to(UP * 2.45)
        every = VGroup(*[chip(text, color=C_DIM, size=28, pad=0.6, height=0.8)
                         for text in ("every subject", "every request", "every input")])
        every.arrange(RIGHT, buff=0.5).move_to(UP * 1.3)
        gap = r"\bigl|\ \text{written network}-\text{target}\ \bigr|"
        exact = M(gap, r"\ \le\ ", r"\frac{5}{4m^{2}}", size=54).move_to(DOWN * 0.8)
        noisy = M(gap, r"\ \le\ ", r"1\cdot\eta", r"\ +\ ", r"\frac{5}{4m^{2}}",
                  size=54).move_to(DOWN * 0.8)
        exact[2].set_color(C_W)
        noisy[2].set_color(C_S)
        noisy[4].set_color(C_W)
        frames = [boxed(formula, buff=0.3) for formula in (exact, noisy)]
        cases = [T(text, size=26, color=C_S).next_to(frame, UP, buff=0.2)
                 for text, frame in (("with exact probe readings", frames[0]),
                                     (r"with probe readings off by at most $\eta$",
                                      frames[1]))]

        def mesh_note(term, frame, length):
            note = pointer("the decoder's own error: it shrinks to $0$ as $m$ grows", term,
                           DOWN, color=C_W, size=26, length=length)
            note[1].align_to(frame, RIGHT)
            return note

        # Two rows of notes under the noisy bound: the probe noise on the upper one.
        m_notes = [mesh_note(exact[2], frames[0], 0.75), mesh_note(noisy[4], frames[1], 1.25)]
        eta_note = pointer("probe noise: proven gain at most 1, no blow-up", noisy[2], DOWN,
                           color=C_S, size=26, length=0.95)
        eta_note[1].shift(LEFT * 1.9)

        with self.voice(
            "Putting those pieces together closes the bottom-right square of our opening "
            "grid. One fixed decoder stands where the maps out of the probes stood in the "
            "Yoneda square: for every subject, every request, and every input, the network "
            "it synthesizes stays within this explicit error bound of the target."
        ) as v:
            v.until("One fixed decoder stands")
            self.play(FadeIn(head, shift=UP * 0.15), run_time=0.7)
            v.until("for every subject")
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.12) for c in every],
                                  lag_ratio=0.5), run_time=2.4)
            v.until("stays within this explicit")
            self.play(Write(exact), run_time=1.6)
            self.play(Create(frames[0]), run_time=0.7)

        with self.voice(
            "Start with exact probe readings. Then the only error left is the decoder's "
            "own piecewise approximation, and we can shrink it as far as we want by "
            "choosing m."
        ) as v:
            self.play(FadeIn(cases[0], shift=UP * 0.1), run_time=0.7)
            v.until("the decoder's own piecewise")
            self.play(FadeIn(m_notes[0]), Indicate(exact[2], color=C_W, scale_factor=1.2),
                      run_time=1.0)

        with self.voice(
            "Now let the probe readings be noisy, off by at most eta. A decoder that "
            "divides and multiplies could, in principle, amplify that noise, so the "
            "theorem bounds exactly how far it travels: on this family, it reaches the "
            "output with a gain of at most one. The noise passes through, and is never "
            "amplified."
        ) as v:
            self.play(TransformMatchingTex(exact, noisy), Transform(frames[0], frames[1]),
                      Transform(cases[0], cases[1]), Transform(m_notes[0], m_notes[1]),
                      run_time=1.2)
            v.until("so the theorem bounds")
            self.play(FadeIn(eta_note), Indicate(noisy[2], color=C_S, scale_factor=1.3),
                      run_time=1.0)
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------------------ in action
    def in_action(self):
        rays = Rays([-3.75, -0.5, 0], reach=3.0, rise=2.1)
        floor = rays.floor()
        v, q = ValueTracker(0.5), ValueTracker(0.5)
        mesh = {"m": 1}

        def fins():
            a, b = ray_decoder(mesh["m"], v.get_value(), q.get_value())
            return VGroup(
                rays.fin(2, 1 + v.get_value(), color=C_OK, opacity=0.14),
                rays.fin(1, 1 + q.get_value(), color=C_EDIT, opacity=0.14),
                rays.fin(2, float(a * b), color=C_W, opacity=0.0, width=3),
                rays.fin(1, float(a), color=C_W, opacity=0.0, width=3))

        picture = always_redraw(fins)

        def key(color, text):
            mark = Line(ORIGIN, RIGHT * 0.45, color=color, stroke_width=5)
            return VGroup(mark, T(text, size=22, color=C_DIM)).arrange(RIGHT, buff=0.14)

        legend = VGroup(key(C_EDIT, "requested"), key(C_OK, "protected"),
                        key(C_W, "written by the decoder")).arrange(RIGHT, buff=0.45)
        legend.move_to([-3.45, -2.2, 0])
        knobs = VGroup(slider("subject", v, 0, 1, length=1.5, math=False),
                       slider("request", q, 0, 1, length=1.5, color=C_EDIT, math=False))
        knobs.arrange(RIGHT, buff=0.5).move_to([-2.85, -3.05, 0])

        col_l, col_r = 2.1, 6.3

        def table(m):
            pieces = M(str(m), size=36, color=C_W)
            limit = M(f"{bound(m):.4f}", size=36)
            for mob, y in ((pieces, 2.45), (limit, 1.05)):
                mob.move_to([col_r, y, 0], aligned_edge=RIGHT)
            return pieces, limit

        labels = VGroup(*[
            T(text, size=26, color=C_DIM).move_to([col_l, y, 0], aligned_edge=LEFT)
            for text, y in (("pieces per unit", 2.45), ("error right now", 1.75),
                            ("bound", 1.05))])
        pieces, limit = table(1)
        now = live_number(lambda: ray_error(mesh["m"], v.get_value(), q.get_value()),
                          places=4, size=36, color=C_BAD)
        now.add_updater(lambda d: d.move_to([col_r, 1.75, 0], aligned_edge=RIGHT))
        now.move_to([col_r, 1.75, 0], aligned_edge=RIGHT)

        path = ((1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.3, 0.75))
        with self.voice(
            "Here's the decoder in action at its very coarsest setting, just one straight "
            "segment per unit. Even as the subject and the request move across the whole "
            "range, the error never crosses the theoretical ceiling."
        ) as line:
            self.play(Create(floor), FadeIn(picture), FadeIn(legend), FadeIn(knobs),
                      run_time=1.1)
            self.play(FadeIn(labels), FadeIn(pieces), FadeIn(now), FadeIn(limit),
                      run_time=0.8)
            line.until("Even as the subject")
            for vv, qq in path:
                self.play(v.animate.set_value(vv), q.animate.set_value(qq), run_time=1.25)

        # A log scale drawn by hand: column k holds mesh MESHES[k], height is log10.
        ax = Axes(x_range=[0, 4.8, 1], y_range=[0, 3.8, 1], x_length=4.3, y_length=2.6,
                  tips=False, axis_config={"color": C_DIM, "stroke_width": 2,
                                           "include_numbers": False, "include_ticks": False})
        ax.move_to([4.25, -1.75, 0])

        def spot(k, value):
            return ax.c2p(k + 0.4, np.log10(value) + 3.2)

        decades = ((1.0, "1"), (0.1, "0.1"), (0.01, "0.01"), (0.001, "0.001"))
        rules = VGroup(*[Line(ax.c2p(0, np.log10(val) + 3.2), ax.c2p(4.8, np.log10(val) + 3.2),
                              color=GREY_E, stroke_width=1.5) for val, _ in decades])
        y_ticks = VGroup(*[M(text, size=20, color=C_DIM).next_to(spot(-0.4, val), LEFT,
                                                                 buff=0.12)
                           for val, text in decades])
        x_ticks = VGroup(*[M(str(m), size=20, color=C_DIM).next_to(ax.c2p(k + 0.4, 0), DOWN,
                                                                   buff=0.12)
                           for k, m in enumerate(MESHES)])
        x_name = T("pieces per unit", size=20, color=C_DIM).next_to(x_ticks, DOWN, buff=0.1)
        limit_line = VMobject(color=WHITE, stroke_width=3).set_points_as_corners(
            [spot(k, bound(m)) for k, m in enumerate(MESHES)])
        found = VGroup(*[Dot(spot(k, ray_worst_error(m)), radius=0.08, color=C_BAD)
                         for k, m in enumerate(MESHES)])
        chart_key = VGroup(key(WHITE, "bound"),
                           VGroup(Dot(radius=0.08, color=C_BAD),
                                  T("largest error found", size=22, color=C_DIM)).arrange(
                                      RIGHT, buff=0.14)).arrange(RIGHT, buff=0.4)
        chart_key.next_to(ax, UP, buff=0.12)
        with self.voice(
            "Now refine the decoder by increasing m, and both the actual error and the "
            "ceiling drop together, with the ceiling shrinking fourfold every time m "
            "doubles."
        ):
            self.play(Create(ax), FadeIn(rules), FadeIn(y_ticks), FadeIn(x_ticks), FadeIn(x_name),
                      FadeIn(chart_key), Create(limit_line), FadeIn(found[0], scale=2.0),
                      run_time=1.2)
            for k, m in enumerate(MESHES[1:4], start=1):
                new_pieces, new_limit = table(m)
                mesh["m"] = m
                self.play(Transform(pieces, new_pieces), Transform(limit, new_limit),
                          FadeIn(found[k], scale=2.0),
                          v.animate.set_value(path[k % 4][0]),
                          q.animate.set_value(path[k % 4][1]), run_time=1.3)
            self.play(FadeIn(found[4], scale=2.0), run_time=0.5)
        for mob in (picture, now, *knobs):
            for sub in mob.get_family():
                sub.clear_updaters()
        self.wipe()

    # --------------------------------------------------------------- order of choice
    def order(self):
        self.beat("Corollary 1: one mesh for every subject and request")
        cols = (-3.9, 0.0, 4.1)
        heads = VGroup(*[T(text, size=24, color=GREY_C).move_to([x, 2.35, 0])
                         for x, text in zip(cols, ("chosen first", "fixed next",
                                                   "arrives last"))])

        def row(y, items, tag):
            chips = VGroup(*[chip(text, color=color, size=28, pad=0.6, height=0.85,
                                  text_color=color).move_to([x, y, 0])
                             for x, (text, color) in zip(cols, items)])
            arrows = VGroup(*[flow_arrow(a.get_right(), b.get_left())
                              for a, b in itertools.pairwise(chips)])
            name = T(tag, size=24, color=C_DIM).move_to([-5.95, y, 0])
            return VGroup(chips, arrows, name)

        classic = row(1.25, (("accuracy", C_OK), ("weights", C_W), ("every input", WHITE)),
                      "classical")
        meta = row(-0.55, (("accuracy", C_OK), ("decoder", C_W),
                           ("every subject and request", WHITE)), "one level up")
        with self.voice(
            "Pay close attention to the order of choices here. You pick your target "
            "accuracy first, and that locks in one fixed decoder. Only afterward do the "
            "subject model and the request arrive. It's the exact same quantifier order as "
            "classical universal approximation, lifted up one level."
        ) as v:
            v.until("You pick your target")
            self.play(FadeIn(heads[0]), FadeIn(meta[0][0], shift=UP * 0.12), FadeIn(meta[2]),
                      run_time=0.8)
            v.until("and that locks in")
            self.play(FadeIn(heads[1]), GrowArrow(meta[1][0]),
                      FadeIn(meta[0][1], shift=UP * 0.12), run_time=0.8)
            v.until("Only afterward")
            self.play(FadeIn(heads[2]), GrowArrow(meta[1][1]),
                      FadeIn(meta[0][2], shift=UP * 0.12), run_time=0.8)
            v.until("It's the exact same")
            self.play(FadeIn(classic, shift=DOWN * 0.15), run_time=1.0)
        self.wait(0.3)
        self.wipe()

    # ---------------------------------------------------------------- second family
    def second_family(self):
        self.beat("the second family: a bilinear coefficient")
        side = 1.05
        entries = ("1", "v", "u", "u\\,v")
        cells = VGroup()
        for k, tex in enumerate(entries):
            i, j = divmod(k, 2)
            product = k == 3
            sq = Square(side_length=side, stroke_color=C_EDIT if product else C_DIM,
                        stroke_width=3 if product else 2, fill_color=PANEL, fill_opacity=1.0)
            sq.move_to([-4.3 + (j - 0.5) * side, 0.3 + (0.5 - i) * side, 0])
            cells.add(VGroup(sq, M(tex, size=36, color=C_EDIT if product else WHITE).move_to(sq)))
        cells_lab = T("a second family, built on a product", size=24, color=C_DIM)
        cells_lab.next_to(cells, UP, buff=0.3)
        rows = VGroup(
            VGroup(T("the edited behavior", size=30),
                   T(r"within $2\eta+\dfrac{1}{8m^{2}}$ of the target: noise gain 2",
                     size=26, color=C_DIM)),
            VGroup(T("inputs the edit should not touch", size=30, color=C_OK),
                   T(r"disturbed by at most $\eta$: noise gain 1", size=26, color=C_DIM)),
            VGroup(T("a copy: the request is the subject's own reading", size=30, color=C_W),
                   T(r"within $4\eta+\dfrac{1}{8m^{2}}$ of the subject: noise gain 4",
                     size=26, color=C_DIM)),
        )
        for r in rows:
            r.arrange(DOWN, buff=0.14, aligned_edge=LEFT)
        rows.arrange(DOWN, buff=0.55, aligned_edge=LEFT).move_to([2.3, 0.2, 0])
        with self.voice(
            "We prove the same style of uniform bound for a second family built around a "
            "product of two coordinates, and there we also get an explicit preservation "
            "guarantee: inputs that aren't supposed to change are disturbed by no more "
            "than the probe noise itself."
        ) as v:
            self.play(FadeIn(cells, shift=UP * 0.15), FadeIn(cells_lab), run_time=0.9)
            v.until("for a second family")
            self.play(FadeIn(rows[0], shift=LEFT * 0.15), run_time=0.8)
            v.until("and there we also get")
            self.play(FadeIn(rows[1], shift=LEFT * 0.15), run_time=0.8)
        with self.voice(
            "And notice a special case that falls out for free. Choose the identity as the "
            "target map, by handing the decoder the subject's own probe reading as the "
            "request, and the square closes right back onto the subject itself, cloning "
            "its behavior straight into the receiving network's weights. Even then, probe "
            "noise grows by a factor of four at most."
        ) as v:
            v.until("Choose the identity")
            self.play(FadeIn(rows[2], shift=LEFT * 0.15), run_time=0.8)
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------------ the second theorem
    def other_activations(self):
        self.beat("Theorem 2: activation-agnostic pullback synthesis")
        head = T("the same guarantee, beyond ReLU", size=36).move_to(UP * 2.55)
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
            T("Theorem 1, ReLU: weights and error rate in closed form", size=24, color=C_W),
            T("Theorem 2: a decoder exists", size=24)).arrange(RIGHT, buff=0.9)
        trade.move_to([0, -3.4, 0])

        with self.voice(
            "And none of this is tied to ReLU. A second theorem gives the same guarantee "
            "for other activations: one fixed decoder, within any tolerance you choose, "
            "for every subject and every request at once."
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
            "The trade-off: ReLU gave us the decoder's weights and its error rate in "
            "closed form, while this theorem, machine-checked like the first, guarantees "
            "that such a decoder exists."
        ) as v:
            self.play(FadeIn(trade[0], shift=UP * 0.1), run_time=0.8)
            v.until("while this theorem")
            self.play(FadeIn(trade[1], shift=UP * 0.1), run_time=0.8)
        self.wait(0.3)
        self.wipe()

    # ---------------------------------------------------------- the second corollary
    def smooth_units(self):
        self.beat("Corollary 2: two probes for three smooth receivers")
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
            "We also check it on three smooth units, each with two weights, an amplitude "
            "and a stretch, built on hyperbolic tangent, SiLU, and GELU. In every case, "
            "two probe activations recover both weights exactly, by a formula you can "
            "write down."
        ) as v:
            self.play(FadeIn(truth), run_time=0.8)
            for cue, (frame, _, _) in zip(("built on hyperbolic", "SiLU", "and GELU"), panels,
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
        self.leave()
