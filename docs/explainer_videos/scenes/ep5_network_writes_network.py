"""Episode 5 - A network that writes networks.

Lean sources (MuatSynthesis):
  relu_spline_circuit_accuracy, muat_dual_witness_synthesis,
  discrete_quantized_target_floor, witness2_width_one_capacity_floor,
  muat_boundary_taxonomy
"""
from common import *


def box(label: str, color=WHITE, width: float = 2.7, height: float = 0.95, size: float = 24):
    r = RoundedRectangle(width=width, height=height, corner_radius=0.12, stroke_color=color,
                         stroke_width=2.5, fill_color="#141a22", fill_opacity=1)
    t = T(label, size=size, color=color).move_to(r)
    return VGroup(r, t)


def pipeline():
    boxes = VGroup(
        box("source network", C_W), box("signature $(u,v)$", C_S),
        box("new coordinates $(q,v)$", C_EDIT, width=3.3), box("new weights $w'$", C_W),
    ).arrange(RIGHT, buff=1.0)
    names = ["probe", "edit", "decode"]
    arrows, labels = VGroup(), VGroup()
    for i, n in enumerate(names):
        a = Arrow(boxes[i].get_right(), boxes[i + 1].get_left(), buff=0.08, color=C_DIM,
                  stroke_width=3, tip_length=0.18)
        arrows.add(a)
        labels.add(T(n, size=22, color=C_DIM).next_to(a, UP, buff=0.08))
    return VGroup(boxes, arrows, labels)


class Main(NarratedScene):
    def construct(self):
        self.intro()
        self.the_problem()
        self.square_spline()
        self.multiply()
        self.theorem()
        self.limits()
        self.outro()

    def intro(self):
        with self.voice(
            "Over four episodes we collected the pieces. Read a network's behavior with "
            "probes. Edit it in behavior coordinates. Decode the result back into "
            "weights. Now we close the loop, and ask one last question: can the decoder "
            "itself be an ordinary network?"
        ):
            self.title_card(5, "A network that writes networks",
                            "probe, edit, decode: the whole loop, with error bars")
        self.wipe()

    # ------------------------------------------------------------ the problem
    def the_problem(self):
        pipe = pipeline().scale(0.9).to_edge(UP, buff=0.5)
        need = T("What the decoder has to compute", size=30, color=C_DIM)
        need.next_to(pipe, DOWN, buff=0.7)
        f1 = M(r"w'=\Bigl(1+q,\ \ ", r"\frac{1+v}{1+q}", r"\Bigr)", size=42)
        f2 = M(r"\bigl(1,\ v,\ q,\ \ ", r"q\cdot v", r"\ \,,\ \pm 1\bigr)", size=42)
        t1 = T("two-ray family", size=24, color=C_DIM)
        t2 = T("interacting family", size=24, color=C_DIM)
        g1 = VGroup(t1, f1).arrange(DOWN, buff=0.25)
        g2 = VGroup(t2, f2).arrange(DOWN, buff=0.25)
        VGroup(g1, g2).arrange(RIGHT, buff=1.5, aligned_edge=UP).next_to(need, DOWN, buff=0.5)
        b1 = SurroundingRectangle(f1[1], color=C_BAD, buff=0.1, stroke_width=3)
        b2 = SurroundingRectangle(f2[1], color=C_BAD, buff=0.08, stroke_width=3)
        l1 = T("a division", size=24, color=C_BAD).next_to(b1, DOWN, buff=0.15)
        l2 = T("a product", size=24, color=C_BAD).next_to(b2, DOWN, buff=0.15)
        note = T("A ReLU network can only build piecewise-linear functions.", size=30)
        note.to_edge(DOWN, buff=0.9)

        with self.voice(
            "Here is the loop. Probe the source network, edit its coordinates, decode "
            "new weights."
        ) as v:
            self.play(LaggedStart(*[FadeIn(VGroup(pipe[0][i])) for i in range(4)],
                                  lag_ratio=0.35),
                      LaggedStart(*[GrowArrow(a) for a in pipe[1]], lag_ratio=0.35),
                      FadeIn(pipe[2]), run_time=2.6)

        with self.voice(
            "For the two-ray network, the decoder has to divide. For the interacting "
            "family, it has to multiply two coordinates together."
        ) as v:
            self.play(FadeIn(need), FadeIn(g1), run_time=1.0)
            self.play(Create(b1), FadeIn(l1), run_time=0.7)
            v.until(0.5)
            self.play(FadeIn(g2), run_time=0.8)
            self.play(Create(b2), FadeIn(l2), run_time=0.7)

        with self.voice(
            "But a ReLU network can only build piecewise-linear functions. It cannot "
            "multiply or divide exactly. So it has to approximate, and we need to know "
            "exactly how well."
        ):
            self.play(Write(note), run_time=1.8)
        self.wipe()

    # ---------------------------------------------------------- square spline
    def square_spline(self):
        head = T("Step 1: squaring, with straight lines", size=32).to_edge(UP, buff=0.35)
        ax = axes([-1, 2, 1], [0, 4, 1], 6.6, 4.3).move_to(LEFT * 2.9 + DOWN * 0.55)
        sl = M("s", size=30).next_to(ax.x_axis.get_end(), RIGHT, buff=0.12)
        par = ax.plot(lambda s: s * s, x_range=[-1, 2], color=C_W, stroke_width=4)
        pl = M("s^2", size=32, color=C_W).next_to(ax.c2p(2, 4), LEFT, buff=0.25)

        def interp(m, **style):
            ks = [-1 + k / m for k in range(3 * m + 1)]
            kw = {"color": C_S, "stroke_width": 4}
            kw.update(style)
            return polyline(ax, [(k, k * k) for k in ks], **kw)

        def gap(m):
            ks = [-1 + k / m for k in range(3 * m + 1)]
            S = np.linspace(2, -1, 121)
            pts = [ax.c2p(k, k * k) for k in ks] + [ax.c2p(s, s * s) for s in S]
            return Polygon(*pts, stroke_width=0, fill_color=C_BAD, fill_opacity=0.55)

        def knots(m):
            return VGroup(*[Dot(ax.c2p(-1 + k / m, (-1 + k / m) ** 2), radius=0.07,
                                color=C_S).set_z_index(5) for k in range(3 * m + 1)])

        rows = VGroup()
        for m, relus, g in [(1, 2, "0.25"), (2, 5, "0.0625"), (4, 11, "0.0156")]:
            rows.add(VGroup(M(f"m={m}", size=34, color=C_S),
                            T(f"{relus} ReLUs", size=28),
                            M(rf"\text{{gap}}\le {g}", size=32, color=C_BAD))
                     .arrange(RIGHT, buff=0.45))
        rows.arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to(RIGHT * 3.9 + UP * 0.85)
        thm = M(r"0\ \le\ \widehat{\mathrm{sq}}_m(s)-s^{2}\ \le\ \frac{1}{4m^{2}}", size=38)
        thm.move_to(RIGHT * 3.9 + DOWN * 1.75)
        tag = lean_tag("relu_spline_circuit_accuracy")

        line, shade, kd = interp(1), gap(1), knots(1)
        with self.voice(
            "Start with squaring. Place m evenly spaced knots per unit, and connect the "
            "dots with straight lines. Each bend costs one ReLU."
        ) as v:
            self.play(FadeIn(head), Create(ax), FadeIn(sl), run_time=0.9)
            self.play(Create(par), FadeIn(pl), run_time=1.0)
            v.until(0.4)
            self.play(LaggedStart(*[FadeIn(d, scale=2) for d in kd], lag_ratio=0.2),
                      run_time=0.9)
            self.play(Create(line), run_time=1.2)
            self.play(FadeIn(rows[0]), run_time=0.5)

        with self.voice(
            "The broken line always sits on or above the parabola. And the gap between "
            "them is never more than one over four m squared."
        ) as v:
            shade.set_z_index(-1)
            self.play(FadeIn(shade), run_time=0.8)
            v.until(0.45)
            self.play(Write(thm), FadeIn(tag), run_time=1.6)

        with self.voice("Double the knots, and the error drops by a factor of four."):
            self.play(Transform(line, interp(2)), Transform(shade, gap(2).set_z_index(-1)),
                      Transform(kd, knots(2)), FadeIn(rows[1]), run_time=1.6)
            self.play(Transform(line, interp(4)), Transform(shade, gap(4).set_z_index(-1)),
                      Transform(kd, knots(4)), FadeIn(rows[2]), run_time=1.6)
        self.wipe()

    # --------------------------------------------------------------- multiply
    def multiply(self):
        head = T("Step 2: products and reciprocals, from squares", size=32)
        head.to_edge(UP, buff=0.35)
        x, y = 2.3, 0.95
        S = x + y
        o = LEFT * 5.6 + DOWN * 2.3

        def rect(x0, y0, x1, y1, col, op):
            return Polygon(o + [x0, y0, 0], o + [x1, y0, 0], o + [x1, y1, 0], o + [x0, y1, 0],
                           stroke_color=WHITE, stroke_width=2, fill_color=col, fill_opacity=op)

        big = rect(0, 0, S, S, C_W, 0.0)
        rs = VGroup(rect(0, 0, x, y, TEAL_C, 0.55), rect(x, 0, S, x, TEAL_C, 0.55),
                    rect(y, x, S, S, TEAL_C, 0.55), rect(0, y, y, S, TEAL_C, 0.55))
        mid = rect(y, y, x, x, GREY, 0.35)
        ml = M("(x-y)^2", size=24).move_to(mid)
        rl = VGroup(*[M("xy", size=26).move_to(r) for r in rs])
        bx = Brace(Line(o, o + [x, 0, 0]), DOWN, buff=0.08)
        by = Brace(Line(o + [x, 0, 0], o + [S, 0, 0]), DOWN, buff=0.08)
        bxl = M("x", size=28).next_to(bx, DOWN, buff=0.08)
        byl = M("y", size=28).next_to(by, DOWN, buff=0.08)
        side = M("(x+y)^2", size=28).next_to(big, UP, buff=0.15)

        ident = M(r"x\,y\ =\ \tfrac14\Bigl((x+y)^{2}-(x-y)^{2}\Bigr)", size=40)
        ident.move_to(RIGHT * 2.6 + UP * 1.6)
        idn = T("two squarings give one product", size=26, color=C_DIM)
        idn.next_to(ident, DOWN, buff=0.25)
        rec = M(r"0\ \le\ \widehat{\mathrm{recip}}_m(a)-\frac1a\ \le\ \frac{1}{4m^{2}}"
                r"\qquad (1\le a\le 2)", size=32).move_to(RIGHT * 2.6 + DOWN * 1.1)
        recn = T("the same trick, with its own knots", size=26, color=C_DIM)
        recn.next_to(rec, DOWN, buff=0.25)
        tag = lean_tag("relu_spline_circuit_accuracy")

        with self.voice(
            "Multiplication now comes almost for free, from an old identity. A square "
            "with side x plus y, minus a square with side x minus y, leaves exactly four "
            "rectangles of area x times y."
        ) as v:
            self.play(FadeIn(head), Create(big), FadeIn(side), FadeIn(bx), FadeIn(by),
                      FadeIn(bxl), FadeIn(byl), run_time=1.4)
            v.until(0.45)
            self.play(FadeIn(mid), FadeIn(ml), run_time=0.8)
            v.until(0.7)
            self.play(LaggedStart(*[FadeIn(r) for r in rs], lag_ratio=0.25), FadeIn(rl),
                      run_time=1.6)

        with self.voice(
            "So two squarings give one product. And division is handled by the same "
            "trick. The reciprocal gets its own set of knots, and the same error bound."
        ) as v:
            self.play(Write(ident), FadeIn(idn), run_time=1.6)
            v.until(0.45)
            self.play(Write(rec), FadeIn(recn), FadeIn(tag), run_time=1.8)
        self.wipe()

    # ---------------------------------------------------------------- theorem
    def theorem(self):
        pipe = pipeline().scale(0.82).to_edge(UP, buff=0.35)
        notes = VGroup(
            T(r"noise $\le\eta$", size=24, color=C_BAD).next_to(pipe[1][0], DOWN, buff=0.6),
            T("request $q$", size=24, color=C_EDIT).next_to(pipe[1][1], DOWN, buff=0.6),
            T("ReLU, $m$ knots", size=24, color=C_S).next_to(pipe[1][2], DOWN, buff=0.6),
        )
        ex_tex = [r"w=(1,\,2)", r"(u,v)\approx(0,\,1)", r"(q,v)=(1,\,1)",
                  r"\hat w\approx(2,\,1)"]
        ex_col = [C_W, C_S, C_EDIT, C_W]
        ex = VGroup(*[M(t, size=30, color=c) for t, c in zip(ex_tex, ex_col)])
        for e, b in zip(ex, pipe[0]):
            e.move_to([b.get_x(), 1.75, 0])
        ex_cap = T("the edit from episode 4, run through the loop", size=22, color=C_DIM)
        ex_cap.move_to(UP * 1.2)
        r1 = VGroup(
            T("ray 1, the target:", size=28, color=C_EDIT),
            M(r"g_{\hat w}(x)=f_{(q,v)}(x)\quad\text{exactly}", size=34),
        ).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        r2 = VGroup(
            T("ray 2, protected:", size=28, color=C_OK),
            M(r"\bigl|g_{\hat w}(x)-f_{z}(x)\bigr|\ \le\ \eta+\frac{5}{4m^{2}}", size=36),
        ).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        res = VGroup(r1, r2).arrange(DOWN, buff=0.5, aligned_edge=LEFT)
        res.move_to(LEFT * 3.5 + DOWN * 1.0)

        eta = 0.1
        ms = [1, 2, 4, 8, 16]
        ax = axes([0, 4, 1], [0, 1.5, 0.5], 4.4, 2.8, numbers=False)
        ax.move_to(RIGHT * 2.8 + DOWN * 1.2)
        xt = VGroup(*[M(str(m), size=22, color=C_DIM).next_to(ax.c2p(i, 0), DOWN, buff=0.15)
                      for i, m in enumerate(ms)])
        xl = T("knots per unit, $m$", size=22, color=C_DIM).next_to(xt, DOWN, buff=0.15)
        yl = T("bound on protected error", size=22, color=C_DIM).next_to(ax, UP, buff=0.15)
        vals = [eta + 5 / (4 * m * m) for m in ms]
        pts = VGroup(*[Dot(ax.c2p(i, val), radius=0.09, color=C_OK).set_z_index(5)
                       for i, val in enumerate(vals)])
        path = polyline(ax, list(enumerate(vals)), color=C_OK, stroke_width=3)
        floor = DashedLine(ax.c2p(0, eta), ax.c2p(4, eta), color=C_BAD, stroke_width=2.5)
        fl = T(r"noise floor $\eta$", size=22, color=C_BAD).next_to(ax.c2p(4, eta), RIGHT, buff=0.2)
        tag = lean_tag("muat_dual_witness_synthesis")

        with self.voice(
            "So here is the full loop, with every step an ordinary ReLU computation. "
            "Probe the source network. The readings may be noisy, by up to eta. Request "
            "a new value q for ray one, and let the decoder network write the weights."
        ) as v:
            self.play(FadeIn(pipe), run_time=1.0)
            v.until(0.22)
            self.play(FadeIn(ex[0], shift=UP * 0.1), FadeIn(ex_cap), run_time=0.6)
            v.until(0.38)
            self.play(FadeIn(ex[1], shift=UP * 0.1), run_time=0.6)
            self.play(FadeIn(notes[0], shift=UP * 0.1), run_time=0.6)
            v.until(0.62)
            self.play(FadeIn(notes[1], shift=UP * 0.1), FadeIn(ex[2], shift=UP * 0.1),
                      run_time=0.6)
            v.until(0.82)
            self.play(FadeIn(notes[2], shift=UP * 0.1), FadeIn(ex[3], shift=UP * 0.1),
                      run_time=0.6)

        with self.voice(
            "The theorem: on ray one, the edited network matches the request exactly. On "
            "ray two, the protected behavior moves by at most eta, plus five over four m "
            "squared."
        ) as v:
            self.play(FadeIn(r1[0]), Write(r1[1]), run_time=1.6)
            v.until(0.45)
            self.play(FadeIn(r2[0]), Write(r2[1]), FadeIn(tag), run_time=1.8)

        with self.voice(
            "Measurement noise passes through once. Approximation error shrinks as fast "
            "as you add knots. Nothing else leaks in."
        ) as v:
            self.play(Create(ax), FadeIn(xt), FadeIn(xl), FadeIn(yl), run_time=1.0)
            self.play(Create(floor), FadeIn(fl), run_time=0.8)
            self.play(Create(path), LaggedStart(*[FadeIn(p, scale=2) for p in pts],
                                                lag_ratio=0.3), run_time=2.0)

        card_t = T("the interacting family, same construction", size=26, color=C_DIM)
        c1 = M(r"\text{edited behavior: error}\ \le\ 2\eta+\frac{1}{8m^{2}}", size=32)
        c2 = M(r"\text{protected inputs: error}\ \le\ \eta", size=32)
        c3 = M(r"\hat w\ \in\ \mathcal C_{4}\quad\text{(canonical chamber, margin 4)}", size=32)
        card = VGroup(card_t, c1, c2, c3).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        card.move_to(LEFT * 3.3 + DOWN * 1.0)
        with self.voice(
            "The same construction handles the interacting family, where the decoder "
            "must also produce the product term. There the error is at most two eta, "
            "plus one over eight m squared. Protected inputs move by at most eta. And "
            "the weights land inside the canonical chamber from episode two."
        ) as v:
            self.play(FadeOut(res), run_time=0.5)
            self.play(FadeIn(card_t), run_time=0.5)
            v.until(0.35)
            self.play(Write(c1), run_time=1.3)
            v.until(0.6)
            self.play(Write(c2), run_time=1.0)
            v.until(0.8)
            self.play(Write(c3), run_time=1.2)
        self.wipe()

    # ----------------------------------------------------------------- limits
    def limits(self):
        head = T("And the limits are theorems too", size=34).to_edge(UP, buff=0.35)

        # card 1: continuous decoder into discrete weights
        p1 = panel(6.2, 3.6).move_to(LEFT * 3.4 + UP * 0.55)
        t1 = T("continuous decoder, discrete weights", size=24, color=C_S)
        t1.next_to(p1.get_top(), DOWN, buff=0.18)
        sq = Square(side_length=1.6, color=C_DIM, stroke_width=2, fill_color=GREY,
                    fill_opacity=0.15).move_to(p1.get_center() + LEFT * 1.8 + DOWN * 0.15)
        grid = VGroup(*[Dot(p1.get_center() + RIGHT * 1.9 + UP * (0.75 - 0.5 * k) + DOWN * 0.15,
                            radius=0.09, color=C_DIM) for k in range(4)])
        grid[1].set_color(C_W)
        srcs = [sq.get_center() + np.array([a, b, 0]) for a, b in
                [(-0.5, 0.5), (0.5, 0.45), (0.0, 0.0), (-0.45, -0.5), (0.5, -0.45)]]
        arrs = VGroup(*[Arrow(s, grid[1].get_center(), buff=0.12, color=C_W, stroke_width=2,
                              tip_length=0.14) for s in srcs])
        e1 = M(r"\text{constant}\ \Rightarrow\ \text{error}\ \ge\ \tfrac12", size=30, color=C_BAD)
        e1.next_to(p1.get_bottom(), UP, buff=0.22)

        # card 2: target too narrow
        p2 = panel(6.2, 3.6).move_to(RIGHT * 3.4 + UP * 0.55)
        t2 = T("target network too narrow", size=24, color=C_S)
        t2.next_to(p2.get_top(), DOWN, buff=0.18)
        ax = axes([-1, 1, 1], [0, 1, 1], 3.4, 1.5, numbers=False)
        ax.move_to(p2.get_center() + DOWN * 0.05)
        vee = polyline(ax, [(-1, 0.5), (0, 0), (1, 0.5)], color=C_W, stroke_width=5)
        one = polyline(ax, [(-1, 0.25), (1, 0.25)], color=C_EDIT, stroke_width=4)
        vl = T("needs two ReLUs", size=20, color=C_W).next_to(ax.c2p(-0.62, 0.5), UP, buff=0.12)
        gapm = Line(ax.c2p(0, 0), ax.c2p(0, 0.25), color=C_BAD, stroke_width=5)
        ol = VGroup(T("one ReLU, at best", size=20, color=C_EDIT)
                    .next_to(ax.c2p(0.62, 0.5), UP, buff=0.12),
                    gapm, M(r"\tfrac14", size=24, color=C_BAD).next_to(gapm, RIGHT, buff=0.1))
        e2 = M(r"\text{error}\ \ge\ \tfrac14\ \text{ for every weight setting}", size=30,
               color=C_BAD).next_to(p2.get_bottom(), UP, buff=0.22)

        tax = VGroup(
            T(r"half the fiber width", size=22), T(r"one reading is not enough", size=22),
            T(r"spikes without a slope limit", size=22), T(r"interactions unseen from axes", size=22),
            T(r"pairwise ordering fails", size=22), T(r"edit order matters", size=22),
        ).arrange_in_grid(rows=2, cols=3, buff=(0.7, 0.22), cell_alignment=LEFT)
        tax.set_color(C_DIM).move_to(DOWN * 2.35 + RIGHT * 0.9)
        taxh = T("together with the floors from earlier episodes:", size=22, color=C_DIM)
        taxh.next_to(tax, UP, buff=0.22)
        tag = lean_tag("discrete_quantized_target_floor", "witness2_width_one_capacity_floor",
                       "muat_boundary_taxonomy")

        with self.voice(
            "And the limits are theorems too. Suppose the decoder is continuous, but its "
            "output has to be discrete: quantized weights, say. Then it cannot respond "
            "to the request at all. It returns the same weights for every network in "
            "the family, and somewhere it is wrong by at least one half."
        ) as v:
            self.play(FadeIn(head), FadeIn(p1), FadeIn(t1), run_time=0.9)
            v.until(0.3)
            self.play(FadeIn(sq), LaggedStart(*[FadeIn(d, scale=2) for d in grid],
                                              lag_ratio=0.15), run_time=1.0)
            v.until(0.6)
            self.play(LaggedStart(*[GrowArrow(a) for a in arrs], lag_ratio=0.15), run_time=1.5)
            self.play(Write(e1), run_time=1.0)

        with self.voice(
            "Or suppose the target network is too narrow: one hidden neuron, for a job "
            "that needs two. Then no decoder can save it. Every possible weight setting "
            "is off by at least one quarter."
        ) as v:
            self.play(FadeIn(p2), FadeIn(t2), Create(ax), run_time=0.9)
            self.play(Create(vee), FadeIn(vl), run_time=1.0)
            v.until(0.45)
            self.play(Create(one), FadeIn(ol), run_time=1.0)
            self.play(Write(e2), run_time=1.0)

        with self.voice(
            "Add the floors from earlier episodes, and you get a map of exactly where "
            "this approach can work, and where it provably cannot."
        ):
            self.play(FadeIn(taxh), LaggedStart(*[FadeIn(t, shift=UP * 0.1) for t in tax],
                                                lag_ratio=0.15), FadeIn(tag), run_time=2.2)
        self.wipe()

    # ------------------------------------------------------------------ outro
    def outro(self):
        wb = Ellipse(width=4.3, height=3.2, color=C_W, stroke_width=3, fill_color=C_W,
                     fill_opacity=0.1).move_to(LEFT * 3.8 + UP * 0.5)
        bb = Ellipse(width=4.3, height=3.2, color=C_S, stroke_width=3, fill_color=C_S,
                     fill_opacity=0.1).move_to(RIGHT * 3.8 + UP * 0.5)
        wt = T("weight space", size=30, color=C_W).move_to(wb.get_center() + UP * 0.75)
        ws = T("redundant and curved", size=22, color=C_DIM).next_to(wt, DOWN, buff=0.15)
        bt = T("behavior space", size=30, color=C_S).move_to(bb.get_center() + UP * 0.75)
        bs = T("where networks compare,", size=22, color=C_DIM).next_to(bt, DOWN, buff=0.15)
        bs2 = T("and edits add", size=22, color=C_DIM).next_to(bs, DOWN, buff=0.08)
        orbit = ParametricFunction(
            lambda t: wb.get_center() + np.array([1.3 * np.cos(t), -0.75 + 0.35 * np.sin(2 * t), 0]),
            t_range=[PI + 0.3, TAU - 0.3], color=C_W, stroke_width=3)
        probe = CurvedArrow(wb.get_top() + RIGHT * 0.6, bb.get_top() + LEFT * 0.6, angle=-0.7,
                            color=WHITE, stroke_width=4, tip_length=0.22)
        dec = CurvedArrow(bb.get_bottom() + LEFT * 0.6, wb.get_bottom() + RIGHT * 0.6, angle=-0.7,
                          color=WHITE, stroke_width=4, tip_length=0.22)
        pl = T("probe", size=28).next_to(probe, UP, buff=0.1)
        pn = T(r"as strong as your assumptions", size=20, color=C_DIM).next_to(pl, UP, buff=0.08)
        dl = T("decode", size=28).next_to(dec, DOWN, buff=0.1)
        dn = T(r"error $\le \eta + 5/(4m^2)$", size=20, color=C_DIM).next_to(dl, DOWN, buff=0.08)
        edit = Arrow(bb.get_center() + LEFT * 1.0 + DOWN * 0.85, bb.get_center() + RIGHT * 1.0 + DOWN * 0.85,
                     buff=0, color=C_EDIT, stroke_width=5, tip_length=0.2)
        el = T("edit", size=24, color=C_EDIT).next_to(edit, DOWN, buff=0.08)
        credit = T(r"Every statement in this series is machine-checked in Lean 4.", size=28,
                   color=C_OK).to_edge(DOWN, buff=0.45)

        with self.voice(
            "That is the whole picture. Weight space is redundant and curved. Behavior "
            "space is where networks can be compared, and where edits add."
        ) as v:
            self.play(FadeIn(wb), FadeIn(wt), run_time=0.8)
            v.until(0.25)
            self.play(FadeIn(ws), Create(orbit), run_time=1.0)
            v.until(0.5)
            self.play(FadeIn(bb), FadeIn(bt), run_time=0.8)
            self.play(FadeIn(bs), FadeIn(bs2), GrowArrow(edit), FadeIn(el), run_time=1.0)

        with self.voice(
            "Probes take you from one to the other, with guarantees exactly as strong "
            "as your assumptions. And an ordinary network can carry the result back "
            "into weights, with an error you can write down in advance."
        ) as v:
            self.play(Create(probe), FadeIn(pl), FadeIn(pn), run_time=1.4)
            v.until(0.5)
            self.play(Create(dec), FadeIn(dl), FadeIn(dn), run_time=1.4)

        with self.voice("And every statement in this series is machine-checked, in Lean."):
            self.play(FadeIn(credit, shift=UP * 0.2), run_time=1.0)
        self.wait(1.5)
        self.wipe(run_time=1.2)
