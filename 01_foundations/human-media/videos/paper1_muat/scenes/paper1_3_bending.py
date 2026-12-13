"""Paper 1 film, part 3: what a ReLU network can do.

Source: `05_papers/paper1_muat/main.tex`, section 3 up to the decoders: the hinge
representation (1), the splines S_m and R_m, the product M_m, Lemma 1 with its
proof, and the decoders (2) and (3). Gaps and errors shown as numbers are computed
from those formulas on fine grids.
"""
from paper1_kit import *

V0, Q = 0.5, 0.9


def largest_gap(m: int) -> float:
    """Largest value of R_m(s) - 1/s on a fine grid of [1, 2]."""
    s = np.linspace(1, 2, 4801)
    return float(np.max(recip_spline(m)(s) - 1 / s))


def product_error(m: int, n: int = 241) -> np.ndarray:
    """M_m(x, y) - x*y on an n by n grid of the unit square (row index is y)."""
    g = np.linspace(0, 1, n)
    x, y = np.meshgrid(g, g)
    return mul_spline(m, x, y) - x * y


class Main(SilentScene):
    def construct(self):
        self.chapter(3, "What a ReLU network can do")
        self.reciprocal()
        self.hinges()
        self.product()
        self.decoder()

    # ------------------------------------------------------------------- reciprocal
    def reciprocal(self):
        ax = axes([1, 2, 0.5], [0.4, 1.0, 0.2], 6.4, 3.9, places=1, xplaces=1)
        ax.move_to(LEFT * 3.0 + DOWN * 0.25)
        sl = M("s", size=28, color=C_DIM).next_to(ax.x_axis.get_end(), RIGHT, buff=0.12)
        curve = ax.plot(lambda s: 1 / s, x_range=[1, 2, 0.01], color=WHITE, stroke_width=4)
        cl = M(r"\tfrac{1}{s}", size=38).next_to(ax.c2p(1.8, 1 / 1.8), UR, buff=0.14)

        def knots(m):
            return [1 + k / m for k in range(m + 1)]

        def chords(m):
            return polyline(ax, [(k, 1 / k) for k in knots(m)], color=C_W, stroke_width=4)

        def dots(m):
            return VGroup(*[Dot(ax.c2p(k, 1 / k), radius=0.075, color=C_W).set_z_index(4)
                            for k in knots(m)])

        def gap(m):
            back = np.linspace(2, 1, 161)
            return Polygon(*[ax.c2p(k, 1 / k) for k in knots(m)],
                           *[ax.c2p(x, 1 / x) for x in back], stroke_width=0,
                           fill_color=C_BAD, fill_opacity=0.6).set_z_index(-1)

        h_arrow = DoubleArrow(ax.c2p(1, 0.47), ax.c2p(1.5, 0.47), buff=0, color=C_DIM,
                              stroke_width=2.5, tip_length=0.14)
        h_lab = M(r"h=\tfrac{1}{m}", size=28, color=C_DIM).next_to(h_arrow, UP, buff=0.1)
        ends = VGroup(M("l", size=30, color=C_DIM).next_to(ax.c2p(1, 1), UR, buff=0.1),
                      M("r", size=30, color=C_DIM).next_to(ax.c2p(1.5, 1 / 1.5), UR, buff=0.1))
        s = ValueTracker(1.08)

        def marker():
            x = s.get_value()
            lo, hi = 1 / x, float(recip_spline(2)(x))
            return VGroup(
                DashedLine(ax.c2p(x, 0.4), ax.c2p(x, lo), color=C_DIM, stroke_width=1.5,
                           dash_length=0.06),
                Line(ax.c2p(x, lo), ax.c2p(x, hi), color=C_S, stroke_width=6),
            )

        mark = always_redraw(marker)
        s_lab = M("s", size=30, color=C_S)
        s_lab.add_updater(lambda m: m.next_to(ax.c2p(s.get_value(), 0.4), UR, buff=0.08))
        cell_form = M(r"\text{chord}(s)-\frac{1}{s}\ =\ ", r"\frac{(s-l)(r-s)}{l\,r\,s}",
                      r"\ \le\ \frac{h^2}{4}", size=32).move_to(RIGHT * 3.75 + UP * 1.75)
        cell_form[1].set_color(C_S)
        why = M(r"(s-l)(r-s)\le\tfrac{h^2}{4},\qquad l\,r\,s\ge 1", size=26, color=C_DIM)
        why.next_to(cell_form, DOWN, buff=0.3)

        cols = (1.55, 2.85, 4.4, 6.0)
        head = VGroup(M("m", size=28, color=C_DIM), T("hinges", size=24, color=C_DIM),
                      T("largest gap", size=24, color=C_DIM),
                      M(r"\tfrac{1}{4m^2}", size=30, color=C_DIM))
        for x, item in zip(cols, head):
            item.move_to([x, 0.05, 0])
        rule = Line([cols[0] - 0.5, -0.3, 0], [cols[3] + 0.6, -0.3, 0], color=GREY_D,
                    stroke_width=1.5)

        def row(k, m):
            vals = (str(m), str(m - 1), f"{largest_gap(m):.4f}", f"{1 / (4 * m * m):.4f}")
            out = VGroup(*[M(v, size=30).move_to([x, -0.72 - 0.55 * k, 0])
                           for x, v in zip(cols, vals)])
            out[2].set_color(C_BAD)
            return out

        self.cap("What a ReLU network can do is bend.", Create(ax), FadeIn(sl), run_time=1.0)
        self.play(Create(curve), FadeIn(cl), run_time=1.4)
        self.cap(r"Join points of the curve with chords, at mesh $h = 1/m$.")
        d, ch = dots(2), chords(2)
        self.play(LaggedStart(*[FadeIn(k, scale=2.5) for k in d], lag_ratio=0.25),
                  run_time=0.9)
        self.play(Create(ch), run_time=1.2)
        self.play(GrowFromCenter(h_arrow), FadeIn(h_lab), run_time=0.8)

        self.cap(r"Inside a cell the gap is at most $h^2/4$.")
        g = gap(2)
        self.play(FadeIn(g), FadeIn(ends), FadeOut(h_arrow), FadeOut(h_lab), run_time=0.9)
        self.add(mark, s_lab)
        self.play(s.animate.set_value(1.42), run_time=2.6)
        self.play(Write(cell_form), run_time=1.6)
        self.play(FadeIn(why), s.animate.set_value(1.24), run_time=1.4)

        mark.clear_updaters()
        s_lab.clear_updaters()
        self.cap("Halve the mesh and the bound falls by four.", FadeOut(mark), FadeOut(s_lab),
                 FadeOut(ends), FadeIn(head), Create(rule))
        for k, m in enumerate((1, 2, 4, 8)):
            self.play(Transform(ch, chords(m)), Transform(d, dots(m)), Transform(g, gap(m)),
                      FadeIn(row(k, m), shift=UP * 0.1), run_time=1.3)
            self.wait(0.5)
        self.wipe()

    # ----------------------------------------------------------------------- hinges
    def hinges(self):
        ax = axes([-1, 2, 1], [-2, 4, 1], 6.0, 4.4).move_to(LEFT * 3.3 + DOWN * 0.45)
        xl = M("x", size=28, color=C_DIM).next_to(ax.x_axis.get_end(), RIGHT, buff=0.12)
        par = ax.plot(lambda r: r * r, x_range=[-1, 2, 0.01], color=WHITE, stroke_width=3)
        par.set_stroke(opacity=0.75)
        pl = M("x^2", size=32).next_to(ax.c2p(1.6, 2.56), RIGHT, buff=0.3)
        form = M(r"H_f(x)=f(r_0)+s_0\,(x-r_0)+\sum_{j=1}^{K-1}(s_j-s_{j-1})\,\sigma(x-r_j)",
                 size=32).move_to(UP * 2.9 + RIGHT * 1.2)

        def interp(m):
            ks = [-1 + k / m for k in range(3 * m + 1)]
            return polyline(ax, [(k, k * k) for k in ks], color=C_W, stroke_width=4.5)

        def kdots(m):
            ks = [-1 + k / m for k in range(3 * m + 1)]
            return VGroup(*[Dot(ax.c2p(k, k * k), radius=0.07, color=C_W).set_z_index(4)
                            for k in ks])

        steps = [
            [(-1, 1), (2, -2)],
            [(-1, 1), (0, 0), (2, 2)],
            [(-1, 1), (0, 0), (1, 1), (2, 4)],
        ]

        def icon(bend: bool):
            pts = [[-0.45, 0, 0], [0, 0, 0], [0.45, 0.42, 0]] if bend else [[-0.45, 0.3, 0],
                                                                         [0.45, -0.3, 0]]
            return VMobject(color=C_W, stroke_width=4).set_points_as_corners(pts)

        terms = VGroup(*[
            VGroup(icon(bend), M(tex, size=34), T(note, size=22, color=C_DIM))
            .arrange(RIGHT, buff=0.35)
            for bend, tex, note in (
                (False, r"1-(x+1)", "the first chord"),
                (True, r"+\,2\,\sigma(x)", "bend at 0"),
                (True, r"+\,2\,\sigma(x-1)", "bend at 1"),
            )
        ]).arrange(DOWN, buff=0.55, aligned_edge=LEFT).move_to(RIGHT * 3.9 + UP * 0.35)

        self.cap("Chords are a sum of hinges: one ReLU for each interior knot.", Create(ax),
                 FadeIn(xl), run_time=1.0)
        self.play(Create(par), FadeIn(pl), Write(form), run_time=1.8)
        line = polyline(ax, steps[0], color=C_W, stroke_width=4.5)
        d = kdots(1)
        self.play(FadeIn(d, scale=2.0), run_time=0.7)
        self.play(Create(line), FadeIn(terms[0], shift=LEFT * 0.2), run_time=1.3)
        for k in (1, 2):
            self.wait(0.5)
            self.play(Transform(line, polyline(ax, steps[k], color=C_W, stroke_width=4.5)),
                      FadeIn(terms[k], shift=LEFT * 0.2),
                      Flash(d[k], color=C_S, flash_radius=0.3), run_time=1.5)

        counts = VGroup(*[
            M(rf"m={m}:\quad {3 * m - 1}\ \text{{hinges}}", size=34) for m in (1, 2, 4)
        ]).arrange(DOWN, buff=0.4, aligned_edge=LEFT).move_to(RIGHT * 3.9 + UP * 0.35)
        self.cap(r"Squaring on $[-1, 2]$ takes $3m - 1$ hinges.", FadeOut(terms),
                 FadeIn(counts[0]))
        for k, m in ((1, 2), (2, 4)):
            self.play(Transform(line, interp(m)), Transform(d, kdots(m)), FadeIn(counts[k]),
                      run_time=1.5)
            self.wait(0.5)

        defs = VGroup(
            M(r"S_m:", r"\quad x^2\ \text{on}\ [-1,2],\quad 3m-1\ \text{hinges}", size=32),
            M(r"R_m:", r"\quad \tfrac{1}{x}\ \text{on}\ [1,2],\quad m-1\ \text{hinges}",
              size=32),
            M(r"0\ \le\ S_m(x)-x^2\ \le\ \tfrac{1}{4m^2}", size=32),
            M(r"0\ \le\ R_m(x)-\tfrac{1}{x}\ \le\ \tfrac{1}{4m^2}", size=32),
        ).arrange(DOWN, buff=0.38, aligned_edge=LEFT).move_to(RIGHT * 3.9 + UP * 0.2)
        defs[0][0].set_color(C_W)
        defs[1][0].set_color(C_W)
        self.cap(r"Call the two splines $S_m$ and $R_m$. Each stays within $1/(4m^2)$.",
                 FadeOut(counts), FadeIn(defs[:2]))
        self.play(FadeIn(defs[2:], shift=UP * 0.15), run_time=1.0)
        self.wipe()

    # ---------------------------------------------------------------------- product
    def product(self):
        x, y = 2.2, 0.9
        side = x + y
        o = LEFT * 6.35 + DOWN * 1.85

        def rect(x0, y0, x1, y1, col, op):
            return Polygon(o + [x0, y0, 0], o + [x1, y0, 0], o + [x1, y1, 0], o + [x0, y1, 0],
                           stroke_color=WHITE, stroke_width=2, fill_color=col, fill_opacity=op)

        big = rect(0, 0, side, side, C_W, 0.0)
        four = VGroup(rect(0, 0, x, y, TEAL_C, 0.55), rect(x, 0, side, x, TEAL_C, 0.55),
                      rect(y, x, side, side, TEAL_C, 0.55), rect(0, y, y, side, TEAL_C, 0.55))
        mid = rect(y, y, x, x, GREY, 0.35)
        mid_lab = M("(x-y)^2", size=24).move_to(mid)
        four_labs = VGroup(*[M("xy", size=26).move_to(r) for r in four])
        bx = Brace(Line(o, o + [x, 0, 0]), DOWN, buff=0.08)
        by = Brace(Line(o + [x, 0, 0], o + [side, 0, 0]), DOWN, buff=0.08)
        b_labs = VGroup(M("x", size=28).next_to(bx, DOWN, buff=0.06),
                        M("y", size=28).next_to(by, DOWN, buff=0.06))
        top = M("(x+y)^2", size=28).next_to(big, UP, buff=0.15)

        ident = M(r"x\,y=\tfrac14\bigl\{(x+y)^2-(x-y)^2\bigr\}", size=38)
        ident.move_to(RIGHT * 2.3 + UP * 2.8)
        mform = M(r"M_m(x,y)=\tfrac14\bigl\{", r"S_m", r"(x+y)-", r"S_m", r"(x-y)\bigr\}",
                  size=38).move_to(RIGHT * 2.3 + UP * 1.95)
        mform[1].set_color(C_W)
        mform[3].set_color(C_W)

        centre, size = np.array([0.7, -0.95, 0.0]), 2.7
        frame = Square(side_length=size, color=C_DIM, stroke_width=2).move_to(centre)
        f_labs = VGroup(
            M("x", size=26, color=C_DIM).next_to(frame, DOWN, buff=0.12),
            M("y", size=26, color=C_DIM).next_to(frame, LEFT, buff=0.14),
            M(r"M_m(x,y)-x\,y", size=28).next_to(frame, UP, buff=0.16),
        )
        ramp = heat_image(np.linspace(-1, 1, 200)[:, None] * np.ones((1, 16)), 1.0, size)
        ramp.next_to(frame, RIGHT, buff=0.3)
        r_frame = SurroundingRectangle(ramp, color=C_DIM, buff=0.0, stroke_width=1.5)
        r_labs = VGroup(
            M(r"+\tfrac{1}{16m^2}", size=26, color=C_DIM).next_to(ramp.get_top(), RIGHT,
                                                                  buff=0.22),
            M("0", size=26, color=C_DIM).next_to(ramp, RIGHT, buff=0.22),
            M(r"-\tfrac{1}{16m^2}", size=26, color=C_DIM).next_to(ramp.get_bottom(), RIGHT,
                                                                  buff=0.22),
        )
        r_labs[0].shift(DOWN * 0.18)
        r_labs[2].shift(UP * 0.18)

        def readout(m):
            worst = float(np.max(np.abs(product_error(m))))
            rows = VGroup(
                M(f"m={m}", size=38),
                VGroup(T("largest error", size=22, color=C_DIM), M(f"{worst:.4f}", size=32))
                .arrange(DOWN, buff=0.1),
                VGroup(T("bound", size=22, color=C_DIM),
                       M(f"{1 / (16 * m * m):.4f}", size=32)).arrange(DOWN, buff=0.1),
            ).arrange(DOWN, buff=0.32)
            return rows.move_to([5.75, -0.95, 0])

        def field(m):
            return heat_image(product_error(m), 1 / (16 * m * m), size).move_to(centre)

        self.cap("A product is a difference of two squares.", Create(big), FadeIn(top),
                 FadeIn(bx), FadeIn(by), FadeIn(b_labs), run_time=1.3)
        self.play(FadeIn(mid), FadeIn(mid_lab), run_time=0.8)
        self.play(LaggedStart(*[FadeIn(r) for r in four], lag_ratio=0.25), FadeIn(four_labs),
                  run_time=1.6)
        self.play(Write(ident), run_time=1.6)
        self.cap(r"Put the spline $S_m$ in place of each square.")
        self.play(TransformFromCopy(ident, mform), run_time=1.6)
        self.cap(r"On the unit square the product is off by at most $1/(16m^2)$.")
        img, rd = field(1), readout(1)
        self.play(FadeIn(img), Create(frame), FadeIn(f_labs), FadeIn(ramp), Create(r_frame),
                  FadeIn(r_labs), FadeIn(rd), run_time=1.4)
        self.wait(1.2)
        for m in (2, 4):
            new_img, new_rd = field(m), readout(m)
            self.play(FadeOut(img), FadeIn(new_img), FadeOut(rd), FadeIn(new_rd), run_time=1.2)
            img, rd = new_img, new_rd
            self.wait(1.0)
        self.wipe()

    # ---------------------------------------------------------------------- decoder
    def decoder(self):
        up = 0.3

        def block(tex, pos, color=WHITE, w=1.5, h=1.0):
            box = RoundedRectangle(width=w, height=h, corner_radius=0.12, stroke_color=color,
                                   stroke_width=2.5, fill_color="#141a22", fill_opacity=1.0)
            box.move_to(pos)
            return VGroup(box, M(tex, size=34, color=color).move_to(box))

        s2 = chip("s_2", color=C_S, size=30, math=True).move_to([-6.1, 1.3 + up, 0])
        s2[1].set_color(C_S)
        qq = chip("q", color=C_EDIT, size=30, math=True).move_to([-6.1, -1.1 + up, 0])
        qq[1].set_color(C_EDIT)
        clip = block("c", [-4.0, 1.3 + up, 0])
        plus = block("+1", [-4.0, -1.1 + up, 0])
        rec = block("R_m", [-1.5, -1.1 + up, 0], color=C_W)
        mul = block("M_m", [1.1, 0.5 + up, 0], color=C_W)
        add_c = Circle(radius=0.3, stroke_color=WHITE, stroke_width=2.5, fill_color="#141a22",
                       fill_opacity=1.0).move_to([3.0, 0.5 + up, 0])
        add = VGroup(add_c, M("+", size=30).move_to(add_c))
        ya = -2.05 + up
        clip_note = T("clip to $[0,1]$", size=20, color=C_DIM).next_to(clip, UP, buff=0.12)

        junction_a = np.array([-2.75, -1.1 + up, 0])
        junction_d = np.array([-0.1, -1.1 + up, 0])
        wires = VGroup(
            wire(s2.get_right(), clip.get_left()),                                   # 0
            wire(qq.get_right(), plus.get_left()),                                   # 1
            wire(clip.get_right(), [-0.35, 1.3 + up, 0], [-0.35, 0.75 + up, 0],
                 mul.get_left() + UP * 0.25),                                        # 2
            wire(plus.get_right(), rec.get_left()),                                  # 3
            wire(rec.get_right(), junction_d, [-0.1, 0.25 + up, 0],
                 mul.get_left() + DOWN * 0.25),                                      # 4
            wire(junction_d, [3.0, -1.1 + up, 0], add_c.get_bottom()),               # 5
            wire(mul.get_right(), add_c.get_left()),                                 # 6
            wire(add_c.get_right(), [4.05, 0.5 + up, 0]),                            # 7
            wire(junction_a, [-2.75, ya, 0], [4.05, ya, 0]),                         # 8
        )
        joints = VGroup(Dot(junction_a, radius=0.06, color=C_DIM),
                        Dot(junction_d, radius=0.06, color=C_DIM))

        def value(tex, pos, color=WHITE):
            return M(tex, size=28, color=color).move_to(pos)

        def numbers(m):
            a, b = ray_decoder(m, V0, Q)
            d = float(recip_spline(m)(a))
            return {
                "v": value(rf"\hat v={V0:.2f}", [-1.95, 1.62 + up, 0]),
                "a": value(rf"a={float(a):.2f}", [-3.55, -1.9 + up, 0]),
                "d": value(rf"d={d:.4f}", [1.35, -0.78 + up, 0]),
                "b": value(rf"b={float(b):.4f}", [5.0, 0.5 + up, 0], C_W),
                "a2": value(rf"a={float(a):.2f}", [5.0, ya, 0], C_W),
            }

        def counts(m):
            return VGroup(
                M(f"m={m}", size=40).move_to([-5.9, 2.75, 0]),
                T(f"{m - 1} hinges", size=22, color=C_W).next_to(rec, DOWN, buff=0.14),
                T(f"{2 * (3 * m - 1)} hinges", size=22, color=C_W).next_to(mul, UP, buff=0.14),
            )

        out_boxes = VGroup(*[
            RoundedRectangle(width=1.8, height=0.72, corner_radius=0.12, stroke_color=C_W,
                             stroke_width=2.5, fill_color="#141a22",
                             fill_opacity=1.0).move_to([5.0, yy, 0])
            for yy in (0.5 + up, ya)
        ])
        out_note = T("always two weights", size=22, color=C_W).next_to(out_boxes[1], DOWN,
                                                                        buff=0.16)
        exact = M(rf"\text{{exact}}\quad b=\frac{{1+v}}{{1+q}}={(1 + V0) / (1 + Q):.4f}",
                  size=30, color=C_DIM).move_to([3.9, 2.6, 0])

        self.cap("Now assemble the decoder for the two rays.", FadeIn(s2), FadeIn(qq),
                 run_time=0.8)
        self.play(LaggedStart(FadeIn(clip), FadeIn(plus), FadeIn(rec), FadeIn(mul), FadeIn(add),
                              FadeIn(out_boxes), lag_ratio=0.25), FadeIn(clip_note),
                  run_time=2.2)
        self.play(LaggedStart(*[Create(w[0]) for w in wires], lag_ratio=0.12),
                  FadeIn(VGroup(*[w[1] for w in wires])), FadeIn(joints), run_time=2.0)

        def pulse(*idx):
            return [ShowPassingFlash(wires[i][0].copy().set_stroke(C_S, width=7),
                                     time_width=0.7) for i in idx]

        num, cnt = numbers(1), counts(1)
        self.cap("Clip the reading. Add one to the request. Bend, multiply, add.",
                 FadeIn(cnt))
        self.play(*pulse(0, 1), run_time=0.9)
        self.play(*pulse(2, 3), FadeIn(num["v"]), FadeIn(num["a"]), run_time=1.0)
        self.play(*pulse(4, 8), FadeIn(num["d"]), FadeIn(num["a2"]), run_time=1.1)
        self.play(*pulse(5, 6), run_time=0.9)
        self.play(*pulse(7), FadeIn(num["b"]), FadeIn(exact), run_time=1.0)

        self.cap("A finer mesh adds hinges inside. The output is still two weights.",
                 FadeIn(out_note))
        for m in (2, 4, 8):
            new_num, new_cnt = numbers(m), counts(m)
            self.play(FadeOut(cnt), FadeIn(new_cnt), FadeOut(num["d"]), FadeIn(new_num["d"]),
                      FadeOut(num["b"]), FadeIn(new_num["b"]),
                      Indicate(rec[0], color=C_W, scale_factor=1.06),
                      Indicate(mul[0], color=C_W, scale_factor=1.06), run_time=1.2)
            for key in ("v", "a", "a2"):
                new_num[key] = num[key]
            num, cnt = new_num, new_cnt
            self.wait(0.8)
        self.wipe()

        # The bilinear decoder.
        wform = M(r"w_\pm=\bigl(1,\ \hat v,\ q,\ ", r"M_m(q,\hat v)", r",\ \pm1\bigr)", size=42)
        wform.move_to(UP * 2.2)
        wform[1].set_color(C_W)
        names = ("X_{00}", "X_{01}", "X_{10}", "X_{11}", "t")
        entries = {"+": ("1", r"\hat v", "q", r"M_m(q,\hat v)", "+1"),
                   "-": ("1", r"\hat v", "q", r"M_m(q,\hat v)", "-1")}
        widths = (1.2, 1.2, 1.2, 2.5, 1.2)
        xs = np.cumsum((0,) + widths[:-1]) + np.array(widths) / 2 - sum(widths) / 2
        heads = VGroup(*[M(n, size=24, color=C_DIM).move_to([x, 0.95, 0])
                         for x, n in zip(xs, names)])
        rows = VGroup()
        for k, sign in enumerate("+-"):
            cells = VGroup()
            for x, w, tex in zip(xs, widths, entries[sign]):
                box = Rectangle(width=w, height=0.8, stroke_color=C_DIM, stroke_width=2,
                                fill_color="#141a22", fill_opacity=1.0)
                box.move_to([x, 0.25 - 0.8 * k, 0])
                lab = M(tex, size=30, color=C_W if "M_m" in tex else WHITE).move_to(box)
                cells.add(VGroup(box, lab))
            name = M(rf"w_{sign}", size=32, color=C_DIM).next_to(cells, LEFT, buff=0.3)
            rows.add(VGroup(cells, name))
        approx = VGroup(*[boxed(r[0][3], color=C_W, buff=0.0, width=3.5) for r in rows])
        approx_lab = T("the only entry that is approximate", size=24, color=C_W)
        approx_lab.next_to(rows, DOWN, buff=0.3)
        nform = M(r"N_w(p)=\tfrac12\bigl\{\sigma(w_+\!\cdot p)+\sigma(w_-\!\cdot p)\bigr\},"
                  r"\qquad p=(X_{00},X_{01},X_{10},X_{11},t)", size=30, color=C_DIM)
        nform.move_to(DOWN * 2.3)
        self.cap("The bilinear decoder returns two rows of five weights.", Write(wform),
                 run_time=1.6)
        self.play(FadeIn(heads), LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in rows],
                                             lag_ratio=0.3), run_time=1.5)
        self.play(Create(approx), FadeIn(approx_lab), FadeIn(nform), run_time=1.2)
        self.wipe(run_time=1.0)
