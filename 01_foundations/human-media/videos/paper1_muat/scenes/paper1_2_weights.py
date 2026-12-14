"""Section 2.1: why raw weights mislead.

Source: the subsection "Why Raw Weights Mislead". Proposition (ordering a pair): the
two orderings of the exact bilinear rows realize the same function, and their entrywise
mean realizes zero at the zero matrix with unit scalar, where the target is 1/2. Then
the scaling paragraph: replacing (a, b, c) by (s a, s b, c / s) preserves every output
and the balanced energy, while the raw squared sum s^2 + s^-2 is unbounded.

The paragraphs "Sign and scaling fibers", "Gaussian gating" and "Change of basis in
attention logits" give the four cases of the comparison scene. For v tanh(w x) the
sign flip keeps every output and the midpoint of the two weight pairs realizes zero.
For the sigmoid and Gaussian linear units the rescaling is not exact, and the change
|act(a x) / a - act(x)| is at most (4 / b) exp(-b x / 2) with b = min(a, 1), drawn
here for a = 2. Replacing (W_Q, W_K) by (W_Q M, W_K M^-T) keeps every attention logit.

The opening network with two hidden units is an illustration of the same symmetry:
exchanging the units permutes the weight array and leaves every output alone. The
rows after it are drawn for the subject u = v = 1/2, and the curves are the outputs
along the line of inputs with the zero matrix and scalar t.
"""
from paper1_kit import *

COEFFS = bil_coeffs(0.5, 0.5)
PLUS, MINUS = TEAL_C, C_ALT
UNITS = {"A": (1.5, -0.3, 0.8), "B": (-1.0, 0.7, 0.6)}   # (in, bias, out) per hidden unit
UNIT_COLOR = {"A": TEAL_C, "B": C_ALT}


def output(t: float, last: float = 1.0) -> float:
    """Output at the zero matrix and scalar t, for rows ending in +last and -last."""
    return bil_value(COEFFS, np.zeros(4), t, last)


def two_unit(x: float) -> float:
    """The network of the opening scene: two ReLU units on one input."""
    return sum(o * relu(w * x + b) for w, b, o in UNITS.values())


def array_rows(lasts, center) -> VGroup:
    """Two rows of five weights. `lasts` gives the final entry of each row."""
    w, h = 0.64, 0.54
    rows = VGroup()
    for i, last in enumerate(lasts):
        tint = PLUS if last > 0 else MINUS if last < 0 else C_BAD
        cells, nums = VGroup(), VGroup()
        for j, value in enumerate([*COEFFS, last]):
            end = j == 4
            cell = Rectangle(width=w, height=h, stroke_color=tint if end else GREY_D,
                             stroke_width=2.5 if end else 1.5,
                             fill_color=tint if end else PANEL,
                             fill_opacity=0.3 if end else 1.0)
            cell.move_to(center + np.array([(j - 2) * w, (0.5 - i) * h, 0.0]))
            text = (f"{value:+g}" if value else "0") if end else f"{value:g}"
            nums.add(M(text, size=24, color=WHITE if end else C_DIM).move_to(cell))
            cells.add(cell)
        rows.add(VGroup(cells, nums))
    return rows


class Main(NarratedScene):
    section = "2.1"

    def construct(self):
        self.enter_section(
            "Section two: observing a model from the outside. Just as the Yoneda lemma "
            "identifies a mathematical object purely through incoming probes without "
            "opening it, meta universal approximation lets you pin down what a neural "
            "network does purely from its probe activations. First let's see why internal "
            "weights act like arbitrary coordinates that mislead us, and then the exact "
            "conditions under which external probes are enough.", after="1")
        self.swap()
        self.average()
        self.rescale()
        self.fibers()
        self.answer()

    # ------------------------------------------------- one function, two weight arrays
    def swap(self):
        self.beat("one function, many weight arrays")
        dy = -0.8
        pin, pout = np.array([-6.1, 0.55 + dy, 0]), np.array([-3.3, 0.55 + dy, 0])
        spot = {"A": np.array([-4.7, 1.55 + dy, 0]), "B": np.array([-4.7, -0.45 + dy, 0])}
        hid = {k: Circle(radius=0.27, stroke_color=UNIT_COLOR[k], stroke_width=3,
                         fill_color=UNIT_COLOR[k], fill_opacity=0.4).move_to(spot[k])
               for k in UNITS}
        ends = VGroup(*[Circle(radius=0.2, stroke_color=WHITE, stroke_width=2.5,
                               fill_color=BG, fill_opacity=1.0).move_to(p) for p in (pin, pout)])
        end_labs = VGroup(T("input", size=22, color=C_DIM).next_to(ends[0], DOWN, buff=0.15),
                          T("output", size=22, color=C_DIM).next_to(ends[1], DOWN, buff=0.15))
        edges = always_redraw(lambda: VGroup(*[
            Line(end, hid[k].get_center(), buff=0.27, color=UNIT_COLOR[k], stroke_width=3)
            for k in UNITS for end in (pin, pout)
        ]))

        cols = (-1.55, -0.45, 0.65)
        row_y = {"A": 1.0 + dy, "B": 0.1 + dy}

        def row(key):
            box = RoundedRectangle(width=3.5, height=0.72, corner_radius=0.1,
                                   stroke_color=UNIT_COLOR[key], stroke_width=2,
                                   fill_color=UNIT_COLOR[key], fill_opacity=0.14)
            box.move_to([-0.45, 0, 0])
            nums = VGroup(*[M(f"{val:g}", size=32).move_to([x, 0, 0])
                            for x, val in zip(cols, UNITS[key])])
            return VGroup(box, nums).shift(UP * row_y[key])

        rows = {k: row(k) for k in UNITS}
        head = VGroup(*[T(name, size=22, color=C_DIM).move_to([x, 1.72 + dy, 0])
                        for x, name in zip(cols, ("in", "bias", "out"))])
        array_lab = T("weight array", size=26, color=C_DIM).move_to([-0.45, 2.4 + dy, 0])
        changed = T("changed", size=24, color=C_BAD).move_to([-0.45, -0.75 + dy, 0])

        ax = axes([0, 1, 0.5], [0, 1, 0.5], 3.7, 2.5, places=1, xplaces=1)
        ax.move_to(RIGHT * 4.45 + UP * 0.25)
        curve = polyline(ax, [(x, two_unit(x)) for x in (0.0, 0.2, 0.7, 1.0)], color=WHITE,
                         stroke_width=4)
        probes = VGroup(*[Dot(ax.c2p(x, two_unit(x)), radius=0.09, color=C_S).set_z_index(3)
                          for x in (0.1, 0.9)])
        fn_lab = T("the function", size=26, color=C_DIM).next_to(ax, UP, buff=0.42)
        same = T("unchanged", size=24, color=C_OK).next_to(ax, DOWN, buff=0.42)
        reads = T(f"readings: {two_unit(0.1):.2f} and {two_unit(0.9):.2f}", size=24, color=C_S)
        reads.next_to(same, DOWN, buff=0.2)

        with self.voice(
            "External probes give us a coordinate-free Yoneda view of any model. To see "
            "why we need that instead of handing the decoder the subject's raw weights, "
            "notice that many different internal weight representations can implement the "
            "exact same function, the same arrow from our grid. Simply swap two hidden "
            "units, and the weight array changes."
        ) as v:
            v.until("give us a coordinate-free")
            self.play(FadeIn(ends), FadeIn(end_labs), FadeIn(hid["A"]), FadeIn(hid["B"]),
                      FadeIn(edges), run_time=0.9)
            v.until("the subject's raw weights")
            self.play(FadeIn(array_lab), FadeIn(head), FadeIn(rows["A"], shift=UP * 0.1),
                      FadeIn(rows["B"], shift=UP * 0.1), run_time=0.9)
            v.until("the exact same function")
            self.play(Create(ax), Create(curve), FadeIn(fn_lab), run_time=1.1)
            v.until("Simply swap")
            self.play(
                hid["A"].animate(path_arc=PI * 0.7).move_to(spot["B"]),
                hid["B"].animate(path_arc=PI * 0.7).move_to(spot["A"]),
                rows["A"].animate(path_arc=PI * 0.5).shift(DOWN * 0.9),
                rows["B"].animate(path_arc=PI * 0.5).shift(UP * 0.9),
                run_time=2.0)
            self.play(FadeIn(changed), run_time=0.5)

        with self.voice(
            "Yet the function itself hasn't budged at all, and every probe reading stays "
            "completely identical."
        ) as v:
            flash = curve.copy().set_color(C_OK).set_stroke(width=8)
            self.play(ShowPassingFlash(flash, time_width=0.5), FadeIn(same), run_time=1.4)
            v.until("and every probe reading")
            self.play(FadeIn(probes, scale=2.0), FadeIn(reads), run_time=0.8)
            self.play(Indicate(probes, color=C_S, scale_factor=1.5), run_time=0.9)
        edges.clear_updaters()
        self.wipe(run_time=0.8)

    # ------------------------------------------------- the mean of two right answers
    def average(self):
        self.beat("Proposition: ordering a pair")
        x = -4.3
        one = array_rows((1, -1), np.array([x, 1.75, 0]))
        two = array_rows((-1, 1), np.array([x, -1.95, 0]))
        mean_last = mean_of_orderings(COEFFS)[1]
        mean = array_rows((mean_last, mean_last), np.array([x, -0.1, 0]))
        names = VGroup(
            T("one ordering", size=24, color=C_DIM).next_to(one, UP, buff=0.16),
            T("their average", size=24, color=C_BAD).next_to(mean, UP, buff=0.16),
            T("the other ordering", size=24, color=C_DIM).next_to(two, DOWN, buff=0.16),
        )
        ticks = VGroup(*[T(r"$\checkmark$", size=40, color=C_OK).next_to(arr, RIGHT, buff=0.3)
                         for arr in (one, two)])
        wrong = T(r"$\times$", size=44, color=C_BAD).next_to(mean, RIGHT, buff=0.3)

        ax = axes([-1, 1, 0.5], [0, 0.6, 0.25], 5.8, 3.3, places=2, xplaces=1)
        ax.move_to([3.4, 0.35, 0])
        title = T("output of the network", size=24, color=C_DIM).next_to(ax, UP, buff=0.3)
        ts = (-1.0, 0.0, 1.0)
        vee = polyline(ax, [(t, output(t)) for t in ts], color=WHITE, stroke_width=5)
        ramps = VGroup(
            polyline(ax, [(t, 0.5 * relu(t)) for t in ts], color=PLUS, stroke_width=2.5),
            polyline(ax, [(t, 0.5 * relu(-t)) for t in ts], color=MINUS, stroke_width=2.5),
        )
        flat = polyline(ax, [(t, output(t, mean_last)) for t in ts], color=C_BAD,
                        stroke_width=5)
        gap = DoubleArrow(ax.c2p(1, output(1, mean_last)), ax.c2p(1, output(1)), buff=0.04,
                          color=C_BAD, stroke_width=3, tip_length=0.15,
                          max_tip_length_to_length_ratio=0.2)
        gap_lab = M(rf"\text{{off by }}{output(1) - output(1, mean_last):g}", size=28,
                    color=C_BAD).next_to(ax.c2p(1, output(1)), UP, buff=0.18).shift(LEFT * 0.4)
        vee_lab = T("both orderings", size=22).move_to(ax.c2p(0.07, 0.43), aligned_edge=LEFT)
        flat_lab = T("the average", size=22, color=C_BAD).next_to(ax.c2p(0, 0), DOWN,
                                                                  buff=0.6)

        with self.voice(
            "That means a single function can hide behind many completely different weight "
            "arrays. Here are two different arrays for the exact same function, just "
            "listing the same pair of hidden units in opposite order."
        ) as v:
            self.play(Create(ax), FadeIn(title), run_time=0.9)
            self.play(Create(ramps[0]), Create(ramps[1]), run_time=0.9)
            self.play(Create(vee), run_time=0.9)
            v.until("Here are two")
            self.play(FadeIn(one, shift=RIGHT * 0.15), FadeIn(names[0]), run_time=0.8)
            v.until("just listing")
            self.play(TransformFromCopy(one[0], two[1], path_arc=-PI * 0.35),
                      TransformFromCopy(one[1], two[0], path_arc=-PI * 0.35),
                      FadeIn(names[2]), run_time=1.5)

        with self.voice(
            "Both arrays are one hundred percent exact. So what happens if we average them "
            "entry by entry, landing right at the midpoint between them in weight space?"
        ) as v:
            self.play(FadeIn(ticks, scale=1.4), FadeIn(vee_lab), run_time=0.8)
            v.until("average them entry")
            twin = mean.copy()
            self.play(ReplacementTransform(one.copy(), mean),
                      ReplacementTransform(two.copy(), twin), FadeIn(names[1]),
                      run_time=1.6)
            self.remove(twin)
            self.play(Indicate(VGroup(mean[0][1][4], mean[1][1][4]), color=C_BAD,
                               scale_factor=1.5), run_time=1.0)

        with self.voice(
            "The function breaks completely. That sharp V collapses into a flat line, so "
            "the exact midpoint of two perfect answers turns out to be completely wrong."
        ) as v:
            self.play(FadeOut(ramps), ReplacementTransform(vee.copy(), flat),
                      FadeIn(flat_lab), run_time=1.5)
            v.until("so the exact midpoint")
            self.play(GrowFromCenter(gap), FadeIn(gap_lab), FadeIn(wrong, scale=1.4),
                      run_time=0.9)
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------------ the scaling symmetry
    def rescale(self):
        self.beat("sign and scaling fibers")
        s = ValueTracker(1.0)
        y = 1.35
        spots = [np.array([x, y, 0.0]) for x in (-6.0, -4.0, -2.0)]
        ends = VGroup(*[Circle(radius=0.2, stroke_color=WHITE, stroke_width=2.5,
                               fill_color=BG, fill_opacity=1.0).move_to(p)
                        for p in (spots[0], spots[2])])
        unit = Circle(radius=0.3, stroke_color=C_W, stroke_width=3, fill_color=C_W,
                      fill_opacity=0.4).move_to(spots[1])
        unit_lab = T("ReLU unit", size=20, color=C_DIM).next_to(unit, DOWN, buff=0.4)

        def edge(a, b, weight):
            return Line(a, b, buff=0.32, color=C_W, stroke_width=1.5 + 2.2 * weight)

        edges = always_redraw(lambda: VGroup(
            edge(spots[0], spots[1], s.get_value()),
            edge(spots[1], spots[2], 1 / s.get_value())))

        def pinned(fn, where):
            num = live_number(fn, places=2, size=30, color=C_W)
            num.add_updater(lambda d: d.move_to(where))
            return num.move_to(where)

        w_in = pinned(s.get_value, (spots[0] + spots[1]) / 2 + UP * 0.45)
        w_out = pinned(lambda: 1 / s.get_value(), (spots[1] + spots[2]) / 2 + UP * 0.45)
        tags = VGroup(
            T("weight in", size=20, color=C_DIM).move_to((spots[0] + spots[1]) / 2 + UP * 0.95),
            T("weight out", size=20, color=C_DIM).move_to((spots[1] + spots[2]) / 2 + UP * 0.95))

        ax = axes([-1, 1, 1], [0, 1, 1], 4.4, 2.3, numbers=False).move_to([3.7, 1.3, 0])
        curve = always_redraw(lambda: polyline(
            ax, [(x, float(rescaled_unit(s.get_value(), x))) for x in (-1.0, 0.0, 1.0)],
            color=WHITE, stroke_width=5))
        fn_lab = T("the function", size=24, color=C_DIM).next_to(ax, UP, buff=0.25)
        same = T("unchanged", size=24, color=C_OK).next_to(ax, DOWN, buff=0.25)

        left, unit_len, heights = -1.3, 0.44, (-1.55, -2.6)

        def bar(fn, y_at, color):
            def build():
                rect = Rectangle(width=max(unit_len * fn(), 0.02), height=0.36,
                                 stroke_width=0, fill_color=color, fill_opacity=0.85)
                rect.move_to([left, y_at, 0], aligned_edge=LEFT)
                num = DecimalNumber(fn(), num_decimal_places=2, font_size=28, color=color)
                return VGroup(rect, num.next_to(rect, RIGHT, buff=0.18))
            return always_redraw(build)

        raw_bar = bar(lambda: raw_size(s.get_value()), heights[0], C_W)
        bal_bar = bar(lambda: balanced_energy(s.get_value(), 0.0, 1 / s.get_value()),
                      heights[1], C_OK)
        bar_labs = VGroup(
            lines(["raw size of the weights", "(sum of their squares)"], size=24,
                  edge=RIGHT).move_to([left - 0.35, heights[0], 0], aligned_edge=RIGHT),
            lines(["a balanced measure", "(in times out, squared)"], size=24,
                  edge=RIGHT).move_to([left - 0.35, heights[1], 0], aligned_edge=RIGHT))

        with self.voice(
            "And there's a second symmetry, which is continuous. If you scale up the "
            "weight entering a ReLU unit and scale down the weight leaving it by the same "
            "factor, the network's output doesn't change by a hair."
        ) as v:
            self.play(FadeIn(ends), FadeIn(unit), FadeIn(unit_lab), FadeIn(edges),
                      FadeIn(tags), FadeIn(w_in), FadeIn(w_out), run_time=0.9)
            self.play(Create(ax), FadeIn(fn_lab), FadeIn(curve), run_time=0.9)
            v.until("If you scale up")
            self.play(s.animate.set_value(3.0), run_time=2.6)
            v.until("the network's output")
            self.play(FadeIn(same), run_time=0.5)
            self.play(s.animate.set_value(1.0), run_time=1.4)

        with self.voice(
            "Meanwhile, the raw size of those weights can blow up without bound. Any "
            "method that compares, averages, or penalizes raw weight values is immediately "
            "tripped up by this."
        ) as v:
            self.play(FadeIn(raw_bar), FadeIn(bal_bar), FadeIn(bar_labs), run_time=0.8)
            self.play(s.animate.set_value(4.0), run_time=v.left() * 0.55)
        for m in (edges, curve, raw_bar, bal_bar, w_in, w_out):
            m.clear_updaters()
        self.wipe()

    # ------------------------------------------- the symmetry depends on the activation
    def fibers(self):
        self.beat("fibers for tanh, GELU, SiLU and attention")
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
            "The exact symmetries depend on the activation function, and we work through "
            "four key cases. For hyperbolic tangent units, flipping the signs of the "
            "weights on both sides of a neuron leaves the function untouched, even though "
            "averaging those two valid settings gives you the zero function."
        ) as v:
            self.play(FadeIn(head), LaggedStart(*[FadeIn(f[0]) for f in frames],
                                                 lag_ratio=0.2), run_time=1.2)
            v.until("For hyperbolic tangent")
            self.play(FadeIn(frames[0][1]), Create(base(xs[0])), Create(tanh_one),
                      run_time=1.0)
            v.until("flipping the signs")
            self.play(Create(tanh_two), FadeIn(tanh_notes[0]), run_time=1.0)
            v.until("even though averaging")
            self.play(ReplacementTransform(tanh_one.copy(), tanh_mid), FadeIn(tanh_notes[1]),
                      run_time=1.1)

        with self.voice(
            "For ReLU units, the rescaling symmetry is exact, just as we saw. For smooth "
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
    def answer(self):
        self.beat("compare by behavior, write one representative")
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
            "Our answer follows the Yoneda playbook in two steps. First, we identify "
            "networks through their external probe behavior, which automatically quotients "
            "out all of those internal weight symmetries. Second, whenever we do need to "
            "write weights out, we fix one canonical representative by an explicit rule "
            "and measure error on the function itself, never on the raw array."
        ) as v:
            v.until("First, we identify")
            self.play(FadeIn(compare, shift=UP * 0.15), run_time=0.9)
            v.until("Second, whenever")
            self.play(FadeIn(write, shift=UP * 0.15), run_time=0.9)
        self.wait(0.3)
        self.leave(stay=True)
