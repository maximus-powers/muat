"""Part 3: why raw weights mislead.

Source: the section "Choosing representatives". Proposition (ordering a pair): the two
orderings of the exact bilinear rows realize the same function, and their entrywise
mean realizes zero at the zero matrix with unit scalar, where the target is 1/2. Then
the scaling paragraph: replacing (a, b, c) by (s a, s b, c / s) preserves every output
and the balanced energy, while the raw squared sum s^2 + s^-2 is unbounded.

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
    def construct(self):
        self.chapter(3, "Why raw weights mislead")
        self.swap()
        self.average()
        self.rescale()
        self.answer()

    # ------------------------------------------------- one function, two weight arrays
    def swap(self):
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
            "Next, the writing step, and a trap that catches many methods. Raw weights "
            "are a poor description of what a network does. Swap two hidden units, and "
            "the weight array changes."
        ) as v:
            v.until(0.12)
            self.play(FadeIn(ends), FadeIn(end_labs), FadeIn(hid["A"]), FadeIn(hid["B"]),
                      FadeIn(edges), run_time=0.9)
            self.play(FadeIn(array_lab), FadeIn(head), FadeIn(rows["A"], shift=UP * 0.1),
                      FadeIn(rows["B"], shift=UP * 0.1), run_time=0.9)
            self.play(Create(ax), Create(curve), FadeIn(fn_lab), run_time=1.1)
            v.until(0.66)
            self.play(
                hid["A"].animate(path_arc=PI * 0.7).move_to(spot["B"]),
                hid["B"].animate(path_arc=PI * 0.7).move_to(spot["A"]),
                rows["A"].animate(path_arc=PI * 0.5).shift(DOWN * 0.9),
                rows["B"].animate(path_arc=PI * 0.5).shift(UP * 0.9),
                run_time=2.0)
            self.play(FadeIn(changed), run_time=0.5)

        with self.voice(
            "The function does not change at all, and neither do the probe readings."
        ) as v:
            flash = curve.copy().set_color(C_OK).set_stroke(width=8)
            self.play(ShowPassingFlash(flash, time_width=0.5), FadeIn(same), run_time=1.4)
            v.until(0.5)
            self.play(FadeIn(probes, scale=2.0), FadeIn(reads), run_time=0.8)
            self.play(Indicate(probes, color=C_S, scale_factor=1.5), run_time=0.9)
        edges.clear_updaters()
        self.wipe(run_time=0.8)

    # ------------------------------------------------- the mean of two right answers
    def average(self):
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
            "So one function can have several correct weight arrays. Here are two for "
            "the same function: the same pair of hidden units, listed in opposite orders."
        ) as v:
            self.play(Create(ax), FadeIn(title), run_time=0.9)
            self.play(Create(ramps[0]), Create(ramps[1]), run_time=0.9)
            self.play(Create(vee), run_time=0.9)
            v.until(0.45)
            self.play(FadeIn(one, shift=RIGHT * 0.15), FadeIn(names[0]), run_time=0.8)
            v.until(0.74)
            self.play(TransformFromCopy(one[0], two[1], path_arc=-PI * 0.35),
                      TransformFromCopy(one[1], two[0], path_arc=-PI * 0.35),
                      FadeIn(names[2]), run_time=1.5)

        with self.voice(
            "Both are exactly right. So take their average, entry by entry. In weight "
            "space it sits as close as possible to both."
        ) as v:
            self.play(FadeIn(ticks, scale=1.4), FadeIn(vee_lab), run_time=0.8)
            v.until(0.3)
            twin = mean.copy()
            self.play(ReplacementTransform(one.copy(), mean),
                      ReplacementTransform(two.copy(), twin), FadeIn(names[1]),
                      run_time=1.6)
            self.remove(twin)
            self.play(Indicate(VGroup(mean[0][1][4], mean[1][1][4]), color=C_BAD,
                               scale_factor=1.5), run_time=1.0)

        with self.voice(
            "And it computes a different function. The V has collapsed to a flat line. "
            "The midpoint of two correct answers is a wrong answer."
        ) as v:
            self.play(FadeOut(ramps), ReplacementTransform(vee.copy(), flat),
                      FadeIn(flat_lab), run_time=1.5)
            v.until(0.5)
            self.play(GrowFromCenter(gap), FadeIn(gap_lab), FadeIn(wrong, scale=1.4),
                      run_time=0.9)
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------------ the scaling symmetry
    def rescale(self):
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
            "There is a second symmetry, and this one is continuous. Scale up the weight "
            "going into a ReLU unit, scale down the weight coming out, and the function "
            "is untouched."
        ) as v:
            self.play(FadeIn(ends), FadeIn(unit), FadeIn(unit_lab), FadeIn(edges),
                      FadeIn(tags), FadeIn(w_in), FadeIn(w_out), run_time=0.9)
            self.play(Create(ax), FadeIn(fn_lab), FadeIn(curve), run_time=0.9)
            v.until(0.32)
            self.play(s.animate.set_value(3.0), run_time=2.6)
            v.until(0.8)
            self.play(FadeIn(same), run_time=0.5)
            self.play(s.animate.set_value(1.0), run_time=1.4)

        with self.voice(
            "Meanwhile the raw size of the weights grows without limit. Anything that "
            "measures, averages, or penalizes raw weights is exposed to this."
        ) as v:
            self.play(FadeIn(raw_bar), FadeIn(bal_bar), FadeIn(bar_labs), run_time=0.8)
            self.play(s.animate.set_value(4.0), run_time=v.left() * 0.55)
        for m in (edges, curve, raw_bar, bal_bar, w_in, w_out):
            m.clear_updaters()
        self.wipe()

    # ----------------------------------------------------------- what the paper does
    def answer(self):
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
            "The paper's answer has two parts. Compare networks by their behavior, "
            "which is immune by construction. And when weights have to be written, fix "
            "one representative by an explicit rule, and measure the error on the "
            "function, not on the array."
        ) as v:
            v.until(0.18)
            self.play(FadeIn(compare, shift=UP * 0.15), run_time=0.9)
            v.until(0.5)
            self.play(FadeIn(write, shift=UP * 0.15), run_time=0.9)
        self.wait(0.3)
        self.wipe(run_time=0.9)
