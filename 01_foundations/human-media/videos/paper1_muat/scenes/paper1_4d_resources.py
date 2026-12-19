"""Section 4.4: which resources are necessary, and which suffice?

Source: the subsection "Which resources are necessary, and which suffice?" and its
table. Transcript (necessary): k observations of b bits need
k b >= ceil(log2 N_eps), where N_eps is the least number of closed balls of radius eps,
centred at allowed outputs, that cover the targets. The picture is the appendix
example f(t) = (theta_1 + ... + theta_P) t with slope in [0, 1], for which
N_eps = ceil(1 / (2 eps)) whatever P is. Dimension (necessary): for a K-dimensional
subspace of an N-dimensional weight space, some standard basis vector is at squared
distance at least 1 - K/N from it (Proposition 14), so reaching every coordinate
direction within eps needs K/N >= 1 - (eps / alpha)^2. Gates (sufficient): B
independent two-ray blocks use 2B scalar probe slots and B (7m - 1) rectifiers, two
clipping hinges, m - 1 reciprocal hinges and two sets of 3m - 1 square hinges per
block, with error at most (sum |alpha_j|) (eta + 5 / (4m^2)); for |alpha_j| <= 1 and
B eta <= eps / 2, the mesh m = 1 + ceil(sqrt(5B / (2 eps))) gives error at most eps
with at most 7B (2 + sqrt(5B / (2 eps))) gates. The rate uses the additive
decomposition and isolated block probes.

The subject marked on the bar of slopes has slope 0.6. The floor is drawn for N = 2
and K = 1, and the block count for B = 4.
"""
from paper1_kit import *

SLOPE = 0.6                               # the sum of the weights in the example
TOLERANCES = ((0.25, r"\tfrac{1}{4}"), (0.125, r"\tfrac{1}{8}"), (0.0625, r"\tfrac{1}{16}"))
BLOCKS = 4                                 # blocks drawn in the gate count
MESHES = (1, 2, 4, 8)
# The table of the subsection: resource, kind of bound, the bound, what it is about.
LEDGER = (
    ("transcript", "necessary", r"$k\,b\ \ge\ \lceil\log_2 N_\varepsilon\rceil$",
     "$k$ readings of $b$ bits each"),
    ("dimension", "necessary", r"$K/N\ \ge\ 1-(\varepsilon/\alpha)^2$",
     "a linear receiver, $K$ of $N$ coordinates"),
    ("gates", "sufficient", r"$2B$ probes,\ \ $B\,(7m-1)$ gates",
     "$B$ independent two-ray blocks"),
)


def line_basis(degrees: float) -> np.ndarray:
    """A basis (one column) of the line through the origin at this angle."""
    a = np.deg2rad(degrees)
    return np.array([[np.cos(a)], [np.sin(a)]])


def tally(label: str, value: str, color) -> VGroup:
    return VGroup(T(label, size=24, color=C_DIM), M(value, size=40, color=color)).arrange(
        DOWN, buff=0.14)


class Main(NarratedScene):
    section = "4.4"

    def construct(self):
        self.next_subsection(
            "Last question: which resources are necessary, and which suffice? The paper "
            "keeps three separate ledgers: bits, dimensions and gates.")
        self.bits()
        self.floor()
        self.gates()
        self.ledger()

    # ------------------------------------------------------- the same count, in bits
    def bits(self):
        self.beat(r"transcript: bits at resolution $\varepsilon$",
                  plain="transcript: bits at resolution epsilon")
        left, length, y, tall = -5.0, 10.0, 1.45, 0.9

        def at(slope: float) -> np.ndarray:
            return np.array([left + length * slope, y, 0.0])

        def cells(eps: float) -> VGroup:
            n, width, mids = slope_cells(eps), slope_bits(eps), slope_centers(eps)
            nearest = int(np.argmin(np.abs(mids - SLOPE)))
            out = VGroup()
            for k, mid in enumerate(mids):
                here = k == nearest
                box = Rectangle(width=length / n, height=tall, stroke_color=GREY_B,
                                stroke_width=2, fill_color=C_S if here else PANEL,
                                fill_opacity=0.35 if here else 1.0).move_to(at(mid))
                name = M(format(k, f"0{width}b"), size=30 if n <= 4 else 24,
                         color=C_S if here else C_DIM).move_to(box)
                out.add(VGroup(box, name))
            return out

        def readout(eps: float, tex: str) -> VGroup:
            row = VGroup(tally("tolerance", rf"\varepsilon={tex}", WHITE),
                         tally("cells", str(slope_cells(eps)), WHITE),
                         tally("bits to name one", str(slope_bits(eps)), C_S))
            return row.arrange(RIGHT, buff=1.4).move_to([0, -0.15, 0])

        bar = Rectangle(width=length, height=tall, stroke_color=GREY_B, stroke_width=2,
                        fill_color=PANEL, fill_opacity=1.0).move_to(at(0.5))
        ends = VGroup(M("0", size=28, color=C_DIM).next_to(at(0), DOWN, buff=tall / 2 + 0.12),
                      M("1", size=28, color=C_DIM).next_to(at(1), DOWN, buff=tall / 2 + 0.12))
        bar_lab = T("every slope the family allows", size=24, color=C_DIM)
        bar_lab.next_to(bar, UP, buff=0.5).align_to(bar, LEFT)
        subject = VGroup(
            T("the subject", size=22),
            Triangle(color=WHITE, fill_color=WHITE, fill_opacity=1.0).scale(0.11).rotate(PI),
        ).arrange(DOWN, buff=0.08)
        subject.next_to(at(SLOPE), UP, buff=tall / 2 + 0.06)

        eps, tex = TOLERANCES[0]
        grid, numbers = cells(eps), readout(eps, tex)
        formula = M(r"\text{bits needed}", "=", r"\left\lceil\log_{2}\left\lceil"
                    r"\frac{1}{2\varepsilon}\right\rceil\right\rceil", size=44)
        formula.move_to([-2.0, -1.75, 0])
        with self.voice(
            "First, bits. Suppose the decoder receives k readings of b bits each. Those "
            "bits have to name the target to within epsilon. Take a family whose only "
            "freedom is a slope between zero and one. "
            "Asking for the slope within a tolerance epsilon divides the space of "
            "possible behaviors into discrete cells. Naming which cell you're in costs "
            "bits, one, then two, then three, adding one extra bit every time you cut the "
            "tolerance in half."
        ) as v:
            v.until("Take a family whose")
            self.play(FadeIn(bar), FadeIn(ends), FadeIn(bar_lab), FadeIn(subject),
                      run_time=1.0)
            v.until("Asking for the slope")
            self.play(FadeIn(grid), FadeIn(numbers[0]), FadeIn(numbers[1]), run_time=0.9)
            v.until("costs bits")
            self.play(FadeIn(numbers[2], shift=UP * 0.1), run_time=0.6)
            for (eps, tex), cue in zip(TOLERANCES[1:], ("then two", "then three")):
                v.until(cue)
                new_grid, new_numbers = cells(eps), readout(eps, tex)
                self.play(FadeOut(grid), FadeIn(new_grid), FadeOut(numbers),
                          FadeIn(new_numbers), run_time=0.7)
                grid, numbers = new_grid, new_numbers
            v.until("adding one extra bit")
            self.play(Write(formula), run_time=1.4)

        absent = T("the number of weights does not appear", size=26, color=C_OK)
        absent.next_to(formula, RIGHT, buff=0.7)
        cover = r"$N_\varepsilon$: how many balls of radius $\varepsilon$ cover every target"
        name = lines([r"in general:\ \ $k\,b\ \ge\ \lceil\log_2 N_\varepsilon\rceil$", cover],
                     size=26, color=C_S).move_to([0, -2.9, 0])
        credit = T("covering numbers, after Kolmogorov and Tikhomirov, 1959", size=20,
                   color=GREY_C).next_to(name, DOWN, buff=0.12)
        with self.voice(
            "In general, the count is the number of balls of radius epsilon needed to "
            "cover every possible target, and k readings of b bits can name at most two "
            "to the power k b of them. Notice what is absent: the number of weights never "
            "shows up."
        ) as v:
            self.play(FadeIn(name, shift=UP * 0.12), FadeIn(credit), run_time=0.8)
            v.until("the number of weights never")
            self.play(FadeIn(absent, shift=LEFT * 0.12), run_time=0.7)
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------------------ the floor
    def floor(self):
        self.beat("dimension: a subspace floor")
        unit, center = 2.3, np.array([-3.5, -0.75, 0.0])
        theta = ValueTracker(25.0)
        targets = (np.array([1.0, 0.0]), np.array([0.0, 1.0]))
        colors = (TEAL_C, C_ALT)

        def at(p):
            return center + unit * np.array([p[0], p[1], 0.0])

        def basis():
            return line_basis(theta.get_value())

        def missed(j: int) -> float:
            return float(basis_residuals(basis())[j])

        arrows = VGroup(*[Arrow(center, at(e), buff=0, color=c, stroke_width=6,
                                tip_length=0.22) for e, c in zip(targets, colors)])
        arrow_labs = VGroup(
            T("target 1", size=22, color=colors[0]).next_to(at(targets[0]), DOWN, buff=0.2),
            T("target 2", size=22, color=colors[1]).next_to(at(targets[1]), LEFT, buff=0.2))

        def moving():
            d = basis()[:, 0]
            out = VGroup(Line(at(-1.25 * d), at(1.25 * d), color=C_W, stroke_width=5))
            for e in targets:
                foot = float(np.dot(e, d)) * d
                if np.linalg.norm(e - foot) > 0.02:
                    out.add(Line(at(e), at(foot), color=C_BAD, stroke_width=6))
            return out

        picture = always_redraw(moving)
        def place_name(m):
            return m.next_to(at(1.25 * basis()[:, 0]), RIGHT, buff=0.15)

        sub_lab = place_name(T("the subspace", size=22, color=C_W))
        sub_lab.add_updater(place_name)

        left, length, rows = 2.3, 3.9, (1.55, 0.55)
        floor_value = 1 - 1 / 2                       # 1 - K/N with K = 1, N = 2

        def bar(j: int):
            def build():
                rect = Rectangle(width=max(length * missed(j), 0.02), height=0.42,
                                 stroke_width=0, fill_color=C_BAD, fill_opacity=0.85)
                rect.move_to([left, rows[j], 0], aligned_edge=LEFT)
                num = DecimalNumber(missed(j), num_decimal_places=2, font_size=28)
                return VGroup(rect, num.next_to(rect, RIGHT, buff=0.15))
            return always_redraw(build)

        bars = VGroup(bar(0), bar(1))
        bar_labs = VGroup(*[
            T(f"target {j + 1}", size=24, color=colors[j]).move_to([left - 0.25, rows[j], 0],
                                                                   aligned_edge=RIGHT)
            for j in (0, 1)])
        bars_title = T("how much of each target the subspace misses", size=24, color=C_DIM)
        bars_title.move_to([left + length / 2 - 0.4, 2.45, 0])
        mark_x = left + length * floor_value
        floor_line = DashedLine([mark_x, rows[0] + 0.5, 0], [mark_x, rows[1] - 0.5, 0],
                                color=WHITE, stroke_width=2.5)
        floor_lab = T("the floor", size=22).next_to(floor_line, DOWN, buff=0.1)

        formula = M(r"\text{missed}", r"\ \ge\ ", r"1-\frac{K}{N}", size=48)
        formula.move_to([left + length / 2 - 0.4, -1.75, 0])
        frame = boxed(formula, buff=0.25)
        here = T("here $K = 1$ and $N = 2$; Proposition 14", size=22, color=C_DIM)
        here.next_to(frame, DOWN, buff=0.2)

        with self.voice(
            "Second, dimensions. Suppose the decoder only writes K coordinates of an N "
            "dimensional weight space, a shared subspace. Then there is always some unit "
            "target direction that is missed by at least one minus K over N of its squared "
            "length."
        ) as v:
            self.play(FadeIn(arrows), FadeIn(arrow_labs), FadeIn(picture), FadeIn(sub_lab),
                      run_time=1.0)
            v.until("Suppose the decoder only writes")
            self.play(FadeIn(bars_title), FadeIn(bars), FadeIn(bar_labs), run_time=0.9)
            v.until("there is always some")
            self.play(Write(formula), run_time=1.3)
            self.play(Create(frame), FadeIn(here), Create(floor_line), FadeIn(floor_lab),
                      run_time=0.9)

        with self.voice(
            "No matter how cleverly you rotate that subspace, whatever you gain in one "
            "direction you inevitably give up in another."
        ) as v:
            self.play(theta.animate.set_value(72.0), run_time=2.4)
            self.play(theta.animate.set_value(45.0), run_time=1.6)

        asks = VGroup(chip("which targets?", color=C_S, size=28, pad=0.6, height=0.8),
                      chip("in which coordinates?", color=C_S, size=28, pad=0.6, height=0.8))
        asks.arrange(RIGHT, buff=0.5).move_to([3.3, -3.3, 0])
        with self.voice(
            "So a shared subspace only buys you real compression for targets that "
            "genuinely stay near it. Any claim of that sort has to specify which family of "
            "models it covers, and in which coordinates."
        ) as v:
            self.play(FadeOut(here), run_time=0.4)
            v.until("which family of models")
            self.play(FadeIn(asks[0], shift=UP * 0.12), run_time=0.6)
            v.until("and in which coordinates")
            self.play(FadeIn(asks[1], shift=UP * 0.12), run_time=0.6)
        for m in (picture, sub_lab, *bars):
            m.clear_updaters()
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------------- counting the gates
    def gates(self):
        self.beat("gates: independent two-ray blocks")
        mesh = ValueTracker(1.0)

        def m() -> int:
            return round(mesh.get_value())

        parts = (("clipping", lambda: 2, "2"), ("reciprocal", lambda: m() - 1, "m-1"),
                 ("squaring, twice", lambda: 2 * (3 * m() - 1), "2\\,(3m-1)"))
        cols = (-4.9, -2.2, 0.5)
        top = 1.75
        cards = VGroup()
        for x, (name, count, tex) in zip(cols, parts):
            box = card(2.4, 1.9).move_to([x, top - 0.55, 0])
            head = T(name, size=24).move_to(box.get_top() + DOWN * 0.34)
            rule = M(tex, size=30, color=C_DIM).move_to(box.get_center() + UP * 0.02)
            num = live_number(count, places=0, size=36, color=C_W)
            num.add_updater(lambda d, b=box: d.move_to(b.get_bottom() + UP * 0.38))
            num.move_to(box.get_bottom() + UP * 0.38)
            cards.add(VGroup(box, head, rule, num))
        total_box = card(3.0, 1.9, color=C_W, stroke=2.5).move_to([4.3, top - 0.55, 0])
        total_num = live_number(lambda: block_gates(m()), places=0, size=40, color=C_W)
        total_num.add_updater(lambda d: d.move_to(total_box.get_bottom() + UP * 0.4))
        total_num.move_to(total_box.get_bottom() + UP * 0.4)
        total = VGroup(total_box,
                       T("gates per block", size=24).move_to(total_box.get_top() + DOWN * 0.34),
                       M("7m-1", size=34).move_to(total_box.get_center() + UP * 0.02), total_num)
        row = top - 0.55
        plus = VGroup(M("+", size=36, color=C_DIM).move_to([(cols[0] + cols[1]) / 2, row, 0]),
                      M("+", size=36, color=C_DIM).move_to([(cols[1] + cols[2]) / 2, row, 0]),
                      M("=", size=36, color=C_DIM).move_to([2.25, row, 0]))
        mesh_note = VGroup(T("pieces per unit: $m=$", size=24, color=C_DIM),
                           live_number(lambda: float(m()), places=0, size=30))
        mesh_note.arrange(RIGHT, buff=0.12).move_to([0, 2.55, 0])

        blocks = VGroup(*[VGroup(card(1.15, 0.8, color=C_W),
                                 net_icon(width=0.6, height=0.4, node=0.04))
                          for _ in range(BLOCKS)])
        for one in blocks:
            one[1].move_to(one[0])
        blocks.arrange(RIGHT, buff=0.25).move_to([-3.95, -1.35, 0])
        blocks_lab = T("$B$ independent blocks, two probes each", size=22, color=C_DIM)
        blocks_lab.next_to(blocks, DOWN, buff=0.16)
        counts = VGroup(
            VGroup(T("probe slots", size=24, color=C_S), M("2B", size=34, color=C_S)),
            VGroup(T("gates", size=24, color=C_W), M("B\\,(7m-1)", size=34, color=C_W)),
            VGroup(T("error at most", size=24, color=C_BAD),
                   M(r"\Bigl(\sum_j|\alpha_j|\Bigr)\Bigl(\eta+\frac{5}{4m^{2}}\Bigr)", size=30,
                     color=C_BAD)))
        for one in counts:
            one.arrange(DOWN, buff=0.14)
        counts.arrange(RIGHT, buff=0.5).move_to([2.9, -1.45, 0])
        rate = T(r"for tolerance $\varepsilon$:\ \ at most "
                 r"$7B\bigl(2+\sqrt{5B/(2\varepsilon)}\bigr)$ gates", size=28)
        rate.move_to([-1.9, -3.0, 0])
        fine = lines(["uses independent blocks and separate probes:",
                      "compactness alone gives neither"], size=22, color=C_BAD, edge=LEFT)
        fine.next_to(rate, RIGHT, buff=0.5)

        with self.voice(
            "Third, gates, and here the paper gives a budget that suffices. The decoder "
            "of theorem two is built from ReLU hinges, and they can be counted: two for "
            "clipping, m minus one for the reciprocal, and two sets of three m minus one "
            "for squaring. Seven m minus one gates per block."
        ) as v:
            self.play(FadeIn(mesh_note), run_time=0.6)
            for cue, k in (("two for clipping", 0), ("m minus one for the reciprocal", 1),
                           ("and two sets of", 2)):
                v.until(cue)
                extra = [FadeIn(plus[k - 1])] if k else []
                self.play(FadeIn(cards[k], shift=UP * 0.1), *extra, run_time=0.7)
            v.until("Seven m minus one")
            self.play(FadeIn(plus[2]), FadeIn(total, shift=UP * 0.1), run_time=0.8)
            for value in MESHES[1:]:
                self.play(mesh.animate.set_value(float(value)), run_time=0.5)
                self.wait(0.25)

        with self.voice(
            "Put B independent blocks side by side, each with its own two probes. That "
            "takes two B probe slots and B times seven m minus one gates, and the errors "
            "simply add. To reach a tolerance epsilon, the number of gates grows like B "
            "times the square root of B over epsilon."
        ) as v:
            v.until("Put B independent blocks")
            self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.1) for b in blocks], lag_ratio=0.2),
                      FadeIn(blocks_lab), run_time=1.1)
            v.until("two B probe slots")
            self.play(FadeIn(counts[0], shift=UP * 0.1), run_time=0.6)
            v.until("and B times seven")
            self.play(FadeIn(counts[1], shift=UP * 0.1), run_time=0.6)
            v.until("and the errors simply add")
            self.play(FadeIn(counts[2], shift=UP * 0.1), run_time=0.7)
            v.until("To reach a tolerance")
            self.play(Write(rate), run_time=1.4)

        with self.voice(
            "But read the fine print. That rate leans on the blocks being independent and "
            "separately probed. Compactness alone gives you neither."
        ) as v:
            v.until("That rate leans on")
            self.play(FadeIn(fine, shift=LEFT * 0.1), run_time=0.8)
        for mob in (cards, total, mesh_note):
            for sub in mob.get_family():
                sub.clear_updaters()
        self.wait(0.3)
        self.wipe()

    # ------------------------------------------------------------- the three counts
    def ledger(self):
        self.beat("the three counts, side by side")
        cols = (-6.2, -3.8, -1.6, 2.4)
        top = 1.9
        heads = VGroup(*[T(text, size=22, color=GREY_C).move_to([x, top, 0], aligned_edge=LEFT)
                         for x, text in zip(cols, ("resource", "kind", "bound",
                                                   "what it counts"))])
        rule = Line([-6.4, top - 0.38, 0], [6.4, top - 0.38, 0], color=GREY_B, stroke_width=2)
        rows = VGroup()
        for k, (name, kind, bound, what) in enumerate(LEDGER):
            y = top - 1.15 - 1.15 * k
            ink = C_BAD if kind == "necessary" else C_OK
            row = VGroup(
                T(name, size=28).move_to([cols[0], y, 0], aligned_edge=LEFT),
                T(kind, size=24, color=ink).move_to([cols[1], y, 0], aligned_edge=LEFT),
                T(bound, size=28, color=ink).move_to([cols[2], y, 0], aligned_edge=LEFT),
                T(what, size=22, color=C_DIM).move_to([cols[3], y, 0], aligned_edge=LEFT),
                Line([-6.4, y - 0.57, 0], [6.4, y - 0.57, 0], color=GREY_E, stroke_width=1))
            rows.add(row)
        apart = T("three different objects, three separate counts", size=26, color=C_S)
        apart.move_to([0, -2.9, 0])

        with self.voice(
            "So the ledger has three lines. Two are floors that no method can beat: "
            "enough bits to name the target, and enough dimensions to reach it. The third "
            "is a budget that provably suffices for independent blocks. They count "
            "different things, and the paper keeps them apart."
        ) as v:
            self.play(FadeIn(heads), Create(rule), run_time=0.8)
            v.until("enough bits to name")
            self.play(FadeIn(rows[0], shift=UP * 0.1), run_time=0.7)
            v.until("and enough dimensions")
            self.play(FadeIn(rows[1], shift=UP * 0.1), run_time=0.7)
            v.until("The third is a budget")
            self.play(FadeIn(rows[2], shift=UP * 0.1), run_time=0.7)
            v.until("They count different things")
            self.play(FadeIn(apart, shift=UP * 0.1), run_time=0.7)
        self.wait(0.5)
        self.leave()
