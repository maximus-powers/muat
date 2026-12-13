"""Part 6: shared subspaces and cost.

Source: the section "Approximation and cost on a weight subspace". Proposition (a
subspace floor): for a K-dimensional subspace of an N-dimensional weight space, some
standard basis vector is at squared distance at least 1 - K/N from it. The break-even
condition: a setup cost A and a later cost c0 per use beat a direct cost b per use
exactly when b > c0 and the number of uses exceeds A / (b - c0).

The cloud of models in the first scene and the cost lines in the last one are
schematic. The floor is drawn for N = 2 and K = 1.
"""
from paper1_kit import *

SETUP, DIRECT, LATER = 3.0, 1.0, 0.25    # schematic costs for the last chart


def line_basis(degrees: float) -> np.ndarray:
    """A basis (one column) of the line through the origin at this angle."""
    a = np.deg2rad(degrees)
    return np.array([[np.cos(a)], [np.sin(a)]])


class Main(NarratedScene):
    def construct(self):
        self.chapter(6, "Shared subspaces and cost")
        self.shared()
        self.floor()
        self.economics()

    # ------------------------------------------------------------- the hypothesis
    def shared(self):
        center, tilt = np.array([-3.4, -0.25, 0.0]), np.deg2rad(28)
        along = np.array([np.cos(tilt), np.sin(tilt), 0.0])
        across = np.array([-np.sin(tilt), np.cos(tilt), 0.0])
        frame = VGroup(Line(center + LEFT * 2.7, center + RIGHT * 2.7, color=GREY_D,
                            stroke_width=2),
                       Line(center + DOWN * 2.3, center + UP * 2.3, color=GREY_D,
                            stroke_width=2))
        rng = np.random.default_rng(5)
        cloud = VGroup(*[
            Dot(center + a * along + b * across, radius=0.065, color=WHITE)
            for a, b in zip(rng.uniform(-2.3, 2.3, 28), rng.normal(0, 0.14, 28))
        ])
        sub = Line(center - 2.8 * along, center + 2.8 * along, color=C_W, stroke_width=5)
        sub_lab = T("a shared subspace", size=24, color=C_W).next_to(
            center + 2.8 * along, UP, buff=0.2).shift(LEFT * 0.9)
        cloud_lab = T("each dot: the weights of one trained model", size=22, color=C_DIM)
        cloud_lab.move_to(center + DOWN * 2.75)

        full = weight_cells([0.0] * 12, side=0.3, color=C_DIM, cols=2).move_to([2.9, -0.1, 0])
        few = weight_cells((0.85, 0.5, 0.7), side=0.3).move_to([5.3, -0.1, 0])
        arrow = flow_arrow(full.get_right() + RIGHT * 0.2, few.get_left() + LEFT * 0.2)
        full_lab = lines(["all $N$", "weights"], size=24).next_to(full, DOWN, buff=0.25)
        few_lab = lines(["$K$", "coordinates"], size=24).next_to(few, DOWN, buff=0.25)
        name = T("the universal weight subspace hypothesis", size=24).move_to([4.1, 2.45, 0])
        credit = T("Kaushik et al. 2025", size=20, color=GREY_C).next_to(name, DOWN, buff=0.14)

        with self.voice(
            "One more idea comes from recent work on trained models, called the universal "
            "weight subspace hypothesis. It proposes that their weights sit close to a "
            "shared subspace with far fewer dimensions. If so, a decoder could write a "
            "few coordinates in place of all of them."
        ) as v:
            self.play(Create(frame), run_time=0.7)
            v.until(0.12)
            self.play(LaggedStart(*[FadeIn(d, scale=2.0) for d in cloud], lag_ratio=0.04),
                      FadeIn(cloud_lab), run_time=1.5)
            v.until(0.24)
            self.play(FadeIn(name), FadeIn(credit), run_time=0.6)
            v.until(0.48)
            self.play(Create(sub), FadeIn(sub_lab), run_time=1.0)
            v.until(0.72)
            self.play(FadeIn(full), FadeIn(full_lab), run_time=0.7)
            self.play(GrowArrow(arrow), FadeIn(few), FadeIn(few_lab), run_time=0.9)
        self.wipe()

    # ------------------------------------------------------------------ the floor
    def floor(self):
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
        here = T("here $K = 1$ and $N = 2$", size=22, color=C_DIM).next_to(frame, DOWN,
                                                                         buff=0.2)

        with self.voice(
            "The paper measures what that shortcut can cost. Keep K dimensions out of N, "
            "and some target direction is missed by at least one minus K over N."
        ) as v:
            self.play(FadeIn(arrows), FadeIn(arrow_labs), FadeIn(picture), FadeIn(sub_lab),
                      run_time=1.0)
            v.until(0.3)
            self.play(FadeIn(bars_title), FadeIn(bars), FadeIn(bar_labs), run_time=0.9)
            v.until(0.62)
            self.play(Write(formula), run_time=1.3)
            self.play(Create(frame), FadeIn(here), Create(floor_line), FadeIn(floor_lab),
                      run_time=0.9)

        with self.voice(
            "Rotate the subspace however you like. What one direction gains, another "
            "loses."
        ) as v:
            self.play(theta.animate.set_value(72.0), run_time=2.4)
            self.play(theta.animate.set_value(45.0), run_time=1.6)

        asks = VGroup(chip("which targets?", color=C_S, size=28, pad=0.6, height=0.8),
                      chip("in which coordinates?", color=C_S, size=28, pad=0.6, height=0.8))
        asks.arrange(RIGHT, buff=0.5).move_to([left + length / 2 - 0.4, -3.3, 0])
        with self.voice(
            "So a shared subspace is a saving only for targets that live near it. A "
            "claim of that kind has to say which targets, and in which coordinates."
        ) as v:
            self.play(FadeOut(here), run_time=0.4)
            v.until(0.55)
            self.play(FadeIn(asks[0], shift=UP * 0.12), run_time=0.6)
            v.until(0.78)
            self.play(FadeIn(asks[1], shift=UP * 0.12), run_time=0.6)
        for m in (picture, sub_lab, *bars):
            m.clear_updaters()
        self.wait(0.3)
        self.wipe()

    # -------------------------------------------------------------- the economics
    def economics(self):
        ax = axes([0, 8, 2], [0, 8, 2], 7.4, 4.3, numbers=False).move_to([-1.6, -0.15, 0])
        x_lab = T("models handled", size=24, color=C_DIM).next_to(ax.c2p(8, 0), DOWN,
                                                                  buff=0.2)
        y_lab = T("total cost", size=24, color=C_DIM).next_to(ax.c2p(0, 8), UP, buff=0.15)
        n_star = break_even(SETUP, DIRECT, LATER)
        direct = Line(ax.c2p(0, 0), ax.c2p(8, DIRECT * 8), color=WHITE, stroke_width=4)
        decoder = Line(ax.c2p(0, SETUP), ax.c2p(8, SETUP + LATER * 8), color=C_W,
                       stroke_width=4)
        direct_lab = T("doing it directly", size=24).next_to(ax.c2p(8, DIRECT * 8), RIGHT,
                                                             buff=0.2)
        decoder_lab = T("with a decoder", size=24, color=C_W).next_to(
            ax.c2p(8, SETUP + LATER * 8), RIGHT, buff=0.2)
        setup = DoubleArrow(ax.c2p(0, 0), ax.c2p(0, SETUP), buff=0, color=C_W,
                            stroke_width=3, tip_length=0.14,
                            max_tip_length_to_length_ratio=0.2).shift(RIGHT * 0.25)
        setup_lab = T("up front", size=22, color=C_W).next_to(ax.c2p(0, SETUP / 2), LEFT,
                                                              buff=0.2)
        meet = ax.c2p(n_star, DIRECT * n_star)
        drop = DashedLine(meet, ax.c2p(n_star, 0), color=C_S, stroke_width=2)
        meet_dot = Dot(meet, radius=0.1, color=C_S).set_z_index(4)
        meet_lab = T("break-even", size=24, color=C_S).next_to(ax.c2p(n_star, 0), DOWN,
                                                              buff=0.2)
        ahead = Polygon(meet, ax.c2p(8, DIRECT * 8), ax.c2p(8, SETUP + LATER * 8),
                        stroke_width=0, fill_color=C_OK, fill_opacity=0.22)
        ahead_lab = T("decoder ahead", size=20, color=C_OK).move_to(
            ax.c2p(6.9, (DIRECT * 6.9 + SETUP + LATER * 6.9) / 2))
        rule = M(r"n>\frac{A}{b-c_{0}}", size=36, color=C_S).next_to(meet_lab, DOWN,
                                                                     buff=0.15)

        with self.voice(
            "Last, the economics. A decoder costs something up front, and then a little "
            "for each new model. Doing the job directly costs the same every time. If "
            "each use of the decoder really is cheaper, it wins once the number of "
            "models passes the break-even point."
        ) as v:
            self.play(Create(ax), FadeIn(x_lab), FadeIn(y_lab), run_time=0.9)
            v.until(0.12)
            self.play(GrowFromCenter(setup), FadeIn(setup_lab), run_time=0.8)
            self.play(Create(decoder), FadeIn(decoder_lab), run_time=1.1)
            v.until(0.42)
            self.play(Create(direct), FadeIn(direct_lab), run_time=1.1)
            v.until(0.78)
            self.play(FadeIn(meet_dot, scale=2.0), Create(drop), FadeIn(meet_lab),
                      FadeIn(rule), run_time=0.9)
            self.play(FadeIn(ahead), FadeIn(ahead_lab), run_time=0.8)
        self.wait(0.4)
        self.wipe(run_time=0.9)
