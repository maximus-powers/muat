"""Section 2.2: resolution of a fixed observation.

Source: the subsection "Resolution of a fixed observation". Proposition 1 (resolution
of a distance panel): with a landmark within h and readings that differ by at most
delta, two points are at most delta + 2h apart, and the points -h and h with the
landmark 0 show that the coefficient of h is sharp. Proposition 2 (coverage and
ambiguity): two functions with slope at most L that agree within e at every probe
differ by at most e + 2Lh, where h is the largest distance from an input to its
nearest probe. Two of the paper's delimiting examples follow: a value at a point that
was not queried, and probes that lie on one line.

The paragraph "Extremal extensions from finite readings": the McShane and Whitney
formulas l(a) = max_p {s_p - L d(p, a)} and u(a) = min_p {s_p + L d(p, a)} are the left
and right adjoints to restriction, the values of the admissible extensions at a form
exactly [l(a), u(a)], and the minimax prediction is the midpoint with error half the
width. The picture is the paper's example on [0, 2] with readings 0 and 1 and L = 1:
at the input 1 the interval is [0, 1]. Propositions 3 and 4 (the sharp
fixed-observation criterion): uniform error below eps is attainable with a finite
bank and one decoder exactly when targets with equal observations are less than
2 eps apart, so the infimum is half the largest target diameter in an observation
fiber.

The subject curve of the coverage scene is an arbitrary function chosen to respect the
slope limit. The two target curves of the last scene are schematic.
"""
from paper1_kit import *

SLOPE = 2.5
Y_LO, Y_HI = -0.2, 1.4
ENDS, END_READINGS = (0.0, 2.0), (0.0, 1.0)       # the paper's example on [0, 2], with L = 1


def subject(x):
    return 0.6 + 0.22 * np.sin(6 * x + 0.4) + 0.08 * np.sin(13 * x + 1.0)


def probes_for(n: int) -> np.ndarray:
    return (np.arange(n) + 0.5) / n


def reading_tag() -> VGroup:
    """A small probe profile, to stand for an observation."""
    bars = VGroup(*[Rectangle(width=0.12, height=h, stroke_width=0, fill_color=C_S,
                              fill_opacity=0.9) for h in (0.22, 0.42, 0.3)])
    return bars.arrange(RIGHT, buff=0.07, aligned_edge=DOWN)


def target_pair(x):
    """Two schematic targets of subjects with one observation, and their midpoint."""
    first = 0.95 + 0.25 * np.sin(2.6 * x)
    second = 0.35 + 0.2 * np.sin(2.6 * x + 0.9)
    return first, second, (first + second) / 2.0


class Main(NarratedScene):
    section = "2.2"

    def construct(self):
        self.next_subsection(
            "So behavior is what we read, and probes are how we read it. Now the second "
            "half of section two: with one fixed, finite panel of probes, how sharply is "
            "a behavior pinned down?")
        self.landmark()
        self.coverage()
        self.unseen_point()
        self.one_line()
        self.envelope()
        self.criterion()

    # ------------------------------------------------------- one landmark, two points
    def landmark(self):
        self.beat("Proposition 1: resolution of a distance panel")
        y, reach = 0.85, 2.6
        axis = Line([-5.2, y, 0], [5.2, y, 0], color=C_DIM, stroke_width=2)
        mark = Dot([0, y, 0], radius=0.11, color=C_S).set_z_index(3)
        mark_lab = T("one landmark", size=24, color=C_S).next_to(mark, DOWN, buff=0.25)
        spots = [np.array([sign * reach, y, 0.0]) for sign in (-1, 1)]
        pair = VGroup(Dot(spots[0], radius=0.11, color=WHITE),
                      Dot(spots[1], radius=0.11, color=C_ALT)).set_z_index(3)
        pair_labs = VGroup(*[T(f"subject {k + 1}", size=24, color=c).next_to(d, DOWN, buff=0.25)
                             for k, (d, c) in enumerate(zip(pair, (WHITE, C_ALT)))])
        arms = VGroup(*[DoubleArrow([0, y + 0.42, 0], spot + UP * 0.42, buff=0.05, color=C_S,
                                    stroke_width=2.5, tip_length=0.14,
                                    max_tip_length_to_length_ratio=0.2) for spot in spots])
        arm_labs = VGroup(*[M("h", size=32, color=C_S).next_to(arm, UP, buff=0.08)
                            for arm in arms])
        same = T("the same reading", size=26, color=C_S).move_to([0, y + 1.3, 0])
        span = DoubleArrow(spots[0] + DOWN * 1.05, spots[1] + DOWN * 1.05, buff=0, color=C_BAD,
                           stroke_width=3, tip_length=0.16,
                           max_tip_length_to_length_ratio=0.1)
        gap = landmark_readings(reach, [0.0])[0] + landmark_readings(-reach, [0.0])[0]
        span_lab = VGroup(T("as far apart as", size=26, color=C_BAD),
                          M(f"{gap / reach:g}h", size=34, color=C_BAD)).arrange(RIGHT, buff=0.2)
        span_lab.next_to(span, DOWN, buff=0.12)
        formula = M(r"d(x,y)", r"\ \le\ ", r"\delta", "+", "2", "h", size=46)
        formula.move_to([0, -2.75, 0])
        frame = boxed(formula)
        notes = VGroup(
            T(r"$\delta$: how far the readings differ", size=22, color=C_DIM).next_to(
                frame, LEFT, buff=0.45),
            T("$h$: distance to the nearest landmark", size=22, color=C_DIM).next_to(
                frame, RIGHT, buff=0.45))

        with self.voice(
            "Start with the simplest probe there is, the distance to a landmark, which is "
            "how Lawvere carried the Yoneda idea over to metric spaces. Take a single "
            "landmark: two subjects sitting at distance h on opposite sides of it give "
            "the exact same reading, yet they sit two h apart."
        ) as v:
            v.until("Take a single landmark")
            self.play(Create(axis), FadeIn(mark, scale=2.0), FadeIn(mark_lab), run_time=0.9)
            v.until("two subjects sitting")
            self.play(FadeIn(pair, scale=2.0), FadeIn(pair_labs), run_time=0.7)
            self.play(GrowFromCenter(arms[0]), GrowFromCenter(arms[1]), FadeIn(arm_labs),
                      run_time=0.8)
            v.until("give the exact same")
            self.play(FadeIn(same, shift=UP * 0.1), run_time=0.6)
            v.until("yet they sit")
            self.play(GrowFromCenter(span), FadeIn(span_lab), run_time=0.9)

        with self.voice(
            "That factor of two is the price of a finite panel, and it is sharp. If there "
            "is a landmark within h, and the readings of two points differ by at most "
            "delta, the points are at most delta plus two h apart, and no better bound "
            "is true."
        ) as v:
            v.until("If there is a landmark")
            self.play(FadeIn(notes[1]), run_time=0.6)
            v.until("differ by at most delta")
            self.play(FadeIn(notes[0]), run_time=0.6)
            v.until("the points are at most")
            self.play(Write(formula), run_time=1.3)
            self.play(Create(frame), run_time=0.6)
        self.wait(0.3)
        self.wipe()

    # -------------------------------------------------------------------- coverage
    def coverage(self):
        self.beat("Proposition 2: coverage and ambiguity")
        ax = axes([0, 1, 0.5], [Y_LO, Y_HI, 0.4], 8.2, 4.0, numbers=False)
        ax.move_to([-2.0, 0.35, 0])
        x_lab = T("input", size=22, color=C_DIM).next_to(ax.c2p(1, 0), DOWN, buff=0.15)
        curve = ax.plot(subject, x_range=[0, 1, 0.004], color=WHITE, stroke_width=4)
        grid = np.linspace(0, 1, 481)

        def picture(n):
            p = probes_for(n)
            y = subject(p)
            lower, upper = lipschitz_envelope(p, y, SLOPE)
            region = band(ax, lower, upper, 0, 1, C_S, 0.22, n=481).set_z_index(-1)
            radius = 0.085 if n <= 6 else 0.06 if n <= 12 else 0.045
            dots = VGroup(*[Dot(ax.c2p(a, b), radius=radius, color=C_S).set_z_index(3)
                            for a, b in zip(p, y)])
            stems = VGroup(*[Line(ax.c2p(a, 0), ax.c2p(a, b), color=C_S, stroke_width=1.5,
                                  stroke_opacity=0.55) for a, b in zip(p, y)])
            other = polyline(ax, [(x, 0.2 * float(upper(x)) + 0.8 * float(lower(x)))
                                  for x in grid], color=C_ALT, stroke_width=3.5)
            mids = (p[:-1] + p[1:]) / 2      # each is h away from the probes beside it
            k = int(np.argmax(upper(mids) - lower(mids)))
            return {"region": region, "dots": dots, "stems": stems, "other": other,
                    "widest": (float(mids[k]), float(lower(mids[k])), float(upper(mids[k])),
                               float(p[k])),
                    "h": fill_distance(p, 0, 1)}

        def counter(n, h):
            rows = VGroup(
                VGroup(T("probes", size=24, color=C_DIM), M(str(n), size=36, color=C_S)),
                VGroup(T("largest gap possible", size=24, color=C_DIM),
                       M(f"{2 * SLOPE * h:.2f}", size=36)),
            )
            for r in rows:
                r.arrange(DOWN, buff=0.12)
            return rows.arrange(DOWN, buff=0.4).move_to([4.75, -1.25, 0])

        def legend_row(symbol, text, y):
            sym = M(symbol, size=36).move_to([3.15, y, 0])
            return VGroup(sym, T(text, size=24, color=C_DIM).next_to(sym, RIGHT, buff=0.3))

        pic = picture(3)
        legend = VGroup(legend_row("L", "steepest slope allowed", 2.0),
                        legend_row("h", "farthest gap to a probe", 1.35),
                        legend_row("e", "error in a reading", 0.7))
        with self.voice(
            "In pure category theory, the Yoneda embedding uses every possible probe into "
            "an object. With a neural network, our decoder only gets a finite handful of "
            "probe readings, so how tightly do those finite probes lock the function down?"
        ) as v:
            v.until("the Yoneda embedding")
            self.play(Create(ax), FadeIn(x_lab), run_time=0.9)
            self.play(Create(curve), run_time=1.3)
            v.until("a finite handful")
            self.play(LaggedStart(*[AnimationGroup(Create(s), FadeIn(d, scale=2.0))
                                    for s, d in zip(pic["stems"], pic["dots"])],
                                  lag_ratio=0.3), run_time=1.3)
            v.until("so how tightly")
            self.play(curve.animate.set_stroke(opacity=0.12), run_time=0.9)

        cones = VGroup()
        for a, b in zip(probes_for(3), subject(probes_for(3))):
            for sign in (1, -1):
                d = 0.11
                cones.add(Line(ax.c2p(a - d, b - sign * SLOPE * d),
                               ax.c2p(a + d, b + sign * SLOPE * d), color=C_S,
                               stroke_width=2.5))
        with self.voice(
            "If the subject can only change at a bounded rate, each probe reading "
            "constrains the curve throughout its neighborhood. Every function that agrees "
            "with our probes has to live inside this shaded envelope."
        ) as v:
            self.play(LaggedStart(*[Create(c) for c in cones], lag_ratio=0.12), run_time=1.6)
            v.until("Every function that agrees")
            self.play(FadeIn(pic["region"]), run_time=1.2)

        xw, lo, hi, p0 = pic["widest"]
        span = DoubleArrow(ax.c2p(xw, lo), ax.c2p(xw, hi), buff=0, color=WHITE,
                           stroke_width=3, tip_length=0.16,
                           max_tip_length_to_length_ratio=0.2)
        reach = DoubleArrow(ax.c2p(p0, -0.1), ax.c2p(xw, -0.1), buff=0, color=WHITE,
                            stroke_width=2.5, tip_length=0.12,
                            max_tip_length_to_length_ratio=0.3)
        reach_lab = M("h", size=30).next_to(reach, DOWN, buff=0.08)
        with self.voice(
            "That means any two subjects with the same probe readings can differ by at "
            "most the height of this envelope. And that height is controlled by two "
            "numbers: the maximum slope, L, and the spacing, h, meaning the farthest any "
            "input can sit from its nearest probe."
        ) as v:
            self.play(curve.animate.set_stroke(opacity=1.0), FadeOut(cones), run_time=0.8)
            self.play(Create(pic["other"]), run_time=1.1)
            v.until("can differ by at most")
            self.play(GrowFromCenter(span), run_time=0.8)
            v.until("the maximum slope")
            self.play(FadeIn(legend[0], shift=LEFT * 0.15), run_time=0.6)
            v.until("and the spacing")
            self.play(GrowFromCenter(reach), FadeIn(reach_lab),
                      FadeIn(legend[1], shift=LEFT * 0.15), run_time=0.8)

        formula = M(r"\bigl|f(x)-g(x)\bigr|", r"\ \le\ ", "e", "+", "2", "L", "h", size=46)
        formula.move_to([-2.0, -2.95, 0])
        frame = boxed(formula)
        with self.voice(
            "If we also allow up to an error of e in each probe measurement, we get our "
            "first quantitative law: the worst-case gap between two models is at most e, "
            "plus two L h."
        ) as v:
            self.play(FadeIn(legend[2], shift=LEFT * 0.15), run_time=0.6)
            v.until("the worst-case gap")
            self.play(Write(formula), run_time=1.5)
            self.play(Create(frame), run_time=0.7)

        count = counter(3, pic["h"])
        with self.voice("Add more probes, and the envelope pinches down tightly around the "
                        "true function.") as v:
            self.play(FadeOut(span), FadeOut(reach), FadeOut(reach_lab), FadeIn(count),
                      run_time=0.7)
            for n in (6, 12, 24):
                new = picture(n)
                new_count = counter(n, new["h"])
                self.play(Transform(pic["region"], new["region"]),
                          Transform(pic["other"], new["other"]),
                          FadeOut(pic["dots"]), FadeOut(pic["stems"]),
                          FadeIn(new["dots"]), FadeIn(new["stems"]),
                          FadeOut(count), FadeIn(new_count), run_time=1.2)
                pic["dots"], pic["stems"], count = new["dots"], new["stems"], new_count
                self.wait(0.45)
        self.wait(0.4)
        self.wipe()

    # ------------------------------------------------------- a point nobody probed
    def unseen_point(self):
        self.beat("examples that delimit the two bounds")
        ax = axes([0, 1, 0.5], [0, 1.2, 1.0], 8.6, 3.0, numbers=False)
        ax.move_to([0, 0.45, 0])
        p = probes_for(8)
        x_star = 0.5
        flat = Line(ax.c2p(0, 0), ax.c2p(1, 0), color=WHITE, stroke_width=4)
        dots = VGroup(*[Dot(ax.c2p(a, 0), radius=0.085, color=C_S).set_z_index(3) for a in p])
        zeros = VGroup(*[M("0", size=30, color=C_S).move_to(ax.c2p(a, 0) + DOWN * 0.55)
                         for a in p])
        read_lab = T("readings", size=24, color=C_S).next_to(zeros, LEFT, buff=0.45)
        one = M("1", size=26, color=C_DIM).next_to(ax.c2p(0, 1), LEFT, buff=0.15)
        hole = Circle(radius=0.085, stroke_color=C_ALT, stroke_width=3, fill_color=BG,
                      fill_opacity=1.0).move_to(ax.c2p(x_star, 0)).set_z_index(4)
        jump = Dot(ax.c2p(x_star, 0), radius=0.1, color=C_ALT).set_z_index(5)
        rise = DashedLine(ax.c2p(x_star, 0), ax.c2p(x_star, 1), color=C_ALT, stroke_width=2)
        note = T("off by one, at an input no probe touched", size=26, color=C_ALT)
        note.next_to(ax.c2p(x_star, 1), RIGHT, buff=0.3)
        same = T("every reading unchanged", size=26, color=C_OK)
        same.next_to(zeros, DOWN, buff=0.4)

        with self.voice(
            "Of course, that bound relies completely on having a slope limit. Drop that "
            "smoothness assumption, and a model could spike at a single point between your "
            "probes while leaving every single measurement unchanged."
        ) as v:
            self.play(Create(ax), FadeIn(one), Create(flat), run_time=1.0)
            self.play(LaggedStart(*[FadeIn(d, scale=2.0) for d in dots], lag_ratio=0.08),
                      FadeIn(zeros), FadeIn(read_lab), run_time=1.1)
            v.until("a model could spike")
            self.play(jump.animate.move_to(ax.c2p(x_star, 1)), Create(rise),
                      FadeIn(hole), run_time=1.0)
            self.play(FadeIn(note), run_time=0.6)
            v.until("while leaving every")
            self.play(Indicate(zeros, color=C_OK, scale_factor=1.12), FadeIn(same),
                      run_time=1.1)
        self.wipe()

    # ---------------------------------------------------------- probes on one line
    def one_line(self):
        side, span = 3.2, 2.4
        centers = {"one": np.array([-3.4, 0.75, 0]), "two": np.array([3.4, 0.75, 0])}
        strips_n = 24

        def spot(center, x1, x2):
            return center + np.array([(x1 / span - 0.5) * side, x2 / span * side, 0.0])

        def field(center, slope):
            strips = VGroup()
            for k in range(strips_n):
                value = slope * ((k + 0.5) / strips_n - 0.5) * span
                t = float(np.clip(abs(value) / 1.2, 0, 1))
                color = interpolate_color(ManimColor(PANEL),
                                          ManimColor(C_EDIT if value > 0 else C_W), t)
                strip = Rectangle(width=side, height=side / strips_n, stroke_width=0,
                                  fill_color=color, fill_opacity=1.0)
                strip.move_to(center + UP * ((k + 0.5) / strips_n - 0.5) * side)
                strips.add(strip)
            frame = Square(side_length=side, color=C_DIM, stroke_width=2).move_to(center)
            return VGroup(strips, frame)

        def probes(center):
            line = DashedLine(spot(center, 0, 0), spot(center, span, 0), color=C_S,
                              stroke_width=2, dash_length=0.08)
            dots = VGroup(*[Dot(spot(center, x1, 0), radius=0.1, color=C_S).set_z_index(3)
                            for x1 in (1.0, 2.0)])
            return VGroup(line, dots)

        fields = {"one": field(centers["one"], 0.0), "two": field(centers["two"], 1.0)}
        marks = {k: probes(c) for k, c in centers.items()}
        names = {
            "one": T("subject one: zero everywhere", size=24, color=C_DIM),
            "two": T("subject two: grows across the line", size=24, color=C_DIM),
        }
        reads = {}
        for k, c in centers.items():
            names[k].move_to(c + UP * (side / 2 + 0.32))
            reads[k] = T("readings: 0 and 0", size=26, color=C_S)
            reads[k].move_to(c + DOWN * (side / 2 + 0.4))
        differ = M(r"\neq", size=56, color=C_DIM).move_to([0, centers["one"][1], 0])
        agree = M("=", size=56, color=C_OK).move_to([0, reads["one"].get_center()[1], 0])
        grow = Arrow(centers["two"] + RIGHT * (side / 2 + 0.35) + DOWN * 0.9,
                     centers["two"] + RIGHT * (side / 2 + 0.35) + UP * 0.9, buff=0,
                     color=C_DIM, stroke_width=3, tip_length=0.18)

        with self.voice(
            "Geometry matters too. If all of your probes sit along a single line, you're "
            "completely blind to anything that varies perpendicular to it. These two "
            "functions look totally different, yet they produce the exact same readings."
        ) as v:
            self.play(FadeIn(fields["one"]), FadeIn(fields["two"]), FadeIn(names["one"]),
                      FadeIn(names["two"]), run_time=1.0)
            v.until("If all of your probes")
            self.play(Create(marks["one"][0]), Create(marks["two"][0]),
                      FadeIn(marks["one"][1], scale=2.0), FadeIn(marks["two"][1], scale=2.0),
                      run_time=1.0)
            v.until("that varies perpendicular")
            self.play(GrowArrow(grow), run_time=0.7)
            v.until("These two functions")
            self.play(FadeIn(differ, scale=1.4), run_time=0.6)
            v.until("yet they produce")
            self.play(FadeIn(reads["one"]), FadeIn(reads["two"]), FadeIn(agree, scale=1.4),
                      run_time=0.8)

        cover = chip("cover the inputs", color=C_S, size=28, pad=0.6, height=0.8)
        aim = chip("aim where candidates disagree", color=C_S, size=28, pad=0.6, height=0.8)
        VGroup(cover, aim).arrange(RIGHT, buff=0.7).move_to([0, -2.95, 0])
        with self.voice(
            "So good probes have two jobs: they need to cover the input space, and they "
            "need to land in the directions where candidate models actually disagree."
        ) as v:
            v.until("they need to cover")
            self.play(FadeIn(cover, shift=UP * 0.15), run_time=0.7)
            v.until("and they need to land")
            self.play(FadeIn(aim, shift=UP * 0.15), run_time=0.7)
        self.wait(0.3)
        self.wipe(run_time=0.9)

    # ------------------------------------------- the smallest and the largest extension
    def envelope(self):
        self.beat("extremal extensions from finite readings")
        ax = axes([0, 2, 1], [-1, 2, 1], 6.0, 4.4).move_to([-2.2, -0.45, 0])
        lower, upper = lipschitz_envelope(ENDS, END_READINGS, 1.0)
        grid = np.linspace(0, 2, 201)
        low = polyline(ax, [(x, float(lower(x))) for x in grid], color=C_ALT, stroke_width=4)
        high = polyline(ax, [(x, float(upper(x))) for x in grid], color=C_EDIT, stroke_width=4)
        region = band(ax, lower, upper, 0, 2, C_S, 0.16, n=201).set_z_index(-1)
        dots = VGroup(*[Dot(ax.c2p(a, b), radius=0.1, color=C_S).set_z_index(4)
                        for a, b in zip(ENDS, END_READINGS)])
        reads = VGroup(
            T("reading 0", size=22, color=C_S).next_to(dots[0], LEFT, buff=0.15),
            T("reading 1", size=22, color=C_S).next_to(dots[1], UP, buff=0.15))
        inside = VGroup(*[
            polyline(ax, [(x, float(np.clip(fn(x), lower(x), upper(x)))) for x in grid],
                     color=WHITE, stroke_width=2, stroke_opacity=0.55)
            for fn in (lambda x: 0.5 * x, lambda x: 0.5 * x + 0.35 * np.sin(3.1 * x),
                       lambda x: 0.5 * x - 0.3 * np.sin(1.6 * x))])
        low_lab = T(r"smallest fit $\ell$", size=22, color=C_ALT).next_to(
            ax.c2p(0.5, -0.5), DOWN, buff=0.12)
        high_lab = T("largest fit $u$", size=22, color=C_EDIT).next_to(
            ax.c2p(1.5, 1.5), UP, buff=0.12)

        middle, radius = minimax_prediction(ENDS, END_READINGS, 1.0, 1.0)
        bar = Line(ax.c2p(1, middle - radius), ax.c2p(1, middle + radius), color=WHITE,
                   stroke_width=5).set_z_index(3)
        guess = Dot(ax.c2p(1, middle), radius=0.11, color=C_OK).set_z_index(5)
        col = 4.3
        rows = VGroup(
            T("slope at most $1$, readings $0$ and $1$", size=24, color=C_DIM),
            T(rf"at the input $1$: any value from ${middle - radius:g}$ to "
              rf"${middle + radius:g}$", size=26),
            T(rf"best guess: the midpoint, ${middle:g}$", size=26, color=C_OK),
            T(rf"worst-case error: half the width, ${radius:g}$", size=26, color=C_BAD),
        ).arrange(DOWN, buff=0.34, aligned_edge=LEFT).move_to([col, -0.2, 0])
        adjoint = lines(["left and right adjoints to restriction:",
                         "the two extreme ways to extend the readings"], size=22,
                        color=C_S, edge=LEFT)
        adjoint.next_to(rows, UP, buff=0.55, aligned_edge=LEFT)

        with self.voice(
            "Category theory gives that envelope an exact shape. Fix the readings and the "
            "slope limit. Among all the functions that fit, there is a smallest one and a "
            "largest one, built from the cones below and above each probe."
        ) as v:
            v.until("Fix the readings")
            self.play(Create(ax), FadeIn(dots, scale=2.0), FadeIn(reads), FadeIn(rows[0]),
                      run_time=1.1)
            v.until("there is a smallest one")
            self.play(Create(low), FadeIn(low_lab), run_time=1.0)
            v.until("and a largest one")
            self.play(Create(high), FadeIn(high_lab), run_time=1.0)

        with self.voice(
            "These two are the left and right adjoints to restriction: the two extreme "
            "ways of extending the readings from the probes to every input. Every "
            "function that fits lies between them, and every value in between is taken "
            "by some function that fits."
        ) as v:
            self.play(FadeIn(adjoint, shift=UP * 0.1), run_time=0.8)
            v.until("Every function that fits lies")
            self.play(FadeIn(region), run_time=0.9)
            v.until("and every value in between")
            self.play(LaggedStart(*[Create(c) for c in inside], lag_ratio=0.3), run_time=1.6)

        with self.voice(
            "So at any new input, the best possible guess is the midpoint of that "
            "interval, and its worst-case error is half the width. Here the middle input "
            "can take any value from zero to one. Guess one half, and you are off by at "
            "most one half."
        ) as v:
            v.until("the best possible guess")
            self.play(Create(bar), run_time=0.7)
            v.until("Here the middle input")
            self.play(FadeIn(rows[1], shift=LEFT * 0.12), run_time=0.7)
            v.until("Guess one half")
            self.play(FadeIn(guess, scale=2.0), FadeIn(rows[2], shift=LEFT * 0.12),
                      run_time=0.7)
            v.until("and you are off")
            self.play(FadeIn(rows[3], shift=LEFT * 0.12), run_time=0.7)
        self.wait(0.4)
        self.wipe()

    # ---------------------------------------------- what any fixed observation allows
    def criterion(self):
        self.beat("Propositions 3 and 4: the sharp criterion")
        ax = axes([0, 2, 1], [0, 1.5, 0.5], 4.4, 3.0, numbers=False).move_to([-4.5, 0.45, 0])
        grid = np.linspace(0, 2, 121)
        curves = [polyline(ax, [(x, float(target_pair(x)[k])) for x in grid], color=color,
                           stroke_width=stroke)
                  for k, color, stroke in ((0, WHITE, 4), (1, C_ALT, 4), (2, C_W, 4))]
        ends = target_pair(2.0)       # each curve is named at its right end
        names = VGroup(*[
            T(text, size=22, color=color).next_to(ax.c2p(2, ends[k]), RIGHT, buff=0.15)
            for k, text, color in ((0, "target of subject 1", WHITE),
                                   (1, "target of subject 2", C_ALT),
                                   (2, "one answer for both", C_W))])
        at = 1.45
        first, second, mid = target_pair(at)
        halves = VGroup(*[DoubleArrow(ax.c2p(at, a), ax.c2p(at, b), buff=0, color=C_BAD,
                                      stroke_width=3, tip_length=0.12,
                                      max_tip_length_to_length_ratio=0.3)
                          for a, b in ((mid, first), (second, mid))])
        same = VGroup(reading_tag(), T("the same observation for both subjects", size=22,
                                       color=C_S)).arrange(RIGHT, buff=0.2)
        same.next_to(ax, UP, buff=0.25)
        claim = lines(["error below $\\varepsilon$ with a finite bank",
                       "and one decoder"], size=26, color=WHITE, edge=LEFT)
        iff = T("exactly when", size=24, color=C_DIM)
        test = M(r"\|T_j-T_k\|_\infty<2\varepsilon", r"\ \ \text{whenever}\ \ ", "O_j=O_k",
                 size=36)
        test[2].set_color(C_S)
        right = VGroup(claim, iff, test).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        right.move_to([3.5, 0.75, 0])
        frame = boxed(test, buff=0.2)
        floor = M(r"\text{floor for a fixed panel}", "=", r"\tfrac12\max_{O_j=O_k}",
                  r"\|T_j-T_k\|_\infty", size=38).move_to([0, -2.75, 0])
        floor[2:].set_color(C_BAD)

        with self.voice(
            "Now the general version, for any fixed observation, not just values at "
            "points. Suppose two subjects produce exactly the same observation, but their "
            "targets differ. The decoder sees the same input for both, so it has to "
            "return one answer for both, and the best it can do is split the difference."
        ) as v:
            v.until("Suppose two subjects")
            self.play(Create(ax), FadeIn(same), run_time=0.9)
            v.until("but their targets differ")
            self.play(Create(curves[0]), Create(curves[1]), FadeIn(names[0]),
                      FadeIn(names[1]), run_time=1.2)
            v.until("return one answer for both")
            self.play(Create(curves[2]), FadeIn(names[2]), run_time=1.0)
            v.until("split the difference")
            self.play(GrowFromCenter(halves[0]), GrowFromCenter(halves[1]), run_time=0.8)

        with self.voice(
            "The paper proves that this is the only obstruction. For a compact family, a "
            "finite bank of features and one decoder reach error below epsilon exactly "
            "when any two subjects with equal observations have targets less than two "
            "epsilon apart. So the floor for a fixed panel is half the widest spread of "
            "targets among subjects that look the same."
        ) as v:
            v.until("a finite bank of features")
            self.play(FadeIn(claim, shift=LEFT * 0.12), run_time=0.8)
            v.until("exactly when any two")
            self.play(FadeIn(iff), Write(test), run_time=1.4)
            self.play(Create(frame), run_time=0.6)
            v.until("So the floor")
            self.play(Write(floor), run_time=1.5)
        self.wait(0.5)
        self.leave()
