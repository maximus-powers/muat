"""Section 2.2: what external probes can see.

Source: the subsection "What External Probes Can See". The paragraph "From all
observations to a finite panel": Cayley, Yoneda and Lawvere each identify a thing by
its complete profile of responses, and Proposition (resolution of a distance panel)
prices a finite panel: two points with equal readings at a landmark within h of one
of them are at most 2h apart, and the points -h and h with the landmark 0 attain it.
Proposition (coverage and ambiguity): two functions with slope at most L that agree
within e at every probe differ by at most e + 2Lh, where h is the largest distance
from an input to its nearest probe. Then two of the paper's examples of what probes
miss: a value at a point that was not queried, and probes that lie on one line.

The subject curve is an arbitrary function chosen to respect the slope limit.
"""
from paper1_kit import *

SLOPE = 2.5
Y_LO, Y_HI = -0.2, 1.4


def subject(x):
    return 0.6 + 0.22 * np.sin(6 * x + 0.4) + 0.08 * np.sin(13 * x + 1.0)


def probes_for(n: int) -> np.ndarray:
    return (np.arange(n) + 0.5) / n


class Main(NarratedScene):
    section = "2.2"

    def construct(self):
        self.next_subsection(
            "So raw weights are just non-unique internal coordinates, while external "
            "probes give us the Yoneda view of a network. Now let's look at the second "
            "half of section two: the exact conditions under which a finite panel of "
            "probes still pins a network down.")
        self.coverage()
        self.unseen_point()
        self.one_line()
        self.outside()

    # ------------------------------------------------- known by how it responds
    def outside(self):
        self.beat("from all observations to a finite panel")
        head = T("known by how it responds", size=36, color=C_S).move_to([0, 2.6, 0])
        notes = (("Cayley, 1854", "an element of a group,", "by how it acts"),
                 ("Yoneda, 1954", "any mathematical object,", "by the maps into it"),
                 ("Lawvere, 1973", "a point,", "by its distances"))
        cards = VGroup()
        for x, (who, what, how) in zip((-4.5, 0.0, 4.5), notes):
            box = card(3.9, 1.75).move_to([x, 1.0, 0])
            name = T(who, size=28).move_to(box.get_top() + DOWN * 0.42)
            body = lines([what, how], size=24).move_to(box.get_center() + DOWN * 0.3)
            cards.add(VGroup(box, name, body))

        with self.voice(
            "Step back for a second, and notice that this probe idea sits on a deep thread "
            "running through pure mathematics: Cayley saw it for groups in 1854, Yoneda "
            "generalized it to arbitrary objects in 1954, and Lawvere carried it over to "
            "metric distances in 1973. The catch is that all three assume access to every "
            "possible probe."
        ) as v:
            self.play(FadeIn(head, shift=UP * 0.12), run_time=0.8)
            cues = ("Cayley saw", "Yoneda generalized", "and Lawvere carried")
            for cue, one in zip(cues, cards, strict=True):
                v.until(cue)
                self.play(FadeIn(one, shift=UP * 0.12), run_time=0.7)

        y, reach = -1.55, 2.6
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

        with self.voice(
            "Once you restrict to a finite panel of probes, there is an unavoidable "
            "geometric price. Take a single landmark: two subjects sitting at distance h "
            "on opposite sides of it give the exact same distance reading, yet they sit "
            "two h apart, the very same factor of two h we just uncovered in our "
            "smoothness bound."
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
        self.wait(0.4)
        self.leave()

    # -------------------------------------------------------------------- coverage
    def coverage(self):
        self.beat("Proposition: coverage and ambiguity")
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
        self.beat("examples of what probes miss")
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
