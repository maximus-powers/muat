"""Episode 2 - The midpoint trap.

Lean sources (SymmetryCollapse):
  witness2_s2_collapse_and_gap4_lift
  pairwise_anchor_margin_refuted_d3
  voronoi_lap_uniqueness
  no_continuous_s2_quotient_section_2d
"""
from common import *

N1, N2, N3 = TEAL_C, GOLD_C, MAROON_B


class Main(NarratedScene):
    def construct(self):
        self.intro()
        self.two_neurons()
        self.average()
        self.pairwise()
        self.chamber()
        self.no_section()
        self.outro()

    def intro(self):
        with self.voice(
            "Here is a tempting idea. If two networks are both good, then the network "
            "halfway between them, in weight space, should be good too. Let's watch that "
            "idea fail in the simplest possible case: averaging a network with itself."
        ):
            self.title_card(2, "The midpoint trap",
                            "why you cannot average two copies of one network")
        self.wipe()

    # ------------------------------------------------------------ two neurons
    def two_neurons(self):
        tn = Circle(radius=0.36, color=WHITE, stroke_width=3).move_to(LEFT * 6.0 + DOWN * 0.3)
        n1 = Circle(radius=0.46, color=N1, stroke_width=4, fill_color=N1,
                    fill_opacity=0.22).move_to(LEFT * 3.9 + UP * 1.0)
        n2 = Circle(radius=0.46, color=N2, stroke_width=4, fill_color=N2,
                    fill_opacity=0.22).move_to(LEFT * 3.9 + DOWN * 1.6)
        on = Circle(radius=0.36, color=WHITE, stroke_width=3).move_to(LEFT * 1.8 + DOWN * 0.3)
        labs = VGroup(M("t", size=30).move_to(tn), M("f", size=30).move_to(on),
                      T("ReLU", size=18).move_to(n1), T("ReLU", size=18).move_to(n2))
        e1 = Line(tn.get_center(), n1.get_center(), buff=0.5, color=N1, stroke_width=4)
        e2 = Line(tn.get_center(), n2.get_center(), buff=0.5, color=N2, stroke_width=4)
        o1 = Line(n1.get_center(), on.get_center(), buff=0.5, color=C_DIM, stroke_width=3)
        o2 = Line(n2.get_center(), on.get_center(), buff=0.5, color=C_DIM, stroke_width=3)
        p1 = e1.get_center() + UP * 0.38 + LEFT * 0.2
        p2 = e2.get_center() + DOWN * 0.38 + LEFT * 0.2
        wl1 = M("+1", size=38, color=N1).move_to(p1)
        wl2 = M("-1", size=38, color=N2).move_to(p2)
        half1 = M(r"\tfrac12", size=30, color=C_DIM).move_to(o1.get_center() + UP * 0.4 + RIGHT * 0.15)
        half2 = M(r"\tfrac12", size=30, color=C_DIM).move_to(o2.get_center() + DOWN * 0.4 + RIGHT * 0.15)
        slot1 = T("slot 1", size=22, color=N1).next_to(n1, UP, buff=0.15)
        slot2 = T("slot 2", size=22, color=N2).next_to(n2, DOWN, buff=0.15)
        net = VGroup(tn, n1, n2, on, labs, e1, e2, o1, o2, half1, half2, slot1, slot2)

        eq = M(r"f(t)=\tfrac12\,\mathrm{relu}(", "w_1", r"t)+\tfrac12\,\mathrm{relu}(",
               "w_2", "t)", size=40).to_edge(UP, buff=0.4)
        eq[1].set_color(N1)
        eq[3].set_color(N2)

        gax = axes([-2, 2, 1], [-0.5, 1.5, 0.5], 5.2, 3.8, places=1)
        gax.move_to(RIGHT * 3.6 + DOWN * 0.35)
        glab = gax.get_axis_labels(M("t", size=30), M("", size=30))
        ramp_pos = polyline(gax, [(-2, 0), (0, 0), (2, 1)], color=N1, stroke_width=4.5)
        ramp_neg = polyline(gax, [(-2, 1), (0, 0), (2, 0)], color=N2, stroke_width=4.5)
        vee = polyline(gax, [(-2, 1), (0, 0), (2, 1)], color=C_W, stroke_width=13,
                       stroke_opacity=0.4)
        foot = M(r"\text{slice } X=0 \text{ of the Lean witness with neurons }"
                 r"(1,\,z_2,\,z_1,\,z_1z_2,\,\pm1)", size=22, color=C_DIM)
        foot.to_corner(DR, buff=0.3)

        with self.voice(
            "This network has two hidden neurons. One responds to positive inputs. The "
            "other responds to negative inputs. Add them together, and you get a V shape."
        ) as v:
            self.play(FadeIn(net), FadeIn(wl1), FadeIn(wl2), Write(eq), run_time=1.6)
            self.play(Create(gax), FadeIn(glab), run_time=0.8)
            v.until(0.25)
            self.play(Create(ramp_pos), Indicate(wl1, color=N1), run_time=1.2)
            v.until(0.5)
            self.play(Create(ramp_neg), Indicate(wl2, color=N2), run_time=1.2)
            v.until(0.75)
            vee.set_z_index(-1)
            self.play(FadeIn(vee), FadeIn(foot), run_time=1.0)

        wvec = M("(w_1,\\,w_2)=(", "+1", ",\\ ", "-1", ")", size=38)
        wvec[1].set_color(N1)
        wvec[3].set_color(N2)
        wvec.next_to(eq, DOWN, buff=0.3)
        wvec2 = M("(w_1,\\,w_2)=(", "-1", ",\\ ", "+1", ")", size=38)
        wvec2[1].set_color(N1)
        wvec2[3].set_color(N2)
        wvec2.move_to(wvec)
        same = T(r"same function $\checkmark$", size=28, color=C_OK)
        same.move_to(gax.c2p(1.1, 1.42))
        with self.voice(
            "Now swap the two neurons. Slot one takes the weight from slot two, and slot "
            "two takes the weight from slot one. It is the same network, with its hidden "
            "units listed in the other order. The function is identical."
        ) as v:
            self.play(FadeIn(wvec), run_time=0.6)
            v.until(0.12)
            self.play(wl1.animate.move_to(p2).set_color(N2),
                      wl2.animate.move_to(p1).set_color(N1),
                      ramp_pos.animate.set_color(N2), ramp_neg.animate.set_color(N1),
                      Transform(wvec, wvec2), path_arc=PI / 2, run_time=2.4)
            v.until(0.8)
            self.play(FadeIn(same, scale=1.15), run_time=0.6)
        self.keep = {"gax": gax, "foot": foot}
        self.play(FadeOut(net), FadeOut(wl1), FadeOut(wl2), FadeOut(ramp_pos),
                  FadeOut(ramp_neg), FadeOut(wvec), FadeOut(same), run_time=0.8)

    # ---------------------------------------------------------------- average
    def average(self):
        gax = self.keep["gax"]
        lam = ValueTracker(0.0)

        def w():
            a = lam.get_value()
            return 1 - 2 * a, -1 + 2 * a

        def f(t):
            w1, w2 = w()
            return 0.5 * (relu(w1 * t) + relu(w2 * t))

        wax = axes([-1.5, 1.5, 1], [-1.5, 1.5, 1], 4.2, 4.2).move_to(LEFT * 3.9 + DOWN * 0.6)
        wlab = wax.get_axis_labels(M("w_1", size=30, color=N1), M("w_2", size=30, color=N2))
        wtitle = T("weight space", size=26, color=C_DIM).next_to(wax, UP, buff=0.4)
        diag = DashedLine(wax.c2p(-1.5, -1.5), wax.c2p(1.5, 1.5), color=C_DIM, stroke_width=2.5)
        dlab = T("mirror: $w_1=w_2$", size=22, color=C_DIM).rotate(PI / 4)
        dlab.move_to(wax.c2p(0.72, 1.0))
        A = Dot(wax.c2p(1, -1), radius=0.11, color=C_W).set_z_index(4)
        B = Dot(wax.c2p(-1, 1), radius=0.11, color=C_W).set_z_index(4)
        la = M("w", size=32, color=C_W).next_to(A, DOWN, buff=0.15)
        lb = M(r"w^{\mathrm{swap}}", size=32, color=C_W).next_to(B, UP, buff=0.15)

        with self.voice(
            "In weight space, these are two different points. Mirror images of each "
            "other, across this diagonal. Every network has a mirror twin like this, "
            "computing exactly the same function."
        ) as v:
            self.play(Create(wax), FadeIn(wlab), FadeIn(wtitle), run_time=1.0)
            self.play(FadeIn(A, scale=2), FadeIn(la), FadeIn(B, scale=2), FadeIn(lb),
                      run_time=0.9)
            v.until(0.35)
            self.play(Create(diag), FadeIn(dlab), run_time=1.0)

        seg = Line(A.get_center(), B.get_center(), color=C_EDIT, stroke_width=3)
        mover = always_redraw(lambda: Dot(wax.c2p(*w()), radius=0.12, color=C_EDIT)
                              .set_z_index(6))
        curve = always_redraw(lambda: polyline(
            gax, [(-2, f(-2)), (0, 0), (2, f(2))], color=C_EDIT, stroke_width=6))
        probe = DashedLine(gax.c2p(1, -0.5), gax.c2p(1, 1.5), color=C_DIM, stroke_width=2)
        pdot = always_redraw(lambda: Dot(gax.c2p(1, f(1)), radius=0.09, color=C_S)
                             .set_z_index(6))
        flab = M("f(1)=", size=34, color=C_S)
        fnum = DecimalNumber(0.5, num_decimal_places=2, font_size=34, color=C_S)
        fread = VGroup(flab, fnum).arrange(RIGHT, buff=0.12).move_to(gax.c2p(-0.9, 1.3))
        fnum.add_updater(lambda d: d.set_value(f(1)))

        with self.voice(
            "So take the point halfway between them. It is the closest point to both: "
            "the natural average. But it lands exactly on the mirror line, where the two "
            "neurons have become identical. Here, both weights are zero."
        ) as v:
            self.play(Create(seg), run_time=0.8)
            self.add(mover, curve)
            self.play(FadeIn(probe), FadeIn(fread), run_time=0.5)
            self.add(pdot)
            v.until(0.2)
            self.play(lam.animate.set_value(0.5), run_time=max(3.5, 0.5 * v.left()),
                      rate_func=smooth)
            mid = M(r"\text{midpoint: }\tfrac12\bigl(w+w^{\mathrm{swap}}\bigr)=(0,\,0)",
                    size=28, color=C_EDIT)
            mid.next_to(wax, DOWN, buff=0.3)
            self.play(FadeIn(mid), run_time=0.6)

        verdict = M(r"f(1)=\tfrac12", r"\qquad\text{but}\qquad",
                    r"f_{\mathrm{avg}}(1)=0", size=38).move_to(RIGHT * 3.4 + DOWN * 2.95)
        verdict[0].set_color(C_W)
        verdict[2].set_color(C_BAD)
        tag = lean_tag("witness2_s2_collapse_and_gap4_lift")
        with self.voice(
            "The V has gone completely flat. At input one, the original network answers "
            "one half. Its average with itself answers zero."
        ):
            self.play(Write(verdict), FadeIn(tag), FadeOut(self.keep["foot"]), run_time=1.5)
            self.play(Indicate(fread, color=C_BAD), run_time=1.0)

        need = T("First decide which neuron is which.", size=30, color=C_S)
        need.move_to(RIGHT * 3.4 + UP * 2.2)
        with self.voice(
            "Two copies of one function, and their average is a different function. So "
            "before you average, interpolate, or even compare weights, you have to decide "
            "which neuron is which. You need a canonical order."
        ) as v:
            self.play(lam.animate.set_value(1.0), run_time=2.2)
            self.play(lam.animate.set_value(0.5), run_time=2.2)
            v.until(0.6)
            self.play(FadeIn(need, shift=UP * 0.15), run_time=0.7)
        self.wipe()

    # --------------------------------------------------------------- pairwise
    def pairwise(self):
        head = T("Attempt 1: order neurons pair by pair", size=32).to_edge(UP, buff=0.35)
        pl = NumberPlane(x_range=[-1, 4, 1], y_range=[-3, 3, 1], x_length=4.3, y_length=5.16,
                         background_line_style={"stroke_color": GREY_D, "stroke_width": 1,
                                                "stroke_opacity": 0.6},
                         axis_config={"stroke_color": GREY_C, "stroke_width": 1.5})
        pl.move_to(LEFT * 4.0 + DOWN * 0.45)
        anchors = [(0, 0), (2, 0), (1, 2)]
        weights = [(0, 0), (1, -2), (3, 0)]
        cols = [N1, N2, N3]
        asq = VGroup(*[Square(side_length=0.34, color=WHITE, stroke_width=2.5)
                       .move_to(pl.c2p(*a)) for a in anchors])
        alab = VGroup(
            M("a_0", size=26).next_to(asq[0], UL, buff=0.06),
            M("a_1", size=26).next_to(asq[1], UR, buff=0.06),
            M("a_2", size=26).next_to(asq[2], UP, buff=0.1),
        )
        wd = VGroup(*[Dot(pl.c2p(*p), radius=0.12, color=c).set_z_index(4)
                      for p, c in zip(weights, cols)])
        offs = [DL * 0.45, DOWN * 0.42, UP * 0.4]
        slot_pos = [pl.c2p(*p) + o for p, o in zip(weights, offs)]
        slots = VGroup(*[T(f"slot {i}", size=22, color=C_S).move_to(slot_pos[i])
                         for i in range(3)])

        rule = M(r"(w_i-w_j)\cdot(a_i-a_j)\ \ge\ 1\quad\text{for } i<j", size=34)
        rule.move_to(RIGHT * 2.7 + UP * 2.2)
        legend = VGroup(
            VGroup(Square(side_length=0.26, color=WHITE, stroke_width=2.5),
                   T("anchor", size=24)).arrange(RIGHT, buff=0.15),
            VGroup(Dot(radius=0.1, color=N1), T("neuron weights", size=24))
            .arrange(RIGHT, buff=0.15),
        ).arrange(RIGHT, buff=0.6).next_to(rule, DOWN, buff=0.35)

        def rows(vals):
            out = VGroup()
            for (i, j), val in zip([(0, 1), (0, 2), (1, 2)], vals):
                out.add(M(rf"\text{{slots }}{i},{j}:", rf"\ \ {val}", r"\ \ge\ 1",
                          r"\ \ \checkmark", size=36))
            out.arrange(DOWN, aligned_edge=LEFT, buff=0.32)
            for r in out:
                r[3].set_color(C_OK)
            return out

        r1 = rows([2, 3, 2]).move_to(RIGHT * 2.7 + DOWN * 0.3)
        r2 = rows([4, 3, 3]).move_to(RIGHT * 2.7 + DOWN * 0.3)

        with self.voice(
            "A natural way to do that uses anchors. Give every slot a reference point. "
            "Then say: neuron i belongs before neuron j if it leans toward anchor i more "
            "than neuron j does. With two neurons, that works."
        ) as v:
            self.play(FadeIn(head), Create(pl), run_time=1.0)
            self.play(LaggedStart(*[FadeIn(s, scale=1.5) for s in asq], lag_ratio=0.2),
                      FadeIn(alab), run_time=1.0)
            v.until(0.3)
            self.play(Write(rule), FadeIn(legend), run_time=1.6)

        with self.voice(
            "With three, it breaks. Here are three anchors and three neurons. Check each "
            "pair of slots. Every test passes."
        ) as v:
            self.play(LaggedStart(*[FadeIn(d, scale=2) for d in wd], lag_ratio=0.2),
                      FadeIn(slots), run_time=1.2)
            v.until(0.55)
            self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in r1],
                                  lag_ratio=0.5), run_time=2.2)

        verdict = T("two orderings, both accepted", size=30, color=C_BAD)
        verdict.move_to(RIGHT * 2.7 + DOWN * 2.35)
        tag = lean_tag("pairwise_anchor_margin_refuted_d3")
        with self.voice(
            "Now rotate the labels in a cycle. Check again. Every pair still passes. Two "
            "different orderings, both accepted. Pairwise tests cannot see a three-way "
            "cycle."
        ) as v:
            # slot i now holds the neuron that used to sit in slot i+1 (a 3-cycle)
            self.play(slots[0].animate.move_to(slot_pos[1]),
                      slots[1].animate.move_to(slot_pos[2]),
                      slots[2].animate.move_to(slot_pos[0]),
                      FadeOut(r1), path_arc=-PI / 3, run_time=2.2)
            v.until(0.3)
            self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in r2],
                                  lag_ratio=0.5), run_time=2.0)
            v.until(0.6)
            self.play(FadeIn(verdict, scale=1.1), FadeIn(tag), run_time=0.8)
        self.wipe()

    # ---------------------------------------------------------------- chamber
    def chamber(self):
        head = T("Attempt 2: judge the whole assignment at once", size=32)
        head.to_edge(UP, buff=0.35)
        rule = M(r"\sum_{i}\,\bigl(w_i-w_{\pi(i)}\bigr)\cdot a_i\ \ \ge\ \ \delta\ >\ 0"
                 r"\qquad\text{for every rearrangement }\pi\neq\mathrm{id}", size=36)
        rule.next_to(head, DOWN, buff=0.5)
        uniq = M(r"w\in\mathcal C_\delta\ \ \text{and}\ \ w\circ\pi\in\mathcal C_\delta"
                 r"\ \ \Longrightarrow\ \ \pi=\mathrm{id}", size=38)
        uniq.move_to(LEFT * 3.3 + UP * 0.45)
        box = SurroundingRectangle(uniq, color=C_OK, buff=0.25, corner_radius=0.1,
                                   stroke_width=2.5)
        only = T("at most one ordering survives", size=26, color=C_OK)
        only.next_to(box, DOWN, buff=0.25)

        with self.voice(
            "The fix is to stop comparing pairs, and judge the whole assignment at once. "
            "Score an ordering by how well each neuron matches its own anchor, summed "
            "over all of them. Then require the chosen ordering to beat every "
            "rearrangement by a fixed margin."
        ) as v:
            self.play(FadeIn(head), run_time=0.6)
            v.until(0.2)
            self.play(Write(rule), run_time=3.0)

        tag = lean_tag("voronoi_lap_uniqueness", "witness2_s2_collapse_and_gap4_lift")
        with self.voice(
            "Now uniqueness is a theorem. If two orderings of the same neurons both pass, "
            "they are the same ordering."
        ):
            self.play(Write(uniq), run_time=1.6)
            self.play(Create(box), FadeIn(only), FadeIn(tag), run_time=0.9)

        wax = axes([-1.5, 1.5, 1], [-1.5, 1.5, 1], 3.6, 3.6, numbers=False)
        wax.move_to(RIGHT * 4.1 + DOWN * 1.05)
        wlab = VGroup(M("w_1", size=26, color=N1).next_to(wax, RIGHT, buff=0.1),
                      M("w_2", size=26, color=N2).next_to(wax, UP, buff=0.1))
        diag = DashedLine(wax.c2p(-1.5, -1.5), wax.c2p(1.5, 1.5), color=C_DIM, stroke_width=2.5)
        cham = Polygon(wax.c2p(-0.5, -1.5), wax.c2p(1.5, -1.5), wax.c2p(1.5, 0.5),
                       stroke_width=0, fill_color=C_OK, fill_opacity=0.3)
        band = Polygon(wax.c2p(-1.5, -1.5), wax.c2p(-0.5, -1.5), wax.c2p(1.5, 0.5),
                       wax.c2p(1.5, 1.5), stroke_width=0, fill_color=GREY, fill_opacity=0.22)
        clab = M(r"\mathcal C_\delta", size=34, color=C_OK).move_to(wax.c2p(1.2, -0.3))
        mlab = T("margin", size=20, color=C_DIM).rotate(PI / 4).move_to(wax.c2p(0.95, 0.45))
        A = Dot(wax.c2p(1, -1), radius=0.11, color=C_W).set_z_index(4)
        B = Dot(wax.c2p(-1, 1), radius=0.11, color=GREY_B).set_z_index(4)
        la = M("w", size=30, color=C_W).next_to(A, LEFT, buff=0.12)
        lb = M(r"w^{\mathrm{swap}}", size=30, color=GREY_B).next_to(B, RIGHT, buff=0.12)
        with self.voice(
            "In our two-neuron picture, that region is one side of the mirror, set back "
            "by the margin. Our original network is inside. Its twin is not."
        ) as v:
            self.play(Create(wax), FadeIn(wlab), Create(diag), run_time=1.0)
            self.play(FadeIn(band), FadeIn(cham), FadeIn(clab), FadeIn(mlab), run_time=1.0)
            v.until(0.55)
            self.play(FadeIn(A, scale=2), FadeIn(la), run_time=0.6)
            self.play(FadeIn(B, scale=2), FadeIn(lb), run_time=0.6)
        self.wipe()

    # ------------------------------------------------------------- no section
    def no_section(self):
        head = T("Could a continuous rule order every pair?", size=32).to_edge(UP, buff=0.35)
        tt = ValueTracker(0.0)
        sc = 2.4
        ctr = LEFT * 3.2 + DOWN * 0.3

        def u():
            t = tt.get_value()
            return np.array([1 - 2 * t, 3.2 * t * (1 - t), 0.0]) * sc

        ring_u = ParametricFunction(
            lambda t: ctr + np.array([1 - 2 * t, 3.2 * t * (1 - t), 0.0]) * sc,
            t_range=[0, 1], color=GREY_D, stroke_width=2)
        ring_v = ParametricFunction(
            lambda t: ctr - np.array([1 - 2 * t, 3.2 * t * (1 - t), 0.0]) * sc,
            t_range=[0, 1], color=GREY_D, stroke_width=2)
        P = always_redraw(lambda: Dot(ctr + u(), radius=0.14, color=N1).set_z_index(5))
        Q = always_redraw(lambda: Dot(ctr - u(), radius=0.14, color=N2).set_z_index(5))
        tagP = always_redraw(lambda: T("first", size=26, color=N1)
                             .next_to(ctr + u(), UP, buff=0.42))
        tagQ = always_redraw(lambda: T("second", size=26, color=N2)
                             .next_to(ctr - u(), DOWN, buff=0.42))
        spotR = Circle(radius=0.3, color=C_DIM, stroke_width=2).move_to(ctr + RIGHT * sc)
        spotL = Circle(radius=0.3, color=C_DIM, stroke_width=2).move_to(ctr + LEFT * sc)

        before = T(r"before: the \emph{right} point is first", size=28)
        after = T(r"after: the \emph{left} point is first", size=28)
        clash = T("same pair of points, so the answers must agree", size=28, color=C_BAD)
        col = VGroup(before, after, clash).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        col.move_to(RIGHT * 3.15 + UP * 0.7)
        thm = M(r"\nexists\ \text{continuous}\ \mathrm{sel}:\quad"
                r"\mathrm{sel}(u,v)=\mathrm{sel}(v,u)\in\{(u,v),\,(v,u)\}", size=32)
        thm.move_to(RIGHT * 2.2 + DOWN * 2.5)
        tag = lean_tag("no_continuous_s2_quotient_section_2d")

        with self.voice(
            "One last twist. Could a cleverer rule order every pair of neurons "
            "continuously, with no margin and no excluded zone? No."
        ) as v:
            self.play(FadeIn(head), Create(spotR), Create(spotL), run_time=1.0)
            self.add(P, Q, tagP, tagQ)
            self.play(FadeIn(before), run_time=0.7)

        with self.voice(
            "Take two points, and move them around each other until they have traded "
            "places. A continuous rule has to follow each point smoothly. But it must "
            "also give the same answer for the same pair. And this is the same pair, now "
            "in the opposite order."
        ) as v:
            self.play(Create(ring_u), Create(ring_v), run_time=0.8)
            self.play(tt.animate.set_value(1.0), run_time=5.0, rate_func=smooth)
            self.play(FadeIn(after), run_time=0.6)
            v.until(0.75)
            self.play(FadeIn(clash, shift=UP * 0.15), run_time=0.8)

        with self.voice(
            "So every canonical ordering has a seam somewhere. The margin is not a "
            "technicality. It is forced by the shape of the space."
        ):
            self.play(Write(thm), FadeIn(tag), run_time=1.8)
        self.wipe()

    # ------------------------------------------------------------------ outro
    def outro(self):
        head = T("What to remember", size=40).to_edge(UP, buff=0.6)
        rows = bullet_rows([
            ("Reordered copies are one function, but different points.",
             "They sit far apart in weight space, as mirror images."),
            ("Their weight average can be a different function.",
             "In the Lean witness the answer drops from one half to zero."),
            ("Canonical order needs a global rule with a margin.",
             "Pairwise tests fail at three neurons, and no continuous rule exists."),
        ])
        rows.next_to(head, DOWN, buff=0.75)
        with self.voice(
            "So: reordered copies sit far apart in weight space, their midpoint can be "
            "broken, and fixing the order takes a global rule with a margin."
        ) as v:
            self.play(FadeIn(head), run_time=0.6)
            self.play(FadeIn(rows[0], shift=RIGHT * 0.3), run_time=0.8)
            v.until(0.4)
            self.play(FadeIn(rows[1], shift=RIGHT * 0.3), run_time=0.8)
            v.until(0.7)
            self.play(FadeIn(rows[2], shift=RIGHT * 0.3), run_time=0.8)
        self.say("Next: how much can you learn about a network, just by asking it questions?")
        self.wait(0.8)
        self.wipe(run_time=1.0)
