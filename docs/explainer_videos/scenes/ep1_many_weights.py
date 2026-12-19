"""Episode 1 - Many weights, one function.

Lean sources:
  probe_gauge_and_cross_arch_invariant            (ProbeTomography)
  balanced_relu_gauge_invariance_vs_raw_weight_fragility (MuatExtensions, wave 2)
  dual_mode_and_ordered_history, clause 1         (AdditiveSuperposition)
"""
from common import *


class Main(NarratedScene):
    def construct(self):
        self.intro()
        self.tiny_net()
        self.orbit()
        self.bigger_gauge()
        self.signature()
        self.invariance()
        self.no_decoder()
        self.outro()

    # ------------------------------------------------------------------ intro
    def intro(self):
        with self.voice(
            "A neural network is a long list of numbers. Its weights. But what we care "
            "about is what it does. Its behavior. And the relationship between those two "
            "is surprisingly lopsided."
        ):
            self.title_card(1, "Many weights, one function",
                            "gauge symmetry, and what a signature can see")
        self.wipe()

    # --------------------------------------------------------------- tiny net
    def tiny_net(self):
        xn = Circle(radius=0.45, color=WHITE, stroke_width=3).move_to(LEFT * 3.4)
        hn = Circle(radius=0.55, color=C_S, stroke_width=3)
        yn = Circle(radius=0.45, color=WHITE, stroke_width=3).move_to(RIGHT * 3.4)
        xl = M("x", size=36).move_to(xn)
        hl = T("ReLU", size=24, color=C_S).move_to(hn)
        yl = M("f(x)", size=28).move_to(yn)
        e1 = Arrow(xn.get_right(), hn.get_left(), buff=0.1, color=C_W, stroke_width=5,
                   max_tip_length_to_length_ratio=0.09)
        e2 = Arrow(hn.get_right(), yn.get_left(), buff=0.1, color=C_W, stroke_width=5,
                   max_tip_length_to_length_ratio=0.09)
        l1 = M(r"w_{\mathrm{in}}", color=C_W, size=40).next_to(e1, UP, buff=0.15)
        l2 = M(r"w_{\mathrm{out}}", color=C_W, size=40).next_to(e2, UP, buff=0.15)
        net = VGroup(xn, hn, yn, xl, hl, yl, e1, e2, l1, l2).move_to(UP * 1.0)
        eq = M(r"f(x)", "=", r"w_{\mathrm{out}}", r"\cdot", r"\mathrm{relu}(",
               r"w_{\mathrm{in}}", r"\cdot\, x)", size=46).next_to(net, DOWN, buff=1.0)
        eq[2].set_color(C_W)
        eq[5].set_color(C_W)

        with self.voice(
            "Take the smallest network you can imagine. One input, one hidden ReLU neuron, "
            "one output. It has just two weights. One going in. One coming out."
        ) as v:
            self.play(LaggedStart(FadeIn(VGroup(xn, xl)), FadeIn(VGroup(hn, hl)),
                                  FadeIn(VGroup(yn, yl)), lag_ratio=0.5), run_time=2.4)
            v.until(0.55)
            self.play(GrowArrow(e1), FadeIn(l1, shift=DOWN * 0.2), run_time=0.9)
            v.until(0.8)
            self.play(GrowArrow(e2), FadeIn(l2, shift=DOWN * 0.2), run_time=0.9)
        self.play(Write(eq), run_time=1.4)
        self.wait(0.4)
        self.net, self.eq = net, eq

    # ------------------------------------------------------------------ orbit
    def orbit(self):
        net, eq = self.net, self.eq
        u = ValueTracker(0.0)  # s = e^u ;  (w_in, w_out) = (s, 1/s)

        def s():
            return float(np.exp(u.get_value()))

        wax = axes([0, 4, 1], [0, 4, 1], 4.0, 4.0).move_to(LEFT * 3.9 + DOWN * 0.75)
        wlab = wax.get_axis_labels(M(r"w_{\mathrm{in}}", size=30, color=C_W),
                                   M(r"w_{\mathrm{out}}", size=30, color=C_W))
        wtitle = T("weight space", size=26, color=C_DIM).next_to(wax, UP, buff=0.45)
        fax = axes([-2, 2, 1], [-1, 3, 1], 5.0, 4.0).move_to(RIGHT * 3.5 + DOWN * 0.75)
        flab = fax.get_axis_labels(M("x", size=30), M("", size=30))
        ftitle = T("what the network computes", size=26, color=C_DIM)
        ftitle.next_to(fax, UP, buff=0.45)

        def out_curve():
            w_in, w_out = s(), 1 / s()
            return polyline(fax, [(-2, 0), (0, 0), (2, w_out * relu(w_in * 2))],
                            color=C_W, stroke_width=7)

        def hid_curve():
            xm = min(2.0, 3.0 / s())
            base = polyline(fax, [(-2, 0), (0, 0), (xm, s() * xm)], color=C_S,
                            stroke_width=3.5)
            return DashedVMobject(base, num_dashes=26, dashed_ratio=0.55)

        out_static = out_curve()
        out_graph = always_redraw(out_curve)
        hid_graph = always_redraw(hid_curve)
        dot = always_redraw(lambda: Dot(wax.c2p(s(), 1 / s()), radius=0.11, color=C_W)
                            .set_z_index(5))

        # live read-out
        lab_in = M(r"w_{\mathrm{in}} =", size=32, color=C_W)
        num_in = DecimalNumber(1.0, num_decimal_places=2, font_size=32, color=C_W)
        lab_out = M(r"w_{\mathrm{out}} =", size=32, color=C_W)
        num_out = DecimalNumber(1.0, num_decimal_places=2, font_size=32, color=C_W)
        read = VGroup(lab_in, num_in, lab_out, num_out).arrange(RIGHT, buff=0.18)
        lab_out.shift(RIGHT * 0.5)
        num_out.shift(RIGHT * 0.5)
        read.move_to(UP * 2.62 + LEFT * 3.7)
        num_in.add_updater(lambda d: d.set_value(s()))
        num_out.add_updater(lambda d: d.set_value(1 / s()))

        leg_out = VGroup(Line(ORIGIN, RIGHT * 0.6, color=C_W, stroke_width=7),
                         T("output", size=24)).arrange(RIGHT, buff=0.15)
        leg_hid = VGroup(DashedLine(ORIGIN, RIGHT * 0.6, color=C_S, stroke_width=3.5),
                         T("hidden activation", size=24, color=C_S)).arrange(RIGHT, buff=0.15)
        legend = VGroup(leg_out, leg_hid).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        legend.next_to(fax.c2p(-0.22, 2.55), LEFT, buff=0)

        with self.voice(
            "Set both weights to one, and you get this function. Flat for negative inputs, "
            "a ramp for positive ones."
        ):
            self.play(FadeOut(net), eq.animate.scale(0.72).to_edge(UP, buff=0.3),
                      run_time=1.0)
            self.play(Create(fax), FadeIn(flab), FadeIn(ftitle), run_time=1.0)
            self.play(Create(out_static), FadeIn(leg_out), run_time=1.3)
        self.remove(out_static)
        self.add(out_graph)

        with self.voice(
            "Now look at weight space, where every point is one setting of those two "
            "weights. Our network sits right here, at one, one."
        ) as v:
            self.play(Create(wax), FadeIn(wlab), FadeIn(wtitle), run_time=1.2)
            v.until(0.6)
            self.add(dot)
            self.play(Flash(wax.c2p(1, 1), color=C_W, flash_radius=0.35),
                      FadeIn(read), run_time=0.9)

        same = T(r"same function $\checkmark$", size=28, color=C_OK)
        same.next_to(fax.c2p(-0.22, 1.55), LEFT, buff=0)
        with self.voice(
            "Double the weight going in, and halve the weight coming out. The hidden "
            "neuron fires twice as hard, the output listens half as much, and the "
            "function does not change at all."
        ) as v:
            self.add(hid_graph)
            self.play(FadeIn(leg_hid), run_time=0.5)
            self.play(u.animate.set_value(np.log(2.0)), run_time=3.2)
            v.until(0.8)
            self.play(FadeIn(same, scale=1.15), run_time=0.7)

        hyp = wax.plot(lambda x: 1 / x, x_range=[0.25, 4.0], color=C_W, stroke_width=3,
                       stroke_opacity=0.55)
        hyp_lab = M(r"w_{\mathrm{in}}\, w_{\mathrm{out}} = 1", size=28, color=C_W)
        hyp_lab.move_to(wax.c2p(2.75, 1.25))
        with self.voice(
            "In fact, every setting that produces exactly this function lies on one curve."
        ):
            self.play(Create(hyp), run_time=2.0)
            self.play(FadeIn(hyp_lab), run_time=0.6)

        bound = M(r"\text{for every } M:\ \ w_{\mathrm{in}}^{2}+w_{\mathrm{out}}^{2} > M"
                  r"\ \text{ somewhere on the curve}", size=24)
        bound.move_to(RIGHT * 3.4 + DOWN * 3.2)
        with self.voice(
            "Slide along it, and the weights can change as much as you like. Name any "
            "distance, and there is a point on this curve farther than that from the "
            "origin, still computing the very same function."
        ) as v:
            self.play(u.animate.set_value(np.log(3.7)), run_time=2.2)
            self.play(u.animate.set_value(np.log(0.27)), run_time=4.0)
            self.play(FadeIn(bound, shift=UP * 0.2), run_time=0.7)
            self.play(u.animate.set_value(np.log(1.6)), run_time=max(1.5, v.left() - 0.2))

        tag = lean_tag("balanced_relu_gauge_invariance_vs_raw_weight_fragility")
        orbit_lab = T("gauge orbit", size=30, color=C_W).move_to(wax.c2p(2.3, 3.2))
        with self.voice(
            "This curve is called a gauge orbit. Moving along it changes the weights, "
            "and the hidden activations, but never the function."
        ):
            self.play(Write(orbit_lab), FadeIn(tag), run_time=1.0)
            self.play(u.animate.set_value(np.log(0.6)), run_time=2.5)
            self.play(u.animate.set_value(np.log(1.0)), run_time=1.8)
        self.wipe()

    # ----------------------------------------------------------- bigger gauge
    def bigger_gauge(self):
        cols = [TEAL_C, GOLD_C, MAROON_B]
        xn = Circle(radius=0.34, color=WHITE, stroke_width=3).move_to(LEFT * 4.2 + UP * 1.1)
        on = Circle(radius=0.34, color=WHITE, stroke_width=3).move_to(RIGHT * 4.2 + UP * 1.1)
        hpos = [UP * 2.6, UP * 1.1, DOWN * 0.4]
        hs = [Circle(radius=0.36, color=c, stroke_width=4, fill_color=c, fill_opacity=0.25)
              .move_to(p) for c, p in zip(cols, hpos)]
        k = ValueTracker(1.0)  # gauge scale applied to the middle neuron

        def edge(a, b, col, width_fn):
            return always_redraw(lambda: Line(a.get_center(), b.get_center(), buff=0.38,
                                              color=col, stroke_width=width_fn()))

        ins = [edge(xn, hs[i], cols[i], (lambda i=i: 4.0 * (k.get_value() if i == 1 else 1)))
               for i in range(3)]
        outs = [edge(hs[i], on, cols[i], (lambda i=i: 4.0 / (k.get_value() if i == 1 else 1)))
                for i in range(3)]
        xl = M("x", size=30).move_to(xn)
        ol = M("f", size=30).move_to(on)
        head = T("One hidden ReLU layer", size=30, color=C_DIM).to_edge(UP, buff=0.35)

        with self.voice(
            "Real networks have enormous gauge orbits. In any ReLU layer, you can scale a "
            "neuron's incoming weights up, and its outgoing weights down, by the same "
            "positive factor."
        ) as v:
            self.play(FadeIn(head), FadeIn(VGroup(xn, xl, on, ol)),
                      LaggedStart(*[GrowFromCenter(h) for h in hs], lag_ratio=0.2),
                      run_time=1.4)
            self.add(*ins, *outs)
            self.wait(0.3)
            v.until(0.45)
            times = M(r"\times\, s", size=34, color=C_EDIT).move_to(LEFT * 2.1 + UP * 1.5)
            div = M(r"\div\, s", size=34, color=C_EDIT).move_to(RIGHT * 2.1 + UP * 1.5)
            self.play(k.animate.set_value(2.6), FadeIn(times), FadeIn(div), run_time=2.4)

        with self.voice(
            "Or you can swap two neurons, carrying their weights along with them. "
            "Either way, the function never notices."
        ) as v:
            self.play(FadeOut(times), FadeOut(div), k.animate.set_value(1.0), run_time=1.0)
            self.play(Swap(hs[0], hs[2]), run_time=2.2)
            v.until(0.7)
            same = T(r"same function $\checkmark$", size=30, color=C_OK)
            same.next_to(on, DOWN, buff=0.5)
            self.play(FadeIn(same, scale=1.15), run_time=0.6)

        inv = M(r"E_i \;=\; \lVert w^{\mathrm{out}}_i\rVert^{2}\,"
                r"\bigl(\lVert w^{\mathrm{in}}_i\rVert^{2} + b_i^{2}\bigr)", size=40)
        inv.move_to(DOWN * 1.85)
        note = T("unchanged by rescaling, only reordered by a swap", size=26, color=C_DIM)
        note.next_to(inv, DOWN, buff=0.3)
        tag = lean_tag("balanced_relu_gauge_invariance_vs_raw_weight_fragility")
        with self.voice(
            "What does survive is a quantity like this one. Each neuron's incoming "
            "strength, times its outgoing strength. Coordinates that are blind to the "
            "gauge are the ones worth comparing."
        ):
            self.play(Write(inv), run_time=1.6)
            self.play(FadeIn(note, shift=UP * 0.15), FadeIn(tag), run_time=0.8)
        self.wipe()

    # -------------------------------------------------------------- signature
    def signature(self):
        ax = axes([-2, 2, 1], [-1, 3, 1], 6.0, 4.6).move_to(LEFT * 3.2 + DOWN * 0.1)
        graph = polyline(ax, [(-2, 0), (0, 0), (2, 2)], color=C_W, stroke_width=7)
        xs = [-1.5, -0.5, 0.5, 1.0, 1.5]
        pd = VGroup(*[Dot(ax.c2p(x, 0), radius=0.09, color=C_S) for x in xs])
        pl = VGroup(*[M(f"x_{i + 1}", size=26, color=C_S).next_to(pd[i], DOWN, buff=0.38)
                      for i in range(5)])
        gd = VGroup(*[Dot(ax.c2p(x, relu(x)), radius=0.09, color=C_S) for x in xs])
        stems = VGroup(*[DashedLine(ax.c2p(x, 0), ax.c2p(x, relu(x)), color=C_S,
                                    stroke_width=2.5) for x in xs if x > 0])
        head = T("Describe the network by its answers", size=32).to_edge(UP, buff=0.4)
        vec = Matrix([["0"], ["0"], ["0.5"], ["1"], ["1.5"]], v_buff=0.62,
                     bracket_h_buff=0.2).set_color(C_S).scale(0.9)
        vec.move_to(RIGHT * 4.3 + UP * 0.35)
        s_eq = M("s", "=", size=44, color=C_S).next_to(vec, LEFT, buff=0.25)
        name = T("signature", size=30, color=C_S).next_to(vec, UP, buff=0.35)
        defn = M(r"s_i = \varphi\bigl(f(x_i)\bigr)", size=38).next_to(vec, DOWN, buff=0.5)

        with self.voice(
            "So how should we describe a network? Here is a different idea. Ignore the "
            "weights, and ask it questions. Feed in a fixed list of probe inputs, and "
            "write down what comes out."
        ) as v:
            self.play(FadeIn(head), Create(ax), run_time=1.0)
            self.play(Create(graph), run_time=1.0)
            v.until(0.55)
            self.play(LaggedStart(*[FadeIn(d, scale=2) for d in pd], lag_ratio=0.15),
                      FadeIn(pl), run_time=1.4)
            self.play(LaggedStart(*[Create(st) for st in stems], lag_ratio=0.2),
                      LaggedStart(*[FadeIn(d, scale=2) for d in gd], lag_ratio=0.15),
                      run_time=1.4)

        with self.voice(
            "That list of responses is the network's signature. It is a point in a "
            "different space, one that records only behavior."
        ) as v:
            self.play(FadeIn(vec.get_brackets()), FadeIn(s_eq), run_time=0.6)
            self.play(LaggedStart(*[TransformFromCopy(gd[i], vec.get_entries()[i])
                                    for i in range(5)], lag_ratio=0.25), run_time=2.2)
            self.play(FadeIn(name, shift=DOWN * 0.15), run_time=0.5)
            v.until(0.6)
            self.play(Write(defn), run_time=1.2)
        self.wipe()

    # ------------------------------------------------------------- invariance
    def invariance(self):
        ua = ValueTracker(np.log(1.0))
        ub = ValueTracker(0.5)
        axA = axes([0, 3.5, 1], [0, 3.5, 1], 2.4, 2.4, numbers=False)
        axA.move_to(LEFT * 4.5 + UP * 1.65)
        axB = axes([0, 1.4, 1], [0, 1.4, 1], 2.4, 2.4, numbers=False)
        axB.move_to(LEFT * 4.5 + DOWN * 1.75)
        tA = T(r"architecture A: one hidden neuron", size=22, color=C_W)
        tA.next_to(axA, UP, buff=0.2)
        tB = T(r"architecture B: two hidden neurons", size=22, color=C_ALT)
        tB.next_to(axB, UP, buff=0.2)
        labA = VGroup(M(r"w_{\mathrm{in}}", size=22, color=C_W).next_to(axA, DOWN, buff=0.1),
                      M(r"w_{\mathrm{out}}", size=22, color=C_W).next_to(axA, LEFT, buff=0.1))
        labB = VGroup(M("a", size=24, color=C_ALT).next_to(axB, DOWN, buff=0.1),
                      M("b", size=24, color=C_ALT).next_to(axB, LEFT, buff=0.1))
        orbA = axA.plot(lambda x: 1 / x, x_range=[0.3, 3.4], color=C_W, stroke_width=3,
                        stroke_opacity=0.6)
        orbB = Line(axB.c2p(0.0, 1.0), axB.c2p(1.0, 0.0), color=C_ALT, stroke_width=3,
                    stroke_opacity=0.7)
        fB = M(r"f(x)=a\,\mathrm{relu}(x)+b\,\mathrm{relu}(x),\ \ a+b=1", size=22,
               color=C_ALT)
        fB.next_to(axB, RIGHT, buff=0.3, aligned_edge=DOWN)
        dA = always_redraw(lambda: Dot(axA.c2p(np.exp(ua.get_value()),
                                               np.exp(-ua.get_value())),
                                       radius=0.1, color=C_W).set_z_index(5))
        dB = always_redraw(lambda: Dot(axB.c2p(ub.get_value(), 1 - ub.get_value()),
                                       radius=0.1, color=C_ALT).set_z_index(5))
        axS = axes([0, 3, 1], [0, 3, 1], 3.3, 3.3, numbers=False)
        axS.move_to(RIGHT * 4.0 + UP * 0.55)
        tS = T("signature space", size=26, color=C_S).next_to(axS, UP, buff=0.25)
        sig = Dot(axS.c2p(1.7, 1.9), radius=0.13, color=C_S).set_z_index(5)
        sl = M("s", size=34, color=C_S).next_to(sig, UR, buff=0.08)
        arA = always_redraw(lambda: Arrow(dA.get_center(), sig.get_center(), buff=0.18,
                                          color=C_S, stroke_width=3, tip_length=0.2))
        arB = always_redraw(lambda: Arrow(dB.get_center(), sig.get_center(), buff=0.18,
                                          color=C_S, stroke_width=3, tip_length=0.2))
        thm = M(r"R_A(w_A)=R_B(w_B)\ \ \Longrightarrow\ \ "
                r"S\bigl(R_A(g\cdot w_A)\bigr)=S\bigl(R_B(w_B)\bigr)", size=28)
        thm.move_to(RIGHT * 2.9 + DOWN * 1.85)
        tag = lean_tag("probe_gauge_and_cross_arch_invariant")

        with self.voice(
            "Now the first theorem. Slide anywhere along a gauge orbit, and the "
            "signature does not move."
        ) as v:
            self.play(Create(axA), FadeIn(tA), FadeIn(labA), Create(orbA),
                      Create(axS), FadeIn(tS), run_time=1.3)
            self.add(dA)
            self.play(FadeIn(sig, scale=2), FadeIn(sl), run_time=0.5)
            self.add(arA)
            self.play(ua.animate.set_value(np.log(2.8)), run_time=1.8)
            self.play(ua.animate.set_value(np.log(0.4)), run_time=max(1.5, v.left()))

        with self.voice(
            "And take a completely different architecture, with its own, different weight "
            "space. Here, two hidden neurons instead of one. If it computes the same "
            "function, it lands on exactly the same signature."
        ) as v:
            self.play(Create(axB), FadeIn(tB), FadeIn(labB), Create(orbB), FadeIn(fB),
                      run_time=1.5)
            self.add(dB)
            v.until(0.55)
            self.add(arB)
            self.play(ub.animate.set_value(0.9), ua.animate.set_value(np.log(1.5)),
                      run_time=2.0)
            self.play(ub.animate.set_value(0.15), run_time=2.0)
            self.play(Flash(sig.get_center(), color=C_S, flash_radius=0.4), run_time=0.7)

        with self.voice(
            "The map from weights to behavior squashes each whole orbit down to a "
            "single point."
        ):
            self.play(Write(thm), FadeIn(tag), run_time=1.8)
            self.play(ub.animate.set_value(0.6), ua.animate.set_value(np.log(0.7)),
                      run_time=2.0)
        self.wipe()

    # ------------------------------------------------------------- no decoder
    def no_decoder(self):
        wax = axes([0, 3.5, 1], [0, 3.5, 1], 3.5, 3.5, numbers=False)
        wax.move_to(LEFT * 4.0 + UP * 0.55)
        wt = T("weight space", size=26, color=C_W).next_to(wax, UP, buff=0.25)
        orb = wax.plot(lambda x: 1 / x, x_range=[0.3, 3.4], color=C_W, stroke_width=3,
                       stroke_opacity=0.6)
        th1 = Dot(wax.c2p(0.5, 2.0), radius=0.11, color=C_W).set_z_index(5)
        th2 = Dot(wax.c2p(2.5, 0.4), radius=0.11, color=C_W).set_z_index(5)
        l1 = M(r"\theta_1", size=34, color=C_W).next_to(th1, LEFT, buff=0.55)
        l2 = M(r"\theta_2", size=34, color=C_W).next_to(th2, UL, buff=0.1)
        sax = axes([0, 3, 1], [0, 3, 1], 3.5, 3.5, numbers=False)
        sax.move_to(RIGHT * 4.0 + UP * 0.55)
        st = T("signature space", size=26, color=C_S).next_to(sax, UP, buff=0.25)
        sig = Dot(sax.c2p(1.6, 1.6), radius=0.13, color=C_S).set_z_index(5)
        sl = M("s", size=34, color=C_S).next_to(sig, RIGHT, buff=0.12)
        a1 = Arrow(th1.get_center(), sig.get_center(), buff=0.2, color=C_S, stroke_width=3,
                   tip_length=0.2)
        a2 = Arrow(th2.get_center(), sig.get_center(), buff=0.2, color=C_S, stroke_width=3,
                   tip_length=0.2)
        thm = M(r"\theta_1\neq\theta_2,\ \ R(\theta_1)=R(\theta_2)\ \ \Longrightarrow\ \ "
                r"\nexists\, D:\ \ D(S(\theta_1))=\theta_1\ \text{ and }\ "
                r"D(S(\theta_2))=\theta_2", size=30).move_to(DOWN * 2.45)
        tag = lean_tag("dual_mode_and_ordered_history")

        with self.voice(
            "That squashing has a price, and the price is also a theorem. Take two "
            "different weight settings that behave identically. They share a single "
            "signature."
        ) as v:
            self.play(Create(wax), FadeIn(wt), Create(orb), Create(sax), FadeIn(st),
                      run_time=1.3)
            v.until(0.4)
            self.play(FadeIn(th1, scale=2), FadeIn(l1), FadeIn(th2, scale=2), FadeIn(l2),
                      run_time=0.8)
            v.until(0.72)
            self.play(GrowArrow(a1), GrowArrow(a2), FadeIn(sig, scale=2), FadeIn(sl),
                      run_time=1.2)

        dec1 = CurvedArrow(sig.get_center() + UP * 0.22, th1.get_center() + UR * 0.2,
                           angle=0.9, color=C_EDIT, stroke_width=4, tip_length=0.22)
        dlab = M("D", size=36, color=C_EDIT).move_to(UP * 2.3 + LEFT * 0.6)
        dec2 = DashedVMobject(
            CurvedArrow(sig.get_center() + DOWN * 0.22, th2.get_center() + DR * 0.18,
                        angle=-0.6, color=C_EDIT, stroke_width=4, tip_length=0.22),
            num_dashes=18)
        with self.voice(
            "Now imagine a decoder that reads a signature and writes out weights. It "
            "receives one input, so it can return only one answer. It cannot hand back "
            "both."
        ) as v:
            self.play(Create(dec1), FadeIn(dlab), run_time=1.6)
            v.until(0.62)
            self.play(Create(dec2), run_time=1.0)
            x = cross(Dot(dec2.get_center(), radius=0.22))
            self.play(Create(x), run_time=0.5)
            self.play(Write(thm), FadeIn(tag), run_time=1.6)

        with self.voice(
            "From behavior alone, you can recover what a network does. You can never "
            "recover which weight file it came from."
        ):
            self.play(Indicate(sig, color=C_S, scale_factor=1.5), run_time=1.2)
        self.wipe()

    # ------------------------------------------------------------------ outro
    def outro(self):
        head = T("What to remember", size=40).to_edge(UP, buff=0.6)
        rows = bullet_rows([
            ("Many weights, one function.",
             "Rescaling and swapping neurons trace out gauge orbits."),
            ("A signature sees only the function.",
             "It is constant on every orbit, and shared across architectures."),
            ("Behavior never pins down the weight file.",
             "Going back from behavior to weights always involves a choice."),
        ])
        rows.next_to(head, DOWN, buff=0.75)
        with self.voice(
            "So raw weight space is the wrong place to measure how similar two networks "
            "are. The coordinates worth trusting are the ones that see only behavior."
        ) as v:
            self.play(FadeIn(head), run_time=0.6)
            self.play(FadeIn(rows[0], shift=RIGHT * 0.3), run_time=0.8)
            v.until(0.35)
            self.play(FadeIn(rows[1], shift=RIGHT * 0.3), run_time=0.8)
            v.until(0.7)
            self.play(FadeIn(rows[2], shift=RIGHT * 0.3), run_time=0.8)
        nxt = T(r"Next: \ the midpoint trap", size=30, color=C_S).to_edge(DOWN, buff=0.7)
        with self.voice(
            "Next: what goes wrong when you forget that, and average two copies of the "
            "same network."
        ):
            self.play(FadeIn(nxt, shift=UP * 0.2), run_time=0.8)
        self.wait(1.0)
        self.wipe(run_time=1.0)
