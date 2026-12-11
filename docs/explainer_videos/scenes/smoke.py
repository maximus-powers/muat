"""Pipeline smoke test: Tex, a plot, narration, a Lean tag."""
from common import *


class Main(NarratedScene):
    def construct(self):
        with self.voice("This is a short test of the narration pipeline."):
            self.title_card(0, "Smoke test", "Manim, LaTeX and a local voice")
        self.wipe()
        ax = Axes(x_range=[-2, 2, 1], y_range=[-0.5, 2.5, 1], x_length=6, y_length=4,
                  tips=False, axis_config={"color": C_DIM})
        g = ax.plot(lambda x: relu(x), color=C_W)
        eq = M(r"f(x)=w_{\text{out}}\,\mathrm{relu}(w_{\text{in}}\,x)").to_edge(UP)
        tag = lean_tag("probe_gauge_and_cross_arch_invariant")
        with self.voice("Here is a ReLU neuron, with one weight going in and one coming out."):
            self.play(Create(ax), Write(eq), run_time=1.5)
            self.play(Create(g), FadeIn(tag), run_time=1.5)
