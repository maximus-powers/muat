"""Style, narration and drawing helpers for the film of the paper
"A Meta Universal Approximation Theorem".

A scene is paced by its narration. `NarratedScene.voice` speaks one line, and the
animations inside the `with` block play while it is spoken. The maths lives in
`paper1_math.py`.
"""
import contextlib
import json
import os

from manim import *
from paper1_math import *
from paper1_speech import cache_key, is_kokoro, spoken

BG = "#0d1117"
PANEL = "#141a22"
config.background_color = BG
if os.environ.get("MUAT_TEX_CACHE"):
    os.makedirs(os.environ["MUAT_TEX_CACHE"], exist_ok=True)
    config.tex_dir = os.environ["MUAT_TEX_CACHE"]

# One meaning per colour, in every part.
C_W = BLUE_C        # weights, and the network they define
C_S = YELLOW_C      # probes and their readings
C_OK = GREEN_C      # what must be preserved, and what is within tolerance
C_BAD = RED_C       # error and failure
C_DIM = GREY_B      # secondary text
C_ALT = PURPLE_B    # a second candidate
C_EDIT = ORANGE     # the request and the edited target


def T(s: str, size: float = 34, color=WHITE, **kw) -> Tex:
    return Tex(s, font_size=size, color=color, **kw)


def M(*s: str, size: float = 40, color=WHITE, **kw) -> MathTex:
    return MathTex(*s, font_size=size, color=color, **kw)


def lines(rows, size: float = 24, color=C_DIM, buff: float = 0.1, edge=ORIGIN) -> VGroup:
    """Several short lines of text stacked as one block."""
    grp = VGroup(*[T(r, size=size, color=color) for r in rows])
    return grp.arrange(DOWN, buff=buff, aligned_edge=edge)


def polyline(ax: Axes, pts, **style) -> VMobject:
    """Exact piecewise-linear curve through data points (keeps ReLU kinks sharp)."""
    m = VMobject(**style)
    m.set_points_as_corners([ax.c2p(x, y) for x, y in pts])
    return m


def axes(x_range, y_range, x_length, y_length, numbers: bool = True, places: int = 0,
         xplaces: int = 0, **kw) -> Axes:
    """Dim axes; `places` sets the decimals on the y axis, `xplaces` on the x axis."""
    def cfg(p):
        return {"decimal_number_config": {"num_decimal_places": p, "color": C_DIM}}
    base = {"color": C_DIM, "stroke_width": 2, "include_numbers": numbers,
            "font_size": 22, "tick_size": 0.06}
    return Axes(x_range=x_range, y_range=y_range, x_length=x_length, y_length=y_length,
                tips=False, axis_config=base, x_axis_config=cfg(xplaces),
                y_axis_config=cfg(places), **kw)


# -------------------------------------------------------------------------- narration

_PIPE: dict = {}


def synthesize(text: str, voice: str, speed: float = 1.0) -> tuple[str, float]:
    """The cached 48 kHz recording of one narration line, as (path, seconds).

    Orpheus voices are recorded beforehand by the speech step of `render_app.py`.
    Kokoro voices are synthesized here on first use. With MUAT_TTS=off nothing is
    read and the length is estimated from the word count, which is enough to
    preview layout."""
    if os.environ.get("MUAT_TTS", "on") == "off":
        return "", max(1.2, len(text.split()) / 2.6)
    import soundfile as sf

    cache_dir = os.environ.get("MUAT_TTS_CACHE", "/tmp/muat_tts")
    os.makedirs(cache_dir, exist_ok=True)
    wav = os.path.join(cache_dir, f"{cache_key(text, voice, speed)}.wav")
    if not os.path.exists(wav):
        if not is_kokoro(voice):
            raise RuntimeError(f"no recording for voice {voice} of the line: {text[:70]}")
        from kokoro import KPipeline
        from scipy.signal import resample_poly

        lang = voice[0]
        if lang not in _PIPE:
            _PIPE[lang] = KPipeline(lang_code=lang)
        chunks = []
        for _, _, audio in _PIPE[lang](spoken(text, voice), voice=voice, speed=speed):
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().numpy()
            chunks.append(np.asarray(audio, dtype=np.float32))
        pcm = resample_poly(np.concatenate(chunks), 2, 1).astype(np.float32)
        tmp = wav + ".tmp.wav"
        sf.write(tmp, pcm, 48_000, subtype="PCM_16")
        os.replace(tmp, wav)
    return wav, float(sf.info(wav).duration)


class _Line:
    """One spoken line while it plays."""

    def __init__(self, scene: "NarratedScene", start: float, seconds: float):
        self.scene, self.start, self.seconds = scene, start, seconds

    def until(self, frac: float) -> None:
        """Hold until `frac` of the line has been spoken."""
        left = self.start + frac * self.seconds - self.scene.now()
        if left > 1 / 30:
            self.scene.wait(left)

    def left(self, floor: float = 0.6) -> float:
        """Seconds of the line still to be spoken (at least `floor`)."""
        return max(floor, self.start + self.seconds - self.scene.now())


class NarratedScene(Scene):
    """A Scene whose pacing is driven by spoken narration."""

    voice_name = os.environ.get("MUAT_VOICE", "zac")

    def setup(self):
        super().setup()
        self._cues: list[dict] = []
        self._marks: list[float] = []
        self._beats: list[dict] = []
        self._keep: list[Mobject] = []
        self._beat: Mobject | None = None

    def now(self) -> float:
        return float(self.renderer.time)

    @contextlib.contextmanager
    def voice(self, text: str, pad: float = 0.45):
        """Speak `text`; the block's animations play under it. The block ends no
        earlier than the line does, plus `pad` seconds of quiet."""
        wav, seconds = synthesize(text, self.voice_name)
        start = self.now()
        self._cues.append({"t": start, "wav": wav, "dur": seconds, "text": text})
        yield _Line(self, start, seconds)
        left = start + seconds + pad - self.now()
        if left > 1 / 30:
            self.wait(left)
        self._marks.append(self.now() - 0.05)

    def wipe(self, *keep: Mobject, run_time: float = 0.7) -> None:
        """Fade everything out except `keep` and the chapter mark."""
        stay = [*keep, *self._keep, *([self._beat] if self._beat is not None else [])]
        gone = [m for m in self.mobjects if not any(m is k for k in stay)]
        for m in gone:
            for sub in m.get_family():
                sub.clear_updaters()
        if gone:
            self.play(*[FadeOut(m) for m in gone], run_time=run_time)

    def chapter(self, number: str, title: str, parent: str = "", sub: str = "",
                hold: float = 1.3, mark_width: float = 6.0) -> None:
        """Chapter card carrying the paper's section number and title. `parent` names
        the enclosing section above the title and `sub` adds a line below it. The
        title then shrinks into a mark in the top left corner."""
        big = T(f"{number}\\ \\ $\\cdot$\\ \\ {title}", size=50)
        if big.width > 12.4:
            big.scale_to_fit_width(12.4)
        extra = VGroup()
        if parent:
            extra.add(T(parent, size=30, color=C_DIM).next_to(big, UP, buff=0.45))
        if sub:
            extra.add(T(sub, size=32, color=C_DIM).next_to(big, DOWN, buff=0.4))
        self.play(FadeIn(big, shift=UP * 0.2), FadeIn(extra), run_time=0.7)
        self.wait(hold)
        self._marks.append(self.now() - 0.05)
        small = big.copy().scale(0.48).set_color(C_DIM)
        if small.width > mark_width:
            small.scale_to_fit_width(mark_width)
        small.to_corner(UL, buff=0.3)
        self.play(Transform(big, small), FadeOut(extra), run_time=0.8)
        self._keep.append(big)

    def beat(self, name: str, plain: str = "") -> None:
        """Name the paragraph or statement of the paper that is now on screen. The
        name sits beside the chapter mark and goes into the section breakdown, where
        `plain` replaces a name that contains TeX."""
        label = VGroup(M(r"\triangleright", size=22, color=C_S), T(name, size=22, color=C_DIM))
        label.arrange(RIGHT, buff=0.14)
        if self._keep:
            label.next_to(self._keep[-1], RIGHT, buff=0.3)
        else:
            label.to_corner(UL, buff=0.3)
        self._beats.append({"t": self.now(), "name": plain or name})
        old, self._beat = self._beat, label
        self.play(FadeIn(label), *([FadeOut(old)] if old is not None else []), run_time=0.3)

    def tear_down(self):
        path = os.environ.get("MUAT_CUES")
        if path:
            with open(path, "w") as f:
                json.dump({"cues": self._cues, "marks": self._marks,
                           "beats": self._beats}, f)
        super().tear_down()


# ---------------------------------------------------------------------------- drawing


class Rays:
    """Oblique view of the two-ray domain: ray 1 runs to the right, ray 2 comes toward
    the viewer, and function values rise straight up."""

    def __init__(self, origin, reach: float = 3.2, rise: float = 2.0,
                 depth=(-0.58, -0.34)):
        self.o = np.array(origin, dtype=float)
        self.e = {1: np.array([reach, 0.0, 0.0]),
                  2: reach * np.array([depth[0], depth[1], 0.0])}
        self.up = np.array([0.0, rise, 0.0])

    def p(self, ray: int, x: float, y: float = 0.0) -> np.ndarray:
        return self.o + x * self.e[ray] + y * self.up

    def floor(self) -> VGroup:
        """The two rays, the unit square they span and the value axis."""
        out = VGroup()
        for ray in (1, 2):
            line = Line(self.p(ray, 0), self.p(ray, 1.1), color=C_DIM, stroke_width=3)
            tick = Line(self.p(ray, 1, -0.04), self.p(ray, 1, 0.04), color=C_DIM,
                        stroke_width=3)
            out.add(VGroup(line, tick))
        square = Polygon(self.p(1, 0), self.p(1, 1), self.p(1, 1) + self.e[2], self.p(2, 1),
                         stroke_color=GREY_D, stroke_width=1.5, fill_color=PANEL,
                         fill_opacity=0.75).set_z_index(-3)
        value = Line(self.o, self.o + 1.12 * self.up, color=GREY_D, stroke_width=2)
        out.add(square, value)
        return out

    def corners(self, ray: int, slope: float) -> list[np.ndarray]:
        """Corner points of x -> relu(slope * x - 1) along a ray, for x in [0, 1]."""
        if slope <= 1.0 + 1e-6:
            return [self.p(ray, 0), self.p(ray, 1)]
        return [self.p(ray, 0), self.p(ray, 1 / slope), self.p(ray, 1, slope - 1)]

    def fin(self, ray: int, slope: float, color=WHITE, opacity: float = 0.2,
            width: float = 5, dashed: bool = False) -> VGroup:
        """The graph of relu(slope * x - 1) over a ray, with the area under it."""
        pts = self.corners(ray, slope)
        curve = VMobject(color=color, stroke_width=width).set_points_as_corners(pts)
        if dashed:
            curve = DashedVMobject(curve, num_dashes=26)
        base = self.p(ray, 1)
        area = pts[1:] + [base, pts[1]] if len(pts) == 3 else [pts[0], base, pts[0]]
        fill = VMobject(stroke_width=0, fill_color=color,
                        fill_opacity=opacity if len(pts) == 3 else 0.0)
        fill.set_points_as_corners(area)
        return VGroup(fill, curve)

    def tip(self, ray: int, slope: float) -> np.ndarray:
        return self.p(ray, 1, max(slope - 1.0, 0.0))


class ParamSquare:
    """The unit square of subjects: first coordinate to the right, second upward."""

    def __init__(self, center, side: float = 2.4):
        self.side = side
        self.box = Square(side_length=side, color=C_DIM, stroke_width=2,
                          fill_color=PANEL, fill_opacity=1.0).move_to(center)

    def p(self, u: float, v: float) -> np.ndarray:
        return self.box.get_corner(DL) + np.array([u * self.side, v * self.side, 0.0])


def slider(name: str, tracker: ValueTracker, lo: float, hi: float, length: float = 2.6,
           color=WHITE, places: int = 2, math: bool = True) -> VGroup:
    """A labelled track whose knob and readout follow `tracker`."""
    track = Line(LEFT * length / 2, RIGHT * length / 2, color=GREY_D, stroke_width=4)
    label = (M(name, size=32, color=color) if math else T(name, size=26, color=color))
    label.next_to(track, LEFT, buff=0.22)

    def at() -> np.ndarray:
        frac = (tracker.get_value() - lo) / (hi - lo)
        return track.point_from_proportion(float(np.clip(frac, 0, 1)))

    knob = always_redraw(lambda: Dot(at(), radius=0.1, color=color))
    value = DecimalNumber(tracker.get_value(), num_decimal_places=places, font_size=28,
                          color=color).next_to(track, RIGHT, buff=0.22)
    value.add_updater(lambda d: d.set_value(tracker.get_value()).next_to(track, RIGHT,
                                                                         buff=0.22))
    return VGroup(track, label, knob, value)


def live_number(fn, places: int = 2, size: float = 30, color=WHITE) -> DecimalNumber:
    """A number on screen that keeps showing `fn()`; position it with `move_to`."""
    num = DecimalNumber(fn(), num_decimal_places=places, font_size=size, color=color)
    num.add_updater(lambda d: d.set_value(fn()))
    return num


def net_icon(sizes=(2, 3, 1), width: float = 1.5, height: float = 1.1, color=C_W,
             node: float = 0.07) -> VGroup:
    """A small layered graph standing for a network. Returns VGroup(edges, nodes)."""
    layers = []
    for i, n in enumerate(sizes):
        x = -width / 2 + width * i / (len(sizes) - 1)
        ys = [0.0] if n == 1 else list(np.linspace(height / 2, -height / 2, n))
        layers.append([np.array([x, y, 0.0]) for y in ys])
    edges = VGroup(*[
        Line(a, b, color=color, stroke_width=1.5, stroke_opacity=0.55)
        for k in range(len(layers) - 1) for a in layers[k] for b in layers[k + 1]
    ])
    nodes = VGroup(*[Dot(p, radius=node, color=color) for layer in layers for p in layer])
    return VGroup(edges, nodes)


def mini_curve(fn, width: float, height: float, x_range=(0.0, 1.0), y_range=(0.0, 1.0),
               color=WHITE, stroke: float = 3, n: int = 81) -> VMobject:
    """Graph of `fn` scaled into a width by height box centred on the origin."""
    xs = np.linspace(x_range[0], x_range[1], n)
    span_x, span_y = x_range[1] - x_range[0], y_range[1] - y_range[0]
    pts = [[width * ((x - x_range[0]) / span_x - 0.5),
            height * ((float(fn(x)) - y_range[0]) / span_y - 0.5), 0.0] for x in xs]
    return VMobject(color=color, stroke_width=stroke).set_points_as_corners(pts)


def band(ax: Axes, lower, upper, x0: float, x1: float, color, opacity: float = 0.18,
         n: int = 241) -> Polygon:
    """Filled region between two functions on an Axes."""
    xs = np.linspace(x0, x1, n)
    pts = [ax.c2p(x, float(upper(x))) for x in xs]
    pts += [ax.c2p(x, float(lower(x))) for x in xs[::-1]]
    return Polygon(*pts, stroke_width=0, fill_color=color, fill_opacity=opacity)


def boxed(mobj: Mobject, color=C_S, buff: float = 0.18, width: float = 2.5) -> VMobject:
    return SurroundingRectangle(mobj, color=color, buff=buff, stroke_width=width,
                                corner_radius=0.1)


def card(width: float, height: float, color=GREY_D, stroke: float = 1.5) -> VMobject:
    """A rounded panel to group things on."""
    return RoundedRectangle(width=width, height=height, corner_radius=0.14,
                            stroke_color=color, stroke_width=stroke, fill_color=PANEL,
                            fill_opacity=1.0)


def chip(text: str, color=GREY_D, size: float = 26, pad: float = 0.5, height: float = 0.7,
         math: bool = False, text_color=WHITE) -> VGroup:
    """Short label in a rounded outline. Returns VGroup(box, label)."""
    lab = M(text, size=size, color=text_color) if math else T(text, size=size,
                                                              color=text_color)
    box = RoundedRectangle(width=lab.width + pad, height=height, corner_radius=0.12,
                           stroke_color=color, stroke_width=2, fill_color=PANEL,
                           fill_opacity=1.0)
    return VGroup(box, lab.move_to(box))


def flow_arrow(a, b, color=C_DIM, **kw) -> Arrow:
    return Arrow(a, b, buff=0.1, color=color, stroke_width=3, tip_length=0.16,
                 max_tip_length_to_length_ratio=0.5, **kw)


def weight_cells(levels, side: float = 0.27, color=C_W, cols: int = 1) -> VGroup:
    """A small block of shaded squares standing for a weight array."""
    cells = VGroup(*[
        Square(side_length=side, stroke_color=color, stroke_width=1.5, fill_color=color,
               fill_opacity=float(op)) for op in levels
    ])
    return cells.arrange_in_grid(cols=cols, buff=0.07)


def pointer(text: str, target: Mobject, direction=DOWN, color=C_DIM, size: float = 24,
            length: float = 0.45) -> VGroup:
    """A short note attached to part of a formula by a thin line."""
    note = T(text, size=size, color=color)
    start = target.get_critical_point(direction) + direction * 0.08
    stem = Line(start, start + direction * length, color=color, stroke_width=1.5)
    note.next_to(stem.get_end(), direction, buff=0.1)
    return VGroup(stem, note)
