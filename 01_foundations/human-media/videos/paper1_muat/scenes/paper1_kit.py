"""Style, narration and drawing helpers for the film of the paper
"A Meta Universal Approximation Theorem".

A scene is paced by its narration. `NarratedScene.voice` speaks one line, and the
animations inside the `with` block play while it is spoken. The maths lives in
`paper1_math.py`.

The film is grouped the way the paper is. Each of the five sections has an accent
colour and a background tint of its own, a chapter map opens it, and a running header
names it for as long as it lasts. Subsections of one section share all three, and the
header only moves on to the next chip, which carries a short name of the subsection.
"""
import contextlib
import json
import os

from manim import *
from paper1_math import *
from paper1_speech import cache_key, find_cue, is_kokoro, spoken, word_times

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

# The sections of the paper: title and subsections.
SECTIONS = {
    "1": ("From observations to weights", ()),
    "2": ("What observations determine",
          (("2.1", "External probes and realization fibers"),
           ("2.2", "Resolution of a fixed observation"))),
    "3": ("Synthesizing the receiver",
          (("3.1", "A common panel and feature bank"),
           ("3.2", "Weight selection for a prescribed receiver"),
           ("3.3", "Two-probe ReLU synthesis with noise"))),
    "4": ("Limits and costs",
          (("4.1", "What survives perfect identification?"),
           ("4.2", "What does noise cost?"),
           ("4.3", "When is a small receiver enough?"),
           ("4.4", "Which resources are necessary, and which suffice?"))),
    "5": ("Related literature and outlook", ()),
}
MAP_TITLE = {
    "1": ("From observations", "to weights"),
    "2": ("What observations", "determine"),
    "3": ("Synthesizing", "the receiver"),
    "4": ("Limits and costs",),
    "5": ("Related literature", "and outlook"),
}
# The running header has room for a short name only. The full title of a subsection is
# shown when it opens.
CHIP = {"2.1": "Probes and fibers", "2.2": "Resolution", "3.1": "Panel and feature bank",
        "3.2": "Weight selection", "3.3": "Two-probe ReLU synthesis",
        "4.1": "Perfect identification", "4.2": "Noise", "4.3": "Small receivers",
        "4.4": "Resources"}
# Chrome only: the header, the chapter map and the background. Pale on purpose, so
# that the colours above keep their meaning.
ACCENT = {"1": "#9db7d5", "2": "#b9a7e0", "3": "#86cfc4", "4": "#e0b98a", "5": "#a8d19a"}
ROOM = {"1": BG, "2": "#110f1a", "3": "#0b1415", "4": "#16110d", "5": "#0e140f"}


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


def recorded_pieces(wav: str) -> list[tuple[str, float]] | None:
    """The text and length of each piece of a recorded line, from the note the speech
    step leaves beside the recording. None when there is no note."""
    note = os.path.splitext(wav)[0] + ".json"
    if not wav or not os.path.exists(note):
        return None
    with open(note) as handle:
        return [(piece["text"], piece["seconds"]) for piece in json.load(handle)["pieces"]]


class _Line:
    """One spoken line while it plays."""

    def __init__(self, scene: "NarratedScene", start: float, seconds: float, text: str,
                 wav: str = ""):
        self.scene, self.start, self.seconds, self.text = scene, start, seconds, text
        self.times = word_times(text, seconds, recorded_pieces(wav))
        self.reached = 0

    def until(self, cue: str | float) -> None:
        """Hold until the words `cue` are about to be spoken. Cues are given in the
        order of the line. A number holds until that share of the line has passed."""
        if isinstance(cue, str):
            found = find_cue(self.times, cue, self.reached)
            if found < 0:
                raise ValueError(f"cue {cue!r} is not in the rest of: {self.text[:60]}")
            self.reached = found
            when = min(self.times[found][1], self.seconds)
        else:
            when = cue * self.seconds
        left = self.start + when - self.scene.now()
        if left > 1 / 30:
            self.scene.wait(left)

    def left(self, floor: float = 0.6) -> float:
        """Seconds of the line still to be spoken (at least `floor`)."""
        return max(floor, self.start + self.seconds - self.scene.now())


class NarratedScene(Scene):
    """A Scene whose pacing is driven by spoken narration. `section` is the number of
    the paper's section or subsection that the part covers."""

    voice_name = os.environ.get("MUAT_VOICE", "zac")
    section = "1"

    @property
    def major(self) -> str:
        return self.section.split(".")[0]

    def setup(self):
        super().setup()
        self.camera.background_color = ROOM[self.major]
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
        yield _Line(self, start, seconds, text, wav)
        left = start + seconds + pad - self.now()
        if left > 1 / 30:
            self.wait(left)
        self._marks.append(self.now() - 0.05)

    def wipe(self, *keep: Mobject, run_time: float = 0.7) -> None:
        """Clear the stage inside a section: everything drifts out except `keep`, the
        running header and the statement label."""
        stay = [*keep, *self._keep, *([self._beat] if self._beat is not None else [])]
        self._clear(stay, run_time, lambda m: FadeOut(m, shift=LEFT * 0.25))

    def _clear(self, stay: list, run_time: float, how) -> None:
        gone = [m for m in self.mobjects if not any(m is k for k in stay)]
        for m in gone:
            for sub in m.get_family():
                sub.clear_updaters()
        if gone:
            self.play(*[how(m) for m in gone], run_time=run_time)

    # ------------------------------------------------------------ section grouping
    def header(self, active: str = "") -> list[VMobject]:
        """The running header: the section in its accent colour and, for a section
        with subsections, one chip each. The chip of `active` carries its title."""
        title, subs = SECTIONS[self.major]
        accent = ACCENT[self.major]
        tick = Rectangle(width=0.06, height=0.3, stroke_width=0, fill_color=accent,
                         fill_opacity=1.0)
        name = T(f"{self.major}\\ \\ $\\cdot$\\ \\ {title}", size=22, color=accent)
        head = VGroup(tick, name).arrange(RIGHT, buff=0.16).to_corner(UL, buff=0.26)
        if not subs:
            return [head]
        codes = [code for code, _ in subs]
        chips = VGroup()
        for code, sub in subs:
            on = code == active
            done = bool(active) and codes.index(code) < codes.index(active)
            lab = T(f"{code}\\ \\ {CHIP.get(code, sub)}" if on else code, size=20,
                    color=WHITE if on else (accent if done else GREY_C))
            box = RoundedRectangle(width=lab.width + 0.3, height=0.32, corner_radius=0.09,
                                   stroke_color=accent if on else GREY_D, stroke_width=1.5,
                                   fill_color=accent,
                                   fill_opacity=0.22 if on else (0.08 if done else 0.0))
            chips.add(VGroup(box, lab.move_to(box)))
        chips.arrange(RIGHT, buff=0.12).next_to(head, RIGHT, buff=0.26)
        return [head, chips]

    def _chip(self) -> VMobject:
        """The chip of this part's subsection in the header on screen."""
        codes = [code for code, _ in SECTIONS[self.major][1]]
        return self._keep[-1][codes.index(self.section)]

    def _subsection_card(self) -> Tex:
        name = dict(SECTIONS[self.major][1])[self.section]
        big = T(f"{self.section}\\ \\ $\\cdot$\\ \\ {name}", size=46)
        if big.width > 12.2:
            big.scale_to_fit_width(12.2)
        return big

    def open_header(self, run_time: float = 0.8) -> None:
        """Bring in the running header without a chapter map."""
        self._keep = self.header(self.section if "." in self.section else "")
        self.play(*[FadeIn(m) for m in self._keep], run_time=run_time)

    def enter_section(self, line: str = "", after: str = "", hold: float = 1.0) -> None:
        """Open a section of the paper. The chapter map appears with this section lit
        and `line` is spoken over it. Its tile then becomes the running header. `after`
        names the section the film comes from, whose background fades into this one."""
        order = list(SECTIONS)
        tiles = chapter_map(self.major)
        mine = tiles[order.index(self.major)]
        veil = []
        if after:
            veil = [Rectangle(width=config.frame_width + 1, height=config.frame_height + 1,
                              stroke_width=0, fill_color=ROOM[after],
                              fill_opacity=1.0).set_z_index(-100)]
            self.add(*veil)
        self.play(FadeIn(tiles, scale=1.12), *[FadeOut(v) for v in veil], run_time=0.9)
        if line:
            with self.voice(line, pad=0.25):
                self.play(mine.animate.scale(1.06), run_time=0.8)
        else:
            self.wait(hold)
            self._marks.append(self.now() - 0.05)
        rest = [t for t in tiles if t is not mine]
        self.play(*[FadeOut(t) for t in rest], mine.animate.scale(1.3).move_to(ORIGIN),
                  run_time=0.7)
        self.wait(0.35)
        self._keep = self.header(self.section if "." in self.section else "")
        self.play(FadeOut(mine, target_position=self._keep[0].get_center(), scale=0.2),
                  *[FadeIn(m) for m in self._keep], run_time=0.8)
        if "." in self.section:
            big = self._subsection_card()
            self.play(FadeIn(big, shift=UP * 0.2), run_time=0.6)
            self.wait(hold)
            self._marks.append(self.now() - 0.05)
            self.play(FadeOut(big, target_position=self._chip().get_center(), scale=0.3),
                      run_time=0.7)

    def next_subsection(self, line: str = "", hold: float = 1.0) -> None:
        """Move on inside the same section. The header is on screen from the part
        before. Its chips step to this subsection while `line` is spoken."""
        codes = [code for code, _ in SECTIONS[self.major][1]]
        before = self.header(codes[codes.index(self.section) - 1])
        self._keep = self.header(self.section)
        self.add(before[0], before[1])
        self.wait(0.2)
        big = self._subsection_card()
        step = [FadeOut(before[1]), FadeIn(self._keep[1]), FadeIn(big, shift=LEFT * 0.4)]
        if line:
            with self.voice(line, pad=0.25):
                self.play(*step, run_time=0.9)
        else:
            self.play(*step, run_time=0.9)
            self.wait(hold)
            self._marks.append(self.now() - 0.05)
        self.remove(before[0])
        self.add(self._keep[0])
        self.play(FadeOut(big, target_position=self._chip().get_center(), scale=0.3),
                  run_time=0.7)

    def leave(self, stay: bool = False, run_time: float = 0.9) -> None:
        """End a part. With `stay` the running header remains, because the next part
        is a subsection of the same section. Otherwise everything recedes, as if the
        view pulled back to the chapter map."""
        self._beat = None
        if stay:
            self._clear(list(self._keep), run_time, lambda m: FadeOut(m, shift=LEFT * 0.25))
        else:
            self._clear([], run_time,
                        lambda m: FadeOut(m, target_position=0.85 * m.get_center(), scale=0.85))
        self.wait(0.25)

    def beat(self, name: str, plain: str = "") -> None:
        """Name the paragraph or statement of the paper that is now on screen. The
        name sits at the end of the running header and goes into the section
        breakdown, where `plain` replaces a name that contains TeX."""
        accent = ACCENT[self.major]
        label = VGroup(M(r"\triangleright", size=22, color=accent),
                       T(name, size=22, color=C_DIM))
        label.arrange(RIGHT, buff=0.14)
        if self._keep:
            label.next_to(self._keep[-1], RIGHT, buff=0.3)
            room = config.frame_width / 2 - 0.26 - label.get_left()[0]
            if label.width > room:
                label.scale(max(0.62, room / label.width), about_edge=LEFT)
        else:
            label.to_corner(UL, buff=0.26)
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


# ------------------------------------------------------------------------ chapter map


def map_tile(major: str, state: str) -> VGroup:
    """One tile of the chapter map: the section number, its title and a pip for each
    subsection. `state` is "on", "done" or "next"."""
    accent, on, done = ACCENT[major], state == "on", state == "done"
    box = RoundedRectangle(width=2.5, height=2.7, corner_radius=0.14,
                           stroke_color=accent if on else GREY_D,
                           stroke_width=2.5 if on else 1.5,
                           fill_color=accent if on or done else PANEL,
                           fill_opacity=0.16 if on else (0.06 if done else 1.0))
    number = T(major, size=46, color=accent if on or done else GREY_B)
    number.set_opacity(1.0 if on else 0.6).move_to(box.get_top() + DOWN * 0.55)
    title = lines(MAP_TITLE[major], size=22, color=WHITE if on else GREY_B, buff=0.08)
    title.move_to(box.get_center() + DOWN * 0.15)
    tile = VGroup(box, number, title)
    subs = SECTIONS[major][1]
    if subs:
        pips = VGroup(*[T(code, size=18, color=accent if on else GREY_C) for code, _ in subs])
        tile.add(pips.arrange(RIGHT, buff=0.22).move_to(box.get_bottom() + UP * 0.38))
    return tile


def chapter_map(active: str, y: float = 0.1) -> VGroup:
    """The five sections of the paper side by side. Sections before `active` are
    marked as done, `active` is lit in its accent, later ones wait."""
    order = list(SECTIONS)
    at = order.index(active)
    tiles = VGroup(*[map_tile(m, "on" if k == at else ("done" if k < at else "next"))
                     for k, m in enumerate(order)])
    return tiles.arrange(RIGHT, buff=0.2).move_to([0, y, 0])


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
