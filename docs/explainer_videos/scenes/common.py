"""Shared style, narration and layout helpers for the MUAT explainer videos."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re

import numpy as np
from manim import *

BG = "#0d1117"
config.background_color = BG
if os.environ.get("MUAT_TEX_CACHE"):
    os.makedirs(os.environ["MUAT_TEX_CACHE"], exist_ok=True)
    config.tex_dir = os.environ["MUAT_TEX_CACHE"]

# One meaning per colour, across every episode.
C_W = BLUE_C        # weights / weight space
C_S = YELLOW_C      # signatures, probes, activations (what we observe)
C_OK = GREEN_C      # preserved / correct / proven
C_BAD = RED_C       # broken / collateral damage / impossible
C_DIM = GREY_B      # secondary text
C_ALT = PURPLE_B    # a second architecture / second world
C_EDIT = ORANGE     # requested edit / target behaviour

SERIES = r"Weight space \& activation space"

_PIPE = {}


def relu(x):
    return np.maximum(0.0, x)


def T(s: str, size: float = 34, color=WHITE, **kw) -> Tex:
    return Tex(s, font_size=size, color=color, **kw)


def M(*s: str, size: float = 40, color=WHITE, **kw) -> MathTex:
    return MathTex(*s, font_size=size, color=color, **kw)


def lean_tag(*names: str) -> VGroup:
    """Small footer naming the Lean theorem(s) behind what is on screen."""
    badge = Tex(r"\textsf{Lean 4}\ $\checkmark$", font_size=22, color=C_OK)
    rows = VGroup(*[
        Tex(r"\texttt{" + n.replace("_", r"\_") + "}", font_size=21, color=C_DIM)
        for n in names
    ]).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
    grp = VGroup(badge, rows).arrange(RIGHT, buff=0.2, aligned_edge=UP)
    grp.to_corner(DL, buff=0.28)
    return grp


def panel(width: float, height: float, title: str | None = None, color=GREY_D) -> VGroup:
    box = RoundedRectangle(width=width, height=height, corner_radius=0.12,
                           stroke_color=color, stroke_width=1.5,
                           fill_color="#141a22", fill_opacity=1.0)
    grp = VGroup(box)
    if title:
        lab = T(title, size=24, color=C_DIM).next_to(box.get_top(), DOWN, buff=0.14)
        grp.add(lab)
    return grp


def cross(mobj: Mobject, color=C_BAD, scale: float = 1.0) -> VGroup:
    c = mobj.get_center()
    r = 0.5 * max(mobj.width, mobj.height) * scale
    return VGroup(
        Line(c + r * UL, c + r * DR, color=color, stroke_width=6),
        Line(c + r * UR, c + r * DL, color=color, stroke_width=6),
    )


def _speakable(text: str) -> str:
    return re.sub(r"\bReLU\b", "[ReLU](/ɹˈɛlu/)", text)


def synthesize(text: str, voice: str, speed: float = 1.0) -> tuple[str, float]:
    """Text to a cached 48 kHz WAV via local Kokoro TTS. Returns (path, seconds)."""
    if os.environ.get("MUAT_TTS", "on") == "off":
        return "", max(1.2, len(text.split()) / 2.6)
    import soundfile as sf

    cache = os.environ.get("MUAT_TTS_CACHE", "/tmp/muat_tts")
    os.makedirs(cache, exist_ok=True)
    spoken = _speakable(text)
    key = hashlib.sha1(f"{voice}|{speed}|{spoken}".encode()).hexdigest()[:20]
    wav = os.path.join(cache, f"{key}.wav")
    if not os.path.exists(wav):
        from kokoro import KPipeline
        from scipy.signal import resample_poly

        lang = voice[0]
        if lang not in _PIPE:
            _PIPE[lang] = KPipeline(lang_code=lang)
        chunks = []
        for _, _, audio in _PIPE[lang](spoken, voice=voice, speed=speed):
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().numpy()
            chunks.append(np.asarray(audio, dtype=np.float32))
        pcm = resample_poly(np.concatenate(chunks), 2, 1).astype(np.float32)
        tmp = wav + ".tmp.wav"
        sf.write(tmp, pcm, 48_000, subtype="PCM_16")
        os.replace(tmp, wav)
    return wav, float(sf.info(wav).duration)


class _Voice:
    def __init__(self, scene: NarratedScene, t0: float, dur: float):
        self.scene, self.t0, self.dur = scene, t0, dur

    def until(self, frac: float) -> None:
        """Hold until `frac` of this narration line has been spoken."""
        left = self.t0 + frac * self.dur - self.scene.renderer.time
        if left > 1 / 30:
            self.scene.wait(left)

    def left(self, floor: float = 0.6) -> float:
        """Seconds of this line still to be spoken (at least `floor`)."""
        return max(floor, self.t0 + self.dur - self.scene.renderer.time)


class NarratedScene(Scene):
    """A Scene whose pacing is driven by spoken narration."""

    voice_name = os.environ.get("MUAT_VOICE", "af_heart")

    def setup(self):
        super().setup()
        self._cues: list[dict] = []
        self._marks: list[float] = []

    @contextlib.contextmanager
    def voice(self, text: str, pad: float = 0.45):
        wav, dur = synthesize(text, self.voice_name)
        t0 = float(self.renderer.time)
        self._cues.append({"t": t0, "wav": wav, "dur": dur, "text": text})
        yield _Voice(self, t0, dur)
        left = t0 + dur + pad - float(self.renderer.time)
        if left > 1 / 30:
            self.wait(left)
        self._marks.append(float(self.renderer.time) - 0.05)

    def say(self, text: str, pad: float = 0.45) -> None:
        with self.voice(text, pad=pad):
            pass

    def wipe(self, *keep: Mobject, run_time: float = 0.7) -> None:
        gone = [m for m in self.mobjects if m not in keep]
        for m in gone:
            for sub in m.get_family():
                sub.clear_updaters()
        if gone:
            self.play(*[FadeOut(m) for m in gone], run_time=run_time)

    def title_card(self, number: int, title: str, subtitle: str) -> None:
        kicker = T(SERIES + r"\ \ $\cdot$\ \ " + str(number), size=26, color=C_DIM)
        ttl = T(title, size=62)
        rule = Line(LEFT * 2.2, RIGHT * 2.2, color=C_W, stroke_width=3)
        sub = T(subtitle, size=30, color=C_DIM)
        grp = VGroup(kicker, ttl, rule, sub).arrange(DOWN, buff=0.38)
        self.play(FadeIn(kicker, shift=DOWN * 0.2), run_time=0.6)
        self.play(Write(ttl), Create(rule), run_time=1.4)
        self.play(FadeIn(sub, shift=UP * 0.2), run_time=0.7)
        self._title = grp

    def tear_down(self):
        path = os.environ.get("MUAT_CUES")
        if path:
            with open(path, "w") as f:
                json.dump({"cues": self._cues, "marks": self._marks}, f)
        super().tear_down()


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


def bullet_rows(items, size: float = 32, buff: float = 0.55) -> VGroup:
    rows = VGroup()
    for head, body in items:
        dot = Dot(radius=0.07, color=C_W)
        h = T(head, size=size)
        b = T(body, size=size * 0.78, color=C_DIM)
        txt = VGroup(h, b).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        row = VGroup(dot, txt).arrange(RIGHT, buff=0.3, aligned_edge=UP)
        dot.shift(DOWN * 0.1)
        rows.add(row)
    rows.arrange(DOWN, aligned_edge=LEFT, buff=buff)
    return rows
