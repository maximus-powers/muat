"""Paired displays of the same comparison in four media."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np
from behavioral_fingerprinting import OmniModalProbeTuple
from numpy.typing import NDArray

from catalog import ROOT

Array = NDArray[np.float64]
CANDIDATES = 288


def media(path: str) -> Path:
    local = Path("/tmp/media") / path
    return local if local.is_file() else ROOT / path


def cases() -> list[tuple[int, int]]:
    # The first comparison is a separate fixed prototype, outside the probe pool.
    return [(99, 1), *[(a, b) for a in range(20, 44) for b in range(8, 20)]]


def panel() -> list[OmniModalProbeTuple]:
    return [
        OmniModalProbeTuple(
            (f"charts/{i}-0.png", f"charts/{i}-1.png"),
            (f"left = {a}; right = {b}", f"left = {b}; right = {a}"),
            (f"speech/{i}-0.wav", f"speech/{i}-1.wav"),
            (
                f"Left has {a} units. Right has {b} units. Which has more?",
                f"Left has {b} units. Right has {a} units. Which has more?",
            ),
        )
        for i, (a, b) in enumerate(cases())
    ]


def render() -> None:
    from PIL import Image, ImageDraw, ImageFont

    (ROOT / "charts").mkdir(exist_ok=True)
    (ROOT / "speech").mkdir(exist_ok=True)
    font = ImageFont.truetype("DejaVuSans.ttf", 19)
    for p, (a, b) in zip(panel(), cases(), strict=True):
        for side, (x, y) in enumerate(((a, b), (b, a))):
            img = Image.new("RGB", (224, 224), "white")
            draw = ImageDraw.Draw(img)
            for center, value, label in [(57, x, "Left"), (166, y, "Right")]:
                h = round(145 * value / max(x, y))
                draw.rectangle((center - 34, 185 - h, center + 34, 185), fill="#114b70")
                draw.text(
                    (center, 168 - h), str(value), fill="black", font=font, anchor="mm"
                )
                draw.text((center, 203), label, fill="black", font=font, anchor="mm")
            img.save(ROOT / p.rendered_image_or_chart[side])
            subprocess.run(
                [
                    "espeak-ng",
                    "-v",
                    "en-us",
                    "-s",
                    "175",
                    "-w",
                    str(ROOT / p.spoken_audio[side]),
                    p.deductive_reasoning_prompt[side],
                ],
                check=True,
            )


def sound(path: str) -> Array:
    from scipy.signal import resample_poly

    with wave.open(str(media(path)), "rb") as handle:
        if handle.getsampwidth() != 2 or handle.getnchannels() != 1:
            raise ValueError("unexpected speech format")
        x = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2") / 32768.0
        return np.asarray(
            resample_poly(x, 16000, handle.getframerate()), dtype=np.float64
        )


def observe(hidden: Array) -> dict[str, Array]:
    """Two fixed-prototype cosine logits and exact representation Jacobian."""
    if (
        hidden.ndim != 2
        or len(hidden) != 2 * (CANDIDATES + 1)
        or not np.isfinite(hidden).all()
    ):
        raise ValueError("incomplete response panel")
    norms = np.linalg.norm(hidden, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("zero response")
    unit = hidden / norms
    axis = unit[0] - unit[1]
    if np.linalg.norm(axis) < 1e-8:
        raise ValueError("indistinguishable prototypes")
    axis /= np.linalg.norm(axis)
    raw = unit[2:] @ axis
    gaps = raw[::2] - raw[1::2]
    if np.std(gaps) < 1e-9:
        raise ValueError("constant contrast")
    logits = np.column_stack((gaps, -gaps)) / 2
    logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    jac = (axis - raw[:, None] * unit[2:]) / norms[2:]
    # Derivative of paired log odds for a common additive perturbation.
    return {
        "hidden": unit[2::2] - unit[3::2],
        "logp": logp,
        "jac": jac[::2] - jac[1::2],
    }


if __name__ == "__main__":
    render()
