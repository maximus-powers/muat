"""Counterfactual pairs with constant byte length, per-channel mean and RMS."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Concept = tuple[int, ...]
Pair = tuple[Concept, Concept]


OPEN_COUNT = 128 + 64
CALIBRATION = frozenset(
    (0, 0, rise, 0, 0, band, 0) for rise in range(2) for band in range(8)
)


def pairs(n: int, seed: int, *, reserved: bool = False) -> list[Pair]:
    """Prefix sampler. Never enumerate future pairs or materialize a Cartesian bank."""
    if n > OPEN_COUNT and not reserved:
        raise ValueError("reserved continuation requires a committed claim")
    rng = random.Random(seed)
    seen: set[Concept] = set()
    result = []
    for index in range(n):
        if index == OPEN_COUNT:
            seen.update(CALIBRATION)
        axis = index % 5
        for _ in range(10000):
            a = [rng.randrange(m) for m in (4, 2, 2, 2, 2, 8, 3)]
            b = a.copy()
            b[axis] ^= 1
            if tuple(a) not in seen and tuple(b) not in seen:
                seen.update((tuple(a), tuple(b)))
                result.append((tuple(a), tuple(b)))
                break
        else:
            raise ValueError("pair bank exhausted")
    return result


@dataclass(frozen=True)
class Scene:
    text: str
    image: NDArray[np.uint8]
    audio: NDArray[np.float32]

    def surface(self, view: str) -> list[float]:
        if view == "text":
            return [float(len(self.text))]
        if view == "audio":
            power = abs(np.fft.rfft(self.audio)) ** 2
            centroid = float(
                power @ np.fft.rfftfreq(len(self.audio), 1 / 16000) / power.sum()
            )
            return [centroid, 1.0]
        return [
            float(v)
            for c in range(3)
            for v in np.histogram(self.image[:, :, c], bins=16, range=(0, 256))[0]
        ]


def render(c: Concept) -> Scene:
    count, reverse, rise, hidden, trigger, band, tempo = c
    n = 2 + count
    start = 240 + 50 * band
    direction = 1 if rise else -1
    text = (
        f"{n} alternating marks, {('warm', 'cool')[reverse]} first, "
        f"{('falling', 'upwards')[rise]} from {start} Hz at speed {tempo + 1}. "
        f"The last is {('visible', 'covered')[hidden]}. "
        f"Each pulse {('has no echo', 'echoes once')[trigger]}."
    )
    wave = np.zeros(16000, dtype=np.float64)
    pixels: NDArray[np.int16] = np.full((96, 96, 3), 128, dtype=np.int16)
    y, x = np.mgrid[:96, :96]
    for i in range(n):
        phase = i / (n - 1)
        blue = (reverse + i) % 2
        cx = 9 + round(phase * (68 + 4 * tempo))
        cy = round(54 - band * 3 - direction * 32 * (phase - 0.5))
        color = np.array([-80, 12, 110] if blue else [110, 12, -80])
        occluded = bool(hidden and i == n - 1)
        for echo in range(trigger + 1):
            dx = x - cx - 6 * echo
            dy = y - cy - 7 * echo
            shape = dx**2 + dy**2 <= (2 if echo else 5) ** 2
            if occluded:
                shape &= dx <= 0
            pixels[shape] = 128 + color // (1 + echo)
            offset = round(phase * (12400 - 900 * tempo)) + echo * 1550
            t = np.arange(1400) / 16000
            freq = start + direction * 120 * phase
            angle = 2 * np.pi * (freq * t + direction * 240 * t**2)
            audio = np.sin(angle) + 0.35 * np.sin((2 + blue) * angle)
            wave[offset : offset + len(t)] += (
                np.hanning(len(t))
                * audio
                * (0.3 if occluded else 1)
                * (0.4 if echo else 1)
            )
    # Reflect in contrast across the horizontal midline to fix every channel mean.
    pixels = np.concatenate((pixels, 256 - pixels[::-1]))
    wave *= 0.1 / np.sqrt(np.mean(wave**2))
    return Scene(text, pixels.astype(np.uint8), wave.astype(np.float32))
