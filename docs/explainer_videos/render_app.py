"""Render the MUAT explainer videos on Modal (CPU only).

Each episode is a Manim scene in `scenes/<episode>.py` exposing a `Main` class.
Narration is synthesized inside the container with the open-source Kokoro TTS
model (no external speech API), cached on a Modal Volume, and muxed with ffmpeg.

Usage (from the directory containing this file):
    modal run render_app.py --episodes ep1_many_weights --quality l
    modal run render_app.py --episodes all --quality h --fetch
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

APP_NAME = "zeno-explainer-videos"
HERE = Path(__file__).parent
SCENES_REMOTE = "/root/scenes"
VOICES = ("af_heart", "am_michael", "bm_george")

EPISODES = (
    "ep1_many_weights",
    "ep2_midpoint_trap",
    "ep3_probes",
    "ep4_edits_dont_add",
    "ep5_network_writes_network",
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name("zeno-explainer-videos", create_if_missing=True)


def _warm() -> None:
    """Bake the TTS and ASR model weights into the image."""
    from faster_whisper import WhisperModel
    from kokoro import KPipeline

    for lang, voices in (("a", ("af_heart", "am_michael")), ("b", ("bm_george",))):
        pipe = KPipeline(lang_code=lang)
        for voice in voices:
            for _ in pipe("Warming up the narration voice.", voice=voice):
                pass
    WhisperModel("base.en", device="cpu", compute_type="int8")


image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "ffmpeg", "build-essential", "pkg-config", "python3-dev",
        "libcairo2-dev", "libpango1.0-dev",
        "texlive-latex-base", "texlive-latex-recommended", "texlive-latex-extra",
        "texlive-fonts-recommended", "dvisvgm", "cm-super", "espeak-ng",
    )
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(
        "manim==0.19.0", "kokoro>=0.9.4", "soundfile", "scipy",
        "faster-whisper", "pillow",
    )
    .run_function(_warm)
    .add_local_dir(str(HERE / "scenes"), SCENES_REMOTE)
)


def _sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=False, **kw)


def _probe_duration(path: str) -> float:
    out = _sh(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=nw=1:nk=1", path]).stdout.strip()
    return float(out)


def _srt_time(t: float) -> str:
    ms = round(t * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _contact_sheets(video: str, marks: list[float], episode: str) -> list[bytes]:
    """Grab the settled frame at the end of every narration block; tile 3x3."""
    import io

    from PIL import Image, ImageDraw

    tiles = []
    for i, t in enumerate(marks):
        png = f"/tmp/frames/{episode}_{i:03d}.png"
        Path(png).parent.mkdir(parents=True, exist_ok=True)
        _sh(["ffmpeg", "-y", "-ss", f"{max(t, 0):.3f}", "-i", video, "-frames:v", "1",
             "-vf", "scale=640:360", png])
        if Path(png).exists():
            im = Image.open(png).convert("RGB")
            ImageDraw.Draw(im).text((8, 6), f"#{i}  t={t:.1f}s", fill=(255, 120, 120))
            tiles.append(im)
    sheets = []
    for k in range(0, len(tiles), 9):
        group = tiles[k:k + 9]
        rows = (len(group) + 2) // 3
        sheet = Image.new("RGB", (1920, 360 * rows), (40, 40, 40))
        for j, im in enumerate(group):
            sheet.paste(im, ((j % 3) * 640, (j // 3) * 360))
        buf = io.BytesIO()
        sheet.save(buf, format="PNG", optimize=True)
        sheets.append(buf.getvalue())
    return sheets


@app.function(image=image, cpu=4, memory=8192, timeout=3600, volumes={"/vol": vol})
def render(episode: str, quality: str = "l", voice: str = "af_heart",
           fetch: bool = False, frames: str = "") -> dict:
    import os
    import time

    import numpy as np
    import soundfile as sf

    t_start = time.time()
    cues_path = f"/tmp/cues_{episode}.json"
    media = f"/tmp/media_{episode}"
    env = dict(os.environ)
    env.update({
        "MUAT_TTS_CACHE": "/vol/tts",
        "MUAT_TEX_CACHE": "/vol/tex",
        "MUAT_CUES": cues_path,
        "MUAT_VOICE": voice,
        "PYTHONPATH": SCENES_REMOTE,
    })
    cmd = ["python", "-m", "manim", "render", f"-q{quality}", "--fps", "30",
           "--disable_caching", "--media_dir", media, "-o", episode,
           f"{SCENES_REMOTE}/{episode}.py", "Main"]
    proc = _sh(cmd, env=env, cwd=SCENES_REMOTE)
    log = (proc.stdout[-3000:] + "\n--- stderr ---\n" + proc.stderr[-6000:])
    found = sorted(Path(media).glob(f"videos/**/{episode}.mp4"))
    if proc.returncode != 0 or not found:
        return {"episode": episode, "ok": False, "log": log}
    silent = str(found[0])
    meta = json.loads(Path(cues_path).read_text())
    cues, marks = meta["cues"], meta["marks"]
    total = _probe_duration(silent)

    # --- narration track ---
    sr = 48_000
    track = np.zeros(int((total + 0.25) * sr), dtype=np.float32)
    for c in cues:
        data, r = sf.read(c["wav"], dtype="float32")
        assert r == sr, r
        i = int(c["t"] * sr)
        n = min(len(data), len(track) - i)
        if n > 0:
            track[i:i + n] += data[:n]
    peak = float(np.max(np.abs(track))) or 1.0
    track = track / peak * 0.89
    wav = f"/tmp/{episode}.wav"
    sf.write(wav, track, sr, subtype="PCM_16")
    final = f"/tmp/{episode}_final.mp4"
    mux = _sh(["ffmpeg", "-y", "-i", silent, "-i", wav, "-map", "0:v", "-map", "1:a",
               "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
               final])
    if mux.returncode != 0:
        return {"episode": episode, "ok": False, "log": log + mux.stderr[-2000:]}

    srt = "".join(
        f"{i}\n{_srt_time(c['t'])} --> {_srt_time(c['t'] + c['dur'])}\n{c['text']}\n\n"
        for i, c in enumerate(cues, 1)
    )
    outdir = Path(f"/vol/out/{quality}")
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{episode}.mp4").write_bytes(Path(final).read_bytes())
    (outdir / f"{episode}.srt").write_text(srt)
    vol.commit()

    result = {
        "episode": episode, "ok": True, "duration": total, "n_cues": len(cues),
        "words": sum(len(c["text"].split()) for c in cues),
        "render_sec": round(time.time() - t_start, 1), "log": log[-1500:],
        "sheets": _contact_sheets(silent, marks, episode), "srt": srt,
    }
    if frames:
        times = [float(x) for x in frames.split(",") if x]
        result["frames"] = []
        for t in times:
            png = f"/tmp/{episode}_at_{t:.2f}.png"
            _sh(["ffmpeg", "-y", "-ss", f"{t:.3f}", "-i", silent, "-frames:v", "1", png])
            if Path(png).exists():
                result["frames"].append((t, Path(png).read_bytes()))
    if fetch:
        result["mp4"] = Path(final).read_bytes()
    return result


@app.function(image=image, cpu=4, memory=8192, timeout=1800, volumes={"/vol": vol})
def check_narration(episode: str, quality: str = "l") -> list[dict]:
    """Round-trip the narration through Whisper to flag garbled lines."""
    import re

    from faster_whisper import WhisperModel

    vol.reload()
    srt = Path(f"/vol/out/{quality}/{episode}.srt").read_text()
    mp4 = f"/vol/out/{quality}/{episode}.mp4"
    model = WhisperModel("base.en", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(mp4, beam_size=5)
    heard = " ".join(s.text.strip() for s in segments)
    script = " ".join(b.split("\n", 2)[2].strip() for b in srt.strip().split("\n\n"))

    def norm(s: str) -> list[str]:
        return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()

    a, b = norm(script), norm(heard)
    import difflib

    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    diffs = [
        {"script": " ".join(a[max(i1 - 3, 0):i2 + 3]), "heard": " ".join(b[max(j1 - 3, 0):j2 + 3])}
        for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"
    ]
    return [{"episode": episode, "ratio": round(sm.ratio(), 4), "n_words": len(a),
             "diffs": diffs}]


@app.local_entrypoint()
def main(episodes: str = "smoke", quality: str = "l", voice: str = "af_heart",
         fetch: bool = False, check: bool = False, frames: str = "",
         outdir: str = str(HERE / "out")) -> None:
    names = list(EPISODES) if episodes == "all" else [e for e in episodes.split(",") if e]
    out = Path(outdir)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    args = [(n, quality, voice, fetch, frames) for n in names]
    for res in render.starmap(args, return_exceptions=True):
        if isinstance(res, Exception):
            print(f"!! exception: {res!r}")
            continue
        ep = res["episode"]
        if not res["ok"]:
            print(f"!! {ep} FAILED\n{res['log']}")
            continue
        print(f"== {ep}: {res['duration']:.1f}s video, {res['n_cues']} cues, "
              f"{res['words']} words, rendered in {res['render_sec']}s")
        for old in (out / "sheets").glob(f"{ep}_q{quality}_*.png"):
            old.unlink()
        for i, png in enumerate(res["sheets"]):
            (out / "sheets" / f"{ep}_q{quality}_{i}.png").write_bytes(png)
        for t, png in res.get("frames", []):
            (out / "sheets" / f"{ep}_at_{t:.2f}.png").write_bytes(png)
        (out / f"{ep}.srt").write_text(res["srt"])
        if fetch:
            (out / f"{ep}_q{quality}.mp4").write_bytes(res["mp4"])
            print(f"   wrote {out / f'{ep}_q{quality}.mp4'} ({len(res['mp4']) / 1e6:.1f} MB)")
    if check:
        for rows in check_narration.starmap([(n, quality) for n in names]):
            for row in rows:
                print(f"-- narration check {row['episode']}: match ratio {row['ratio']} "
                      f"over {row['n_words']} words")
                for d in row["diffs"]:
                    print(f"     script: {d['script']!r}\n     heard : {d['heard']!r}")
