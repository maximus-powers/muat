"""Render the earlier Manim film of "A Meta Universal Approximation Theorem" on Modal (CPU only).

Each part is a Manim scene in `scenes/<part>.py` exposing a `Main` class. The
narration is synthesized inside the container with an open-source speech model, so
no text leaves it. The default voice is the Orpheus preset `zac`: every line is
recorded first, checked against its script with Whisper, and cached on a Modal
Volume; the scenes are then timed to those recordings and mixed with ffmpeg.

Usage (from the directory containing this file):
    modal run render_app.py --selfcheck
    modal run render_app.py --parts paper1_2a_fibers --quality l
    modal run render_app.py --quality h --fetch --check
    modal run render_app.py --sections 3,4.2 --quality h
    modal run render_app.py --say "One line to audition.|And a second one."

Without `--parts`, the eleven parts render in parallel and are joined into `paper1.mp4`
with captions and a chapter list. Every part is also a video of its own with its own
captions, `<part>.mp4` and `<part>.vtt`. `--sections` names parts by the paper's section
numbers, renders only those and joins the film again from the parts already on the
volume, so a change to one section costs one render. `--join` joins the parts on the
volume without rendering any. `--check` transcribes the result
with Whisper and prints every place where the speech differs from the script. `--voice`
picks one of `VOICES`; the Kokoro voices need no recording step. `--record-only` stops
after the recording step and `--redo-speech` records every line again. `--selfcheck`
runs `scenes/paper1_check.py` and prints its output.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

HERE = Path(__file__).parent
SCENES_REMOTE = "/root/scenes"
ORPHEUS_VOICES = ("zac", "leo", "dan")
KOKORO_VOICES = ("am_michael", "am_fenrir", "bm_george")
VOICES = (*ORPHEUS_VOICES, *KOKORO_VOICES)   # the first is used
# The Orpheus checkpoint in llama.cpp format, and the codec that turns its tokens
# into sound.
ORPHEUS_REPO = "unsloth/orpheus-3b-0.1-ft-GGUF"
ORPHEUS_FILE = "orpheus-3b-0.1-ft-Q8_0.gguf"
ORPHEUS_CODEC = "hubertsiuzdak/snac_24khz"
PHONE_MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"   # writes speech out as phonemes
SPEECH_CPU = 16
SPEECH_BATCH = 5   # narration lines recorded by one container

# Parts of the film in running order: scene file, the paper's section number, and the
# title used for the chapter list.
PARTS = (
    ("paper1_1_question", "1", "From observations to weights"),
    ("paper1_2a_fibers", "2.1", "External probes and realization fibers"),
    ("paper1_2b_resolution", "2.2", "Resolution of a fixed observation"),
    ("paper1_3a_compact", "3.1", "A common panel and feature bank"),
    ("paper1_3b_receivers", "3.2", "Weight selection for a prescribed receiver"),
    ("paper1_3c_two_probe", "3.3", "Two-probe ReLU synthesis with noise"),
    ("paper1_4a_selection", "4.1", "What survives perfect identification?"),
    ("paper1_4b_noise", "4.2", "What does noise cost?"),
    ("paper1_4c_recovery", "4.3", "When is a small receiver enough?"),
    ("paper1_4d_resources", "4.4", "Which resources are necessary, and which suffice?"),
    ("paper1_5_outlook", "5", "Related literature and outlook"),
)

app = modal.App("paper1-film")
vol = modal.Volume.from_name("paper1-film", create_if_missing=True)


def _warm() -> None:
    """Bake the speech and transcription model weights into the image."""
    from faster_whisper import WhisperModel
    from kokoro import KPipeline

    for voice in KOKORO_VOICES:
        pipe = KPipeline(lang_code=voice[0])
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
    # Manim 0.19.0 draws images through a Pillow call that Pillow 13 rejects.
    .pip_install("pillow==11.2.1")
    .env({"PYTHONPATH": SCENES_REMOTE})
    .add_local_dir(str(HERE / "scenes"), SCENES_REMOTE, ignore=["__pycache__"])
)


def _warm_speech(repo: str, file: str, codec: str) -> None:
    """Bake the Orpheus, SNAC and Whisper weights into the image."""
    from faster_whisper import WhisperModel
    from huggingface_hub import hf_hub_download
    from snac import SNAC

    hf_hub_download(repo, file)
    SNAC.from_pretrained(codec)
    WhisperModel("small.en", device="cpu", compute_type="int8")


def _warm_phones(name: str) -> None:
    """Bake the phoneme recognizer into the image."""
    from transformers import AutoModelForCTC, AutoProcessor

    AutoProcessor.from_pretrained(name)
    AutoModelForCTC.from_pretrained(name)


speech_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential", "cmake", "git", "ffmpeg")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("llama-cpp-python",
                 extra_index_url="https://abetlen.github.io/llama-cpp-python/whl/cpu")
    .pip_install("snac", "soundfile", "numpy", "scipy", "huggingface_hub", "faster-whisper")
    .run_function(_warm_speech, args=(ORPHEUS_REPO, ORPHEUS_FILE, ORPHEUS_CODEC))
    # The phoneme recognizer that checks how the words listed in SOUNDS were said.
    .apt_install("espeak-ng")
    .pip_install("transformers==4.46.3", "phonemizer==3.3.0")
    .run_function(_warm_phones, args=(PHONE_MODEL,))
    .env({"PYTHONPATH": SCENES_REMOTE})
    .add_local_dir(str(HERE / "scenes"), SCENES_REMOTE, ignore=["__pycache__"])
)


# Manim leaves its writer thread running when a scene raises, so a failed render never
# exits. This wrapper runs the same command line and always exits.
RUNNER = """
import os, sys, traceback
from manim.__main__ import main
try:
    main(standalone_mode=False)
    code = 0
except SystemExit as stop:
    code = stop.code if isinstance(stop.code, int) else 1
except BaseException:
    traceback.print_exc()
    code = 1
sys.stdout.flush()
sys.stderr.flush()
os._exit(code)
"""
RENDER_LIMIT = 3000  # seconds; a backstop below the function timeout
SAMPLE_RATE = 48_000


def _sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=False, **kw)


def _duration(path: str) -> float:
    out = _sh(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=nw=1:nk=1", path]).stdout.strip()
    return float(out)


def _streams(path: str) -> str:
    out = _sh(["ffprobe", "-v", "error", "-show_entries",
               "stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate",
               "-of", "csv=p=0", path]).stdout.strip()
    return out.replace("\n", " | ")


def _stamp(t: float, sep: str = ",") -> str:
    ms = round(t * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _captions(cues: list[dict], offset: float = 0.0, limit: int = 84) -> list[tuple]:
    """Split each spoken line into caption blocks of at most `limit` characters.

    A block's share of the line's time is its share of the line's characters."""
    blocks = []
    for cue in cues:
        pieces, current = [], ""
        for word in cue["text"].split():
            if current and len(current) + 1 + len(word) > limit:
                pieces.append(current)
                current = word
            else:
                current = f"{current} {word}".strip()
            if current[-1] in ".?!" and len(current) > limit // 2:
                pieces.append(current)
                current = ""
        if current:
            pieces.append(current)
        total = sum(len(p) for p in pieces)
        start = cue["t"] + offset
        for piece in pieces:
            span = cue["dur"] * len(piece) / total
            blocks.append((start, start + span, piece))
            start += span
    return blocks


def _srt(blocks: list[tuple]) -> str:
    return "".join(f"{i}\n{_stamp(a)} --> {_stamp(b)}\n{text}\n\n"
                   for i, (a, b, text) in enumerate(blocks, 1))


def _vtt(blocks: list[tuple]) -> str:
    return "WEBVTT\n\n" + "".join(f"{_stamp(a, '.')} --> {_stamp(b, '.')}\n{text}\n\n"
                                  for a, b, text in blocks)


def _contact_sheets(video: str, marks: list[float], part: str) -> list[bytes]:
    """The settled frame at the end of every spoken line, tiled three across."""
    import io

    from PIL import Image, ImageDraw

    tiles = []
    for i, t in enumerate(marks):
        png = f"/tmp/frames/{part}_{i:03d}.png"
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


@app.function(image=speech_image, cpu=SPEECH_CPU, memory=16384, timeout=5400,
              volumes={"/vol": vol})
def speak(texts: list[str], voice: str, redo: bool = False) -> list[dict]:
    """Record narration lines with Orpheus into the speech cache on the volume.

    A line that is already recorded is left alone unless `redo` is set. Returns one
    report per line: its length and, for each piece, what Whisper heard."""
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    from paper1_speech import SAMPLE_RATE as rate
    from paper1_speech import Listener, Orpheus, Phones, cache_key, read_line

    cache = Path("/vol/tts")
    cache.mkdir(parents=True, exist_ok=True)
    engine = listener = None
    phones = Phones(PHONE_MODEL)
    reports = []
    for text in texts:
        key = cache_key(text, voice)
        wav, note = cache / f"{key}.wav", cache / f"{key}.json"
        if wav.exists() and note.exists() and not redo:
            reports.append(json.loads(note.read_text()))
            continue
        if engine is None:
            model = hf_hub_download(ORPHEUS_REPO, ORPHEUS_FILE)
            engine, listener = Orpheus(model, ORPHEUS_CODEC, SPEECH_CPU), Listener()
        pcm, pieces = read_line(engine, listener, text, voice, phones=phones)
        tmp = cache / f"{key}.tmp.wav"
        sf.write(tmp, pcm, rate, subtype="PCM_16")
        tmp.replace(wav)
        report = {"text": text, "key": key, "seconds": round(len(pcm) / rate, 2),
                  "pieces": pieces}
        note.write_text(json.dumps(report))
        vol.commit()
        reports.append(report)
    return reports


@app.function(image=image, cpu=4, memory=8192, timeout=3600, volumes={"/vol": vol})
def render(part: str, quality: str = "l", voice: str = VOICES[0], fetch: bool = False,
           speech: bool = True, frames: str = "") -> dict:
    """Render one part with its narration, store it on the volume and return its
    contact sheets. With `speech` off the picture is rendered to estimated timings."""
    import os
    import time

    import numpy as np
    import soundfile as sf

    t_start = time.time()
    cues_path = f"/tmp/cues_{part}.json"
    media = f"/tmp/media_{part}"
    env = dict(os.environ)
    env.update({"MUAT_TEX_CACHE": "/vol/tex", "MUAT_TTS_CACHE": "/vol/tts",
                "MUAT_CUES": cues_path, "MUAT_VOICE": voice,
                "MUAT_TTS": "on" if speech else "off", "PYTHONPATH": SCENES_REMOTE})
    cmd = ["python", "-c", RUNNER, "render", f"-q{quality}", "--fps", "30",
           "--disable_caching", "--media_dir", media, "-o", part,
           f"{SCENES_REMOTE}/{part}.py", "Main"]
    try:
        proc = _sh(cmd, env=env, cwd=SCENES_REMOTE, timeout=RENDER_LIMIT)
    except subprocess.TimeoutExpired:
        return {"part": part, "ok": False, "log": f"no result after {RENDER_LIMIT} seconds"}
    log = proc.stdout[-3000:] + "\n--- stderr ---\n" + proc.stderr[-6000:]
    found = sorted(Path(media).glob(f"videos/**/{part}.mp4"))
    if proc.returncode != 0 or not found:
        return {"part": part, "ok": False, "log": log}
    silent = str(found[0])
    meta = json.loads(Path(cues_path).read_text())
    cues, marks = meta["cues"], meta["marks"]
    total = _duration(silent)

    track = np.zeros(round(total * SAMPLE_RATE), dtype=np.float32)
    for cue in cues:
        if not cue["wav"]:
            continue
        data, rate = sf.read(cue["wav"], dtype="float32")
        assert rate == SAMPLE_RATE, rate
        i = int(cue["t"] * SAMPLE_RATE)
        n = min(len(data), len(track) - i)
        if n > 0:
            track[i:i + n] += data[:n]
    peak = float(np.max(np.abs(track))) or 1.0
    wav = f"/tmp/{part}.wav"
    sf.write(wav, track / peak * 0.89, SAMPLE_RATE, subtype="PCM_16")
    final = f"/tmp/{part}_final.mp4"
    mux = _sh(["ffmpeg", "-y", "-i", silent, "-i", wav, "-map", "0:v", "-map", "1:a",
               "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags",
               "+faststart", final])
    if mux.returncode != 0:
        return {"part": part, "ok": False, "log": log + mux.stderr[-2000:]}

    outdir = Path(f"/vol/out/{quality}")
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{part}.mp4").write_bytes(Path(final).read_bytes())
    (outdir / f"{part}.json").write_text(json.dumps(
        {"cues": cues, "beats": meta.get("beats", []), "duration": total}))
    (outdir / f"{part}.vtt").write_text(_vtt(_captions(cues)))
    vol.commit()
    result = {"part": part, "ok": True, "duration": total, "lines": len(cues),
              "words": sum(len(c["text"].split()) for c in cues),
              "spoken": sum(c["dur"] for c in cues),
              "render_sec": round(time.time() - t_start, 1),
              "sheets": _contact_sheets(silent, marks, part)}
    if frames:
        result["frames"] = []
        for t in (float(x) for x in frames.split(",") if x):
            png = f"/tmp/{part}_at_{t:.2f}.png"
            _sh(["ffmpeg", "-y", "-ss", f"{t:.3f}", "-i", silent, "-frames:v", "1", png])
            if Path(png).exists():
                result["frames"].append((t, Path(png).read_bytes()))
    if fetch:
        result["mp4"] = Path(final).read_bytes()
    return result


@app.function(image=image, cpu=4, memory=8192, timeout=1800, volumes={"/vol": vol})
def stitch(quality: str = "l", fetch: bool = False) -> dict:
    """Join the rendered parts into one video with captions and a chapter list."""
    vol.reload()
    outdir = Path(f"/vol/out/{quality}")
    listing, blocks, marks, detail, offset = [], [], [], [], 0.0
    for part, number, title in PARTS:
        mp4 = outdir / f"{part}.mp4"
        if not mp4.exists():
            return {"ok": False, "log": f"missing part {part}"}
        listing.append(f"file '{mp4}'\n")
        marks.append((offset, f"{number} {title}"))
        meta = json.loads((outdir / f"{part}.json").read_text())
        detail.append({"t": round(offset, 2), "number": number, "title": title,
                       "beats": [{"t": round(offset + b["t"], 2), "name": b["name"]}
                                 for b in meta.get("beats", [])]})
        blocks += _captions(meta["cues"], offset)
        offset += _duration(str(mp4))
    Path("/tmp/parts.txt").write_text("".join(listing))
    final = "/tmp/paper1.mp4"
    proc = _sh(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "/tmp/parts.txt",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
                final])
    if proc.returncode != 0:
        return {"ok": False, "log": proc.stderr[-3000:]}
    def clock(t: float) -> str:
        return f"{int(t // 60)}:{int(t % 60):02d}"

    chapters = "".join(f"{clock(t)} {title}\n" for t, title in marks)
    breakdown = "".join(
        f"{clock(sec['t'])} {sec['number']} {sec['title']}\n"
        + "".join(f"    {clock(b['t'])} {b['name']}\n" for b in sec["beats"])
        for sec in detail)
    (outdir / "paper1.mp4").write_bytes(Path(final).read_bytes())
    (outdir / "paper1.srt").write_text(_srt(blocks))
    (outdir / "paper1.vtt").write_text(_vtt(blocks))
    (outdir / "paper1_chapters.txt").write_text(chapters)
    (outdir / "paper1_breakdown.txt").write_text(breakdown)
    (outdir / "paper1_breakdown.json").write_text(json.dumps(detail, indent=1))
    vol.commit()
    result = {"ok": True, "duration": _duration(final), "chapters": chapters,
              "breakdown": breakdown, "detail": detail,
              "streams": _streams(final), "sum_parts": offset, "srt": _srt(blocks),
              "vtt": _vtt(blocks), "starts": [round(t, 2) for t, _ in marks]}
    if fetch:
        result["mp4"] = Path(final).read_bytes()
    return result


@app.function(image=image, cpu=4, memory=8192, timeout=1800, volumes={"/vol": vol})
def check_narration(quality: str = "l") -> dict:
    """Transcribe the joined film with Whisper and compare it with the script."""
    import difflib

    from faster_whisper import WhisperModel
    from paper1_speech import words

    vol.reload()
    outdir = Path(f"/vol/out/{quality}")
    script = " ".join(cue["text"] for part, *_ in PARTS
                      for cue in json.loads((outdir / f"{part}.json").read_text())["cues"])
    model = WhisperModel("base.en", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(outdir / "paper1.mp4"), beam_size=5)
    heard = " ".join(s.text.strip() for s in segments)
    a, b = words(script), words(heard)
    match = difflib.SequenceMatcher(None, a, b, autojunk=False)
    diffs = [(" ".join(a[max(i1 - 3, 0):i2 + 3]), " ".join(b[max(j1 - 3, 0):j2 + 3]))
             for tag, i1, i2, j1, j2 in match.get_opcodes() if tag != "equal"]
    return {"ratio": round(match.ratio(), 4), "words": len(a), "diffs": diffs}


@app.function(image=image, cpu=4, memory=8192, timeout=1800)
def selfcheck_remote() -> str:
    """Run the numeric self-check of the maths behind the film."""
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = SCENES_REMOTE
    proc = _sh(["python", f"{SCENES_REMOTE}/paper1_check.py"], env=env, cwd=SCENES_REMOTE)
    tail = f"\n--- stderr ---\n{proc.stderr[-4000:]}" if proc.returncode else ""
    return f"$ python scenes/paper1_check.py\nexit={proc.returncode}\n{proc.stdout[-9000:]}{tail}"


def _print_speech(name: str, report: list[dict], every: bool = False) -> None:
    """One line per recorded part, its pace, then each piece Whisper heard differently."""
    pieces = [p for line in report for p in line["pieces"]]
    off = [p for p in pieces if p["match"] < 1.0 or p.get("sounds")]
    print(f"-- speech {name}: {len(report)} lines, {sum(r['seconds'] for r in report):.1f}s, "
          f"{len(pieces)} pieces, {sum(p['match'] < 1.0 for p in pieces)} not heard word for "
          f"word, {sum(bool(p.get('sounds')) for p in pieces)} with a listed word that "
          "sounds different")
    kept = sorted(p["pace"] for p in pieces if "pace" in p)
    if kept:
        first = sorted(p["first_pace"] for p in pieces if "first_pace" in p)
        print(f"     pace in letters per second: kept {kept[0]:.1f} to {kept[-1]:.1f}, median "
              f"{kept[len(kept) // 2]:.1f}; first readings {first[0]:.1f} to {first[-1]:.1f}, "
              f"median {first[len(first) // 2]:.1f}; "
              f"{sum(p.get('readings', 1) for p in pieces)} readings")
    for p in pieces if every else off:
        print(f"     match {p['match']} on take {p['take']}, pace {p.get('pace', '-')}, pauses "
              f"{p.get('pauses', '-')}: {p['text']!r}\n"
              f"       heard {p['heard']!r} {p['diffs']}")
        if p.get("phones"):
            print(f"       sounds {p['phones']!r}, not as listed: {p['sounds'] or 'none'}")


def _speak_all(scripts: list[list[str]], voice: str, redo: bool,
               batch: int = SPEECH_BATCH) -> list[list[dict]]:
    """Record every line of every script, `batch` lines to a container, and return the
    reports script by script."""
    lines = [text for script in scripts for text in script]
    jobs = [(lines[i:i + batch], voice, redo) for i in range(0, len(lines), batch)]
    flat = iter([r for batch in speak.starmap(jobs) for r in batch])
    return [[next(flat) for _ in script] for script in scripts]


def _names(parts: str, sections: str) -> list[str]:
    """The scene files to render: all of them, those listed in `parts`, or those whose
    section numbers are listed in `sections`."""
    if sections:
        by_number = {number: name for name, number, _ in PARTS}
        asked = [s for s in sections.split(",") if s]
        unknown = [s for s in asked if s not in by_number]
        if unknown:
            raise SystemExit(f"--sections takes {', '.join(by_number)}; "
                             f"not {', '.join(unknown)}")
        return [by_number[s] for s in asked]
    if parts == "all":
        return [name for name, *_ in PARTS]
    return [p for p in parts.split(",") if p]


@app.local_entrypoint()
def main(parts: str = "all", sections: str = "", quality: str = "l", voice: str = VOICES[0],
         fetch: bool = False, check: bool = False, selfcheck: bool = False,
         speech: bool = True, frames: str = "", outdir: str = str(HERE / "out"),
         say: str = "", record_only: bool = False, redo_speech: bool = False,
         join: bool = False) -> None:
    if selfcheck:
        print(selfcheck_remote.remote())
        return
    if voice not in VOICES:
        raise SystemExit(f"--voice must be one of {', '.join(VOICES)}")
    if say:
        said = [[s] for s in say.split("|") if s]
        _print_speech("say", [r for one in _speak_all(said, voice, True, 1) for r in one],
                      every=True)
        return
    whole = parts == "all" and not sections and not join
    names = [] if join else _names(parts, sections)
    out = Path(outdir)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(HERE / "scenes"))
    from paper1_speech import cue_errors, narration

    lost = [f"{n}: {error}" for n in names
            for error in cue_errors((HERE / "scenes" / f"{n}.py").read_text())]
    if lost:
        raise SystemExit("cues that their line does not hold:\n" + "\n".join(lost))
    if speech and voice in ORPHEUS_VOICES and names:
        scripts = [narration((HERE / "scenes" / f"{n}.py").read_text()) for n in names]
        reports = dict(zip(names, _speak_all(scripts, voice, redo_speech), strict=True))
        (out / f"speech_{voice}.json").write_text(json.dumps(reports, indent=1))
        for name, report in reports.items():
            _print_speech(name, report)
    if record_only:
        return
    failed = []
    jobs = [(n, quality, voice, fetch and not whole, speech, frames) for n in names]
    for res in render.starmap(jobs, return_exceptions=True):
        if isinstance(res, Exception):
            print(f"!! exception: {res!r}")
            failed.append("?")
            continue
        part = res["part"]
        if not res["ok"]:
            print(f"!! {part} FAILED\n{res['log']}")
            failed.append(part)
            continue
        print(f"== {part}: {res['duration']:.1f}s, {res['lines']} lines, {res['words']} "
              f"words, {res['spoken']:.1f}s spoken, rendered in {res['render_sec']}s")
        for old in (out / "sheets").glob(f"{part}_q{quality}_*.png"):
            old.unlink()
        for i, png in enumerate(res["sheets"]):
            (out / "sheets" / f"{part}_q{quality}_{i}.png").write_bytes(png)
        for t, png in res.get("frames", []):
            (out / "sheets" / f"{part}_at_{t:.2f}.png").write_bytes(png)
        if "mp4" in res:
            (out / f"{part}_q{quality}.mp4").write_bytes(res["mp4"])
    if failed or not (whole or sections or join):
        return
    res = stitch.remote(quality, fetch)
    if not res["ok"]:
        print(f"!! stitch FAILED\n{res['log']}")
        return
    print(f"== paper1: {res['duration']:.1f}s ({res['duration'] / 60:.1f} min), "
          f"parts sum {res['sum_parts']:.1f}s, streams {res['streams']}")
    print(res["chapters"])
    print(res["breakdown"])
    print(f"   part starts in seconds: {res['starts']}")
    (out / "paper1_chapters.txt").write_text(res["chapters"])
    (out / "paper1_breakdown.txt").write_text(res["breakdown"])
    (out / "paper1_breakdown.json").write_text(json.dumps(res["detail"], indent=1))
    (out / "paper1.srt").write_text(res["srt"])
    (out / "paper1.vtt").write_text(res["vtt"])
    if fetch:
        (out / f"paper1_q{quality}.mp4").write_bytes(res["mp4"])
        print(f"   wrote {out / f'paper1_q{quality}.mp4'} ({len(res['mp4']) / 1e6:.1f} MB)")
    if check:
        report = check_narration.remote(quality)
        print(f"-- narration check: match ratio {report['ratio']} over {report['words']} words")
        for said, heard in report["diffs"]:
            print(f"     script: {said!r}\n     heard : {heard!r}")
