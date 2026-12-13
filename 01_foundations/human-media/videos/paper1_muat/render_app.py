"""Render the silent film of "A Meta Universal Approximation Theorem" on Modal (CPU only).

Each part is a Manim scene in `scenes/<part>.py` exposing a `Main` class. The film
has no narration, so the output has no audio track.

Usage (from the directory containing this file):
    modal run render_app.py --selfcheck
    modal run render_app.py --parts paper1_3_bending --quality l
    modal run render_app.py --quality h --fetch

Without `--parts`, the six parts render in parallel and are joined into `paper1.mp4`
with a chapter list. `--selfcheck` runs `scenes/paper1_check.py` and prints its output.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).parent
SCENES_REMOTE = "/root/scenes"

# Parts of the film in running order, with the titles used for the chapter list.
PARTS = (
    ("paper1_1_question", "The question"),
    ("paper1_2_families", "Two families"),
    ("paper1_3_bending", "What a ReLU network can do"),
    ("paper1_4_theorem", "The theorem"),
    ("paper1_5_necessity", "Where it must fail"),
    ("paper1_6_close", "Summary"),
)

app = modal.App("paper1-film")
vol = modal.Volume.from_name("paper1-film", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "ffmpeg", "build-essential", "pkg-config", "python3-dev",
        "libcairo2-dev", "libpango1.0-dev",
        "texlive-latex-base", "texlive-latex-recommended", "texlive-latex-extra",
        "texlive-fonts-recommended", "dvisvgm", "cm-super",
    )
    # Manim 0.19.0 draws images through a Pillow call that Pillow 13 rejects.
    .pip_install("manim==0.19.0", "pillow==11.2.1")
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


def _sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=False, **kw)


def _duration(path: str) -> float:
    out = _sh(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=nw=1:nk=1", path]).stdout.strip()
    return float(out)


def _streams(path: str) -> str:
    out = _sh(["ffprobe", "-v", "error", "-show_entries",
               "stream=codec_type,codec_name,width,height,r_frame_rate", "-of", "csv=p=0",
               path]).stdout.strip()
    return out.replace("\n", " | ")


def _contact_sheets(video: str, marks: list[float], part: str) -> list[bytes]:
    """The settled frame under every caption, tiled three across."""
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


@app.function(image=image, cpu=4, memory=8192, timeout=3600, volumes={"/vol": vol})
def render(part: str, quality: str = "l", fetch: bool = False) -> dict:
    """Render one part, store it on the volume and return its contact sheets."""
    import os
    import time

    t_start = time.time()
    marks_path = f"/tmp/marks_{part}.json"
    media = f"/tmp/media_{part}"
    env = dict(os.environ)
    env.update({"MUAT_TEX_CACHE": "/vol/tex", "MUAT_CUES": marks_path,
                "PYTHONPATH": SCENES_REMOTE})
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
    final = f"/tmp/{part}_final.mp4"
    mux = _sh(["ffmpeg", "-y", "-i", str(found[0]), "-c:v", "copy", "-an", "-movflags",
               "+faststart", final])
    if mux.returncode != 0:
        return {"part": part, "ok": False, "log": log + mux.stderr[-2000:]}
    outdir = Path(f"/vol/out/{quality}")
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{part}.mp4").write_bytes(Path(final).read_bytes())
    vol.commit()
    marks = json.loads(Path(marks_path).read_text())["marks"]
    result = {"part": part, "ok": True, "duration": _duration(final), "captions": len(marks),
              "render_sec": round(time.time() - t_start, 1),
              "sheets": _contact_sheets(final, marks, part)}
    if fetch:
        result["mp4"] = Path(final).read_bytes()
    return result


@app.function(image=image, cpu=2, memory=4096, timeout=1800, volumes={"/vol": vol})
def stitch(quality: str = "l", fetch: bool = False) -> dict:
    """Join the rendered parts into one video with a chapter list."""
    vol.reload()
    outdir = Path(f"/vol/out/{quality}")
    listing, marks, offset = [], [], 0.0
    for part, title in PARTS:
        mp4 = outdir / f"{part}.mp4"
        if not mp4.exists():
            return {"ok": False, "log": f"missing part {part}"}
        listing.append(f"file '{mp4}'\n")
        marks.append((offset, title))
        offset += _duration(str(mp4))
    Path("/tmp/parts.txt").write_text("".join(listing))
    final = "/tmp/paper1.mp4"
    proc = _sh(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "/tmp/parts.txt",
                "-c:v", "copy", "-an", "-movflags", "+faststart", final])
    if proc.returncode != 0:
        return {"ok": False, "log": proc.stderr[-3000:]}
    chapters = "".join(f"{int(t // 60)}:{int(t % 60):02d} {title}\n" for t, title in marks)
    (outdir / "paper1.mp4").write_bytes(Path(final).read_bytes())
    (outdir / "paper1_chapters.txt").write_text(chapters)
    vol.commit()
    result = {"ok": True, "duration": _duration(final), "chapters": chapters,
              "streams": _streams(final), "sum_parts": offset}
    if fetch:
        result["mp4"] = Path(final).read_bytes()
    return result


@app.function(image=image, cpu=4, memory=8192, timeout=1800)
def selfcheck_remote() -> str:
    """Run the numeric self-check of the maths behind the film."""
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = SCENES_REMOTE
    proc = _sh(["python", f"{SCENES_REMOTE}/paper1_check.py"], env=env, cwd=SCENES_REMOTE)
    tail = f"\n--- stderr ---\n{proc.stderr[-4000:]}" if proc.returncode else ""
    return f"$ python scenes/paper1_check.py\nexit={proc.returncode}\n{proc.stdout[-9000:]}{tail}"


@app.local_entrypoint()
def main(parts: str = "all", quality: str = "l", fetch: bool = False,
         selfcheck: bool = False, outdir: str = str(HERE / "out")) -> None:
    if selfcheck:
        print(selfcheck_remote.remote())
        return
    whole = parts == "all"
    names = [name for name, _ in PARTS] if whole else [p for p in parts.split(",") if p]
    out = Path(outdir)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    failed = []
    for res in render.starmap([(n, quality, fetch) for n in names], return_exceptions=True):
        if isinstance(res, Exception):
            print(f"!! exception: {res!r}")
            failed.append("?")
            continue
        part = res["part"]
        if not res["ok"]:
            print(f"!! {part} FAILED\n{res['log']}")
            failed.append(part)
            continue
        print(f"== {part}: {res['duration']:.1f}s, {res['captions']} captions, "
              f"rendered in {res['render_sec']}s")
        for old in (out / "sheets").glob(f"{part}_q{quality}_*.png"):
            old.unlink()
        for i, png in enumerate(res["sheets"]):
            (out / "sheets" / f"{part}_q{quality}_{i}.png").write_bytes(png)
        if fetch:
            (out / f"{part}_q{quality}.mp4").write_bytes(res["mp4"])
    if whole and not failed:
        res = stitch.remote(quality, fetch)
        if not res["ok"]:
            print(f"!! stitch FAILED\n{res['log']}")
            return
        print(f"== paper1: {res['duration']:.1f}s ({res['duration'] / 60:.1f} min), "
              f"parts sum {res['sum_parts']:.1f}s, streams {res['streams']}")
        print(res["chapters"])
        (out / "paper1_chapters.txt").write_text(res["chapters"])
        if fetch:
            (out / f"paper1_q{quality}.mp4").write_bytes(res["mp4"])
            print(f"   wrote {out / f'paper1_q{quality}.mp4'} ({len(res['mp4']) / 1e6:.1f} MB)")
