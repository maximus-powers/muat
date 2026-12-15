"""Cut an offline short film from a verified, timed Paper 1 review."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RATE = 24000
TIMES = ("start", "speech", "stop", "end")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def stamp(samples):
    minutes, ms = divmod(round(samples * 1000 / RATE), 60000)
    return f"{minutes:02}:{ms // 1000:02}.{ms % 1000:03}"


def check_mode(report, fixture):
    require(not report["rehearsal"] and report["unchanged"] == 160, "Unexpected master")
    require(
        report["mode"] == "complete"
        and not report["missing"]
        and report["zac"] == 21
        or fixture
        and report["mode"] == "interim"
        and report["zac"] + len(report["missing"]) == 21,
        "A complete 160 + 21 recording is required. Use --fixture only for offline tests.",
    )


def master(run, source, fixture, work):
    report = read(run / "report.json")
    check_mode(report, fixture)
    for name in ("drawing.js", "intro.js", "narrate.py"):
        require(
            digest((source / name).read_bytes()) == report["inputs"][name],
            f"{name} differs from the long film",
        )
    sys.path.insert(0, str(source.resolve()))
    import narrate

    turns = read(run / "timing/full/turns.json")
    segments = read(run / "segments.json")
    script = narrate.read_script((source / "SCRIPT.md").read_text(encoding="utf-8"))
    html = (run / "dist/index.html").read_text(encoding="utf-8")
    embedded, _ = json.JSONDecoder().raw_decode(html.split("const turns=", 1)[1])
    require(embedded == turns, "The long player and timing file disagree")
    track = report["tracks"]["index"]
    require(
        report["rate"] == RATE
        and len(turns) == len(script) == len(segments) == track["cues"] == 181,
        "Expected the complete 181-cue timeline",
    )
    table = {}
    cursor = 0
    for cue, part, line in zip(turns, segments, script, strict=True):
        key = cue["id"]
        require(
            line == {k: cue[k] for k in line}
            and part["id"] == key
            and key not in table,
            f"Source mismatch at {key}",
        )
        a, b, c, d = (part[k] for k in TIMES)
        require(
            cursor == a < b < c < d
            and all(round(cue[k] * RATE) == part[k] for k in TIMES),
            f"Invalid timing at {key}",
        )
        kind = (
            "caption"
            if key in report["missing"]
            else "zac"
            if key in report["changes"]
            else "original"
        )
        require(
            part["kind"] == kind and bool(cue.get("preview")) == (kind == "caption"),
            f"Unverified recording at {key}",
        )
        if kind == "zac":
            require(
                line["text"] == report["changes"][key]
                and part["key"] == narrate.take_id(line["text"]),
                f"Recording has different words at {key}",
            )
        table[key] = dict(line, kind=kind, **{k: part[k] for k in TIMES})
        cursor = d
    require(cursor == report["samples"] == track["samples"], "Master length changed")
    match = re.search(r'src="data:audio/mp4;base64,([^"]+)"', html)
    require(match, "Missing embedded narration")
    audio = base64.b64decode(match[1], validate=True)
    require(digest(audio) == track["sha256"], "Master audio checksum mismatch")
    path = work / "master.m4a"
    path.write_bytes(audio)
    pcm = decode(path)
    require(len(pcm) == 2 * cursor, "Incorrect decoded master length")
    return report, table, pcm, narrate.chunks


def splice(edit, table, pcm):
    """Use entire source blocks, including their original silence on both sides."""
    require(
        [len(group) for _, group in edit] == [4, 2, 3, 2, 4, 4],
        "Expected six sections and 19 clips",
    )
    clips, track = [], bytearray()
    previous = 0
    count = 0
    for section, (heading, group) in enumerate(edit, 1):
        for clip in group:
            ids = clip["ids"]
            require(ids, "Empty clip")
            start = len(track) // 2
            cues = []
            for key in ids:
                require(key in table, f"Unknown cue {key}")
                line = table[key]
                a, b, c, d = (line[k] for k in TIMES)
                require(
                    previous <= a < b < c < d <= len(pcm) // 2,
                    f"Out of order or incomplete cue {key}",
                )
                offset = len(track) // 2 - a
                cues.append(
                    dict(line, sourceStart=a, **{k: line[k] + offset for k in TIMES})
                )
                track.extend(pcm[2 * a : 2 * d])
                previous = d
                count += 1
            clips.append(
                {
                    "id": ids[0],
                    "title": clip["title"],
                    "heading": heading,
                    "section": section,
                    "start": start,
                    "end": len(track) // 2,
                    "cues": cues,
                }
            )
    require(count == 64, "Expected 64 complete cues")
    return clips, track


def ffmpeg(*args, data=None):
    return subprocess.run(
        [
            os.getenv("FFMPEG", "ffmpeg"),
            "-nostdin",
            "-loglevel",
            "error",
            "-xerror",
            "-threads",
            "1",
            *map(str, args),
        ],
        input=data,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def decode(path):
    return ffmpeg(
        "-i", path, "-map", "0:a:0", "-ar", RATE, "-ac", 1, "-f", "s16le", "-"
    )


def soundtrack(clips, track, work, chunks):
    samples = np.frombuffer(track, dtype="<i2")
    require(
        300 * RATE <= len(samples) <= 600 * RATE,
        "Short film must be between five and ten minutes",
    )
    peak = maximum_join = 0
    for clip in clips:
        for cue in clip["cues"]:
            a, b, c, d = (cue[k] for k in TIMES)
            edge = np.concatenate([samples[a : a + 80], samples[d - 80 : d]]).astype(
                int
            )
            maximum_join = max(maximum_join, int(np.max(np.abs(edge))))
            speech = samples[b:c].astype(float)
            peak = max(peak, int(np.max(np.abs(speech))))
            rms = np.sqrt(np.mean(speech**2))
            require(
                rms < 9 if cue["kind"] == "caption" else rms > 200,
                f"Invalid speech at {cue['id']}",
            )
            # Match the full film's word-weighted caption convention.
            words = len(cue["text"].split())
            phrases = [" ".join(s.split()) for s in chunks(cue["text"])]
            require(" ".join(phrases) == cue["text"], "Caption text changed")
            cue["captions"] = []
            n = 0
            for phrase in phrases:
                n += len(phrase.split())
                cue["captions"].append(
                    {"text": phrase, "until": b + round((c - b) * n / words)}
                )
    require(maximum_join <= 12 and peak < 32767, "Loud join or clipped audio")
    path = work / "short.flac"
    ffmpeg(
        "-f",
        "s16le",
        "-ar",
        RATE,
        "-ac",
        1,
        "-i",
        "-",
        "-threads",
        1,
        "-c:a",
        "flac",
        "-compression_level",
        5,
        path,
        data=track,
    )
    require(decode(path) == track, "FLAC round trip changed the audio")
    return path.read_bytes(), {
        "pcmSha256": digest(track),
        "peak": peak,
        "maxJoin": maximum_join,
    }


def markdown(clips, fixture):
    lines = [
        "# From Observations to Weights",
        "",
        f"*A Meta Universal Approximation Theorem* · MUAT Paper 1 · {stamp(clips[-1]['end'])}",
        "",
    ]
    if fixture:
        lines += [
            "> Offline test only. Some cues have captions in place of narration.",
            "",
        ]
    section = None
    for i, clip in enumerate(clips, 1):
        if clip["section"] != section:
            section = clip["section"]
            lines += [f"## {section}. {clip['heading']}", ""]
        lines += [
            f"### {i:02}. {clip['title']} · {stamp(clip['start'])}–{stamp(clip['end'])}",
            "",
        ]
        for t in clip["cues"]:
            lines.append(f"- `{stamp(t['start'])}` · `{t['id']}` {t['text']}")
        lines.append("")
    return "\n".join(lines)


def package(source, dist, data, audio):
    template = (HERE / "short.html").read_text(encoding="utf-8")
    # Like package.cjs, embed the two drawing modules verbatim and escape script data.
    assets = {
        "DRAWING": "\n".join(
            (source / name).read_text() for name in ("intro.js", "drawing.js")
        ),
        "FILM": json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
        "PLAYER": (HERE / "short.js").read_text(encoding="utf-8"),
        "AUDIO": base64.b64encode(audio).decode("ascii"),
    }
    for key, content in assets.items():
        token = "/* " + key + " */"
        require(
            template.count(token) == 1 and "</script" not in content.lower(),
            f"Invalid {key} slot",
        )
        template = template.replace(token, content)
    page = dist / "index.html"
    page.write_text(template, encoding="utf-8")
    require(page.stat().st_size < 25 * 1024**2, "Player exceeds 25 MiB")


def build(args):
    run, source, out = args.run.resolve(), args.source.resolve(), args.out.resolve()
    require(
        not out.exists() and not out.is_relative_to(run),
        "Choose a fresh output outside the input",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        report, table, pcm, chunks = master(run, source, args.fixture, work)
        clips, track = splice(read(HERE / "short.json"), table, pcm)
        audio, stats = soundtrack(clips, track, work, chunks)
        fixture = report["mode"] != "complete"
        chosen = {t["id"] for clip in clips for t in clip["cues"]}
        data = {
            "rate": RATE,
            "samples": len(track) // 2,
            "fixture": fixture,
            "clips": clips,
            "extendedIds": [key for key in table if key not in chosen],
        }
        result = work / "review"
        dist = result / "dist"
        dist.mkdir(parents=True)
        package(source, dist, data, audio)
        script = markdown(clips, fixture)
        (result / "SHORT.md").write_text(script, encoding="utf-8")
        (dist / "script.txt").write_text(script, encoding="utf-8")
        write(result / "timeline.json", data)
        # Keep links in the unmodified long player relative to its own directory.
        original = run / "dist"
        require(
            not any(p.is_symlink() for p in original.rglob("*")),
            "Unexpected link in long review",
        )
        for name, field in (
            ("paper.pdf", "paper"),
            ("selection/fingerprint.html", "experiment"),
        ):
            require(
                digest((original / name).read_bytes()) == report[field],
                f"Changed {name}",
            )
            (dist / name).parent.mkdir(exist_ok=True)
            shutil.copyfile(original / name, dist / name)
        shutil.copytree(original, dist / "extended")
        write(
            result / "report.json",
            dict(
                samples=data["samples"],
                duration=stamp(data["samples"]),
                fixture=fixture,
                masterSha256=report["tracks"]["index"]["sha256"],
                flacSha256=digest(audio),
                clips=len(clips),
                cues=sum(len(c["cues"]) for c in clips),
                **stats,
            ),
        )
        require(not out.exists(), "Output appeared during build")
        result.rename(out)
    print(
        stamp(data["samples"]),
        "fixture" if fixture else "complete",
        out / "dist/index.html",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "run", type=Path, help="Long review with report, segments, timing and dist"
    )
    p.add_argument("out", type=Path, help="New output directory")
    p.add_argument(
        "--source", type=Path, default=HERE, help="Matching selection directory"
    )
    p.add_argument(
        "--fixture",
        action="store_true",
        help="Allow an interim master for offline tests only",
    )
    try:
        build(p.parse_args())
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"Short film build stopped: {error}")
