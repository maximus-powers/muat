"""Construct single-purpose worker inputs. No labels leave a worker."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

CODE = ("humaneval", "mbpp", "bigcodebench", "livecodebench")
LM = ("ifeval", "leaderboard_musr", "leaderboard_bbh", "minerva_math", "mmlu_pro")
LIGHT = ("aime24", "aime25", "math_500")
PANELS = {
    "lm": LM,
    "light": LIGHT,
    "retention": (),
    "live": ("livecodebench",),
    **{t: (t,) for t in CODE[:3]},
}


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def pack(src: Path, dst: Path, group: str, limit: int | None = None) -> None:
    tasks = PANELS[group]
    ids = {t: read(src / "split.json")["panels"][t]["open"][:limit] for t in tasks}
    files: dict[str, bytes] = {}

    def add(name: str, value: Any) -> None:
        files[name] = (json.dumps(value, sort_keys=True) + "\n").encode()

    add("split.json", {"panels": {t: {"open": v} for t, v in ids.items()}})
    if group == "retention":
        add("prose.json", read(src / "prose.json")[:limit])
    elif group in ("lm", "light"):
        opened = read(src / "open_ids.json")
        rowmap = read(src / "row_map.json")
        light = {
            t: {h: i for h, i in opened["lighteval"][t].items() if i in ids[t]}
            for t in tasks
            if t in LIGHT
        }
        native: dict[str, dict[str, list[int]]] = {}
        mapped: dict[str, dict[str, list[int]]] = {}
        for task in tasks:
            if task in LM:
                native[task] = {}
                mapped[task] = {}
                for name, rows in rowmap[task].items():
                    selected = [
                        (i, j)
                        for i, j in zip(
                            rows, opened["lm_eval"][task][name], strict=True
                        )
                        if i in ids[task]
                    ]
                    if selected:
                        native[task][name] = [j for i, j in selected]
                        mapped[task][name] = [i for i, j in selected]
        add("row_map.json", mapped)
        add("open_ids.json", {"lm_eval": native, "lighteval": light})
        for name in ("light_filter.py", "sources.json"):
            files[name] = (src / name).read_bytes()
        with ZipFile(src / "language.zip") as cache:
            for name in cache.namelist():
                if name.startswith("datasets/"):
                    files[name] = cache.read(name)
    else:
        (task,) = tasks
        name = task + "-open.jsonl"
        lines = (src / name).read_bytes().splitlines(keepends=True)
        full = read(src / "code_ids.json")[task]
        if hashlib.sha256(b"".join(lines)).hexdigest() != full["sha256"] or len(
            lines
        ) != len(full["ids"]):
            raise ValueError("Code source")
        files[name] = b"".join(lines[:limit])
        add(
            "code_ids.json",
            {
                task: {
                    "ids": full["ids"][:limit],
                    "sha256": hashlib.sha256(files[name]).hexdigest(),
                }
            },
        )
    with ZipFile(dst / (group + ".zip"), "w") as out:
        for name in sorted(files):
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Unsafe path")
            out.writestr(ZipInfo(name), files[name], compress_type=ZIP_DEFLATED)


def selection(pre: Path, target: Path) -> None:
    src = pre / "offline/selection"
    target.mkdir(exist_ok=True)
    for name, h in read(pre / "offline/sha256.json").items():
        if (
            name.startswith("selection/")
            and hashlib.sha256((pre / "offline" / name).read_bytes()).hexdigest() != h
        ):
            raise ValueError("Selection drift")
    for g in PANELS:
        pack(src, target, g, 2)
    write(target / "images.json", read(pre / "images.json"))


if __name__ == "__main__":
    selection(Path("/pre/prestage_v1"), Path("/tmp/selection"))
