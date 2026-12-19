"""Bind the portable replay to the native outputs on the development volume."""

from __future__ import annotations

import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from anchors import ANCHORS
from collect import digest
from design import CORPORA, ROSTER
from metrics import Row, canonical, check, sha

ORIGINAL = "216b86433c6de957fdc9a0fe64c75ce1322cc9ec4a697f121c6eb54ea57e9314"
POINTER = "muat-study51-from-scratch-truth-test-vol:/frozen/SHA256SUMS"


def scan(root: Path) -> dict[str, str]:
    folders = [
        "fits",
        "audits",
        "configs",
        "charts",
        "teachers",
        "upstream",
        *(f"models/{n}" for n in ROSTER),
        *(f"logs/{n}" for n in (*ROSTER, *CORPORA)),
    ]
    paths = [root / "SHA256SUMS"]
    for folder in folders:
        paths.extend(
            p
            for p in (root / folder).rglob("*")
            if p.is_file() and not {".cache", "__pycache__"}.intersection(p.parts)
        )
    with ThreadPoolExecutor(8) as pool:
        hashes = pool.map(digest, paths)
        return {
            p.relative_to(root).as_posix(): h
            for p, h in zip(paths, hashes, strict=True)
        }


def manifest(files: dict[str, str]) -> bytes:
    for key, h in files.items():
        check(
            not Path(key).is_absolute()
            and ".." not in Path(key).parts
            and "\n" not in key
            and "\r" not in key
            and len(h) == 64
            and all(c in "0123456789abcdef" for c in h),
            "Invalid volume path or digest",
        )
    return "".join(f"{h}  {k}\n" for k, h in sorted(files.items())).encode()


def pointer(files: dict[str, str]) -> str:
    return f"{sha(manifest(files))}  {POINTER}\n"


def check_files(data: Row) -> None:
    files = data["files"]
    check(files["SHA256SUMS"] == ORIGINAL, "Original volume inventory drift")
    check(
        files["audits/components.json"] == sha(canonical(data["components"])),
        "Component audit receipt drift",
    )
    for header in data["inventory"]["headers"]:
        name = header["repo"].replace("/", "__")
        check(files[f"configs/{name}.json"] == header["sha256"], "Config source drift")
    for n in CORPORA:
        fit = data["fits"][str(n)]
        learner = fit["decoder"]
        check(
            files[f"fits/decoder-{n}.safetensors"] == learner["sha256"],
            "Trained decoder",
        )
        if n < 10000:
            check(files[f"fits/{n}.safetensors"] == learner["hyper"], "Subset learner")
        for j, a in zip(ANCHORS, learner["anchors"], strict=True):
            for name, h in a["files"].items():
                check(files[f"teachers/{j}/{name}"] == h, "Teacher file drift")
            for view in ("raw", "aligned"):
                check(
                    files[f"charts/{j}/{view}/model.safetensors"] == a[view],
                    "Chart projection drift",
                )
    for name in ROSTER:
        rec = data["prints"][name]
        for k, h in rec["sha256"].items():
            check(files[f"models/{name}/{k}"] == h, "Export drift")
        raw = {k: v for k, v in rec.items() if k not in ("stored", "log")}
        check(
            files[f"models/{name}/print.json"] == sha(canonical(raw)),
            "Generation receipt drift",
        )
        check(
            files[f"audits/{name}.json"] == sha(canonical(data["audits"][name])),
            "Audit receipt drift",
        )
        if name in ("pdiff", "ghn3"):
            check(
                files[f"fits/{name}.safetensors"] == rec["details"]["trained"],
                "Comparison drift",
            )
        for task, r in data["measurements"][name].items():
            folder = f"logs/{name}/{task}/"
            for k, h in r.get("artifacts", {}).items():
                check(files[folder + "native/" + k] == h, "Native result drift")
            encoded = json.dumps(
                {k: v for k, v in r.items() if k not in ("log", "items")},
                sort_keys=True,
                allow_nan=False,
            ).encode()
            check(
                files[folder + "receipt.json"] == sha(encoded),
                "Measurement receipt drift",
            )
