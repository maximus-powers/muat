"""Bind completed development artifacts to one self-contained replay archive."""

from __future__ import annotations

import gzip
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from collect import digest, read
from artifacts import scan, pointer, manifest
from design import ROSTER, CORPORA, RETRIEVAL, tasks
from layout import inspect
from metrics import Row, canonical, check, replay, sha
from report import results
from native import upstream
from score_frozen import ROOT, packages, sums

OUT = Path("/study")
SOURCE = Path("/hyper")
CONTROL = "79dcae9d453c891b29af56594ac5bf4825803e1d7d7aad07f4b9115c420aad2a"


def trace(name: str, task: str) -> Row:
    folder = OUT / "logs" / name / task
    succeeded = []
    for f in folder.glob("*.log"):
        text = f.read_text(errors="replace")
        if re.search(r"^exit=0 finish=", text, re.M):
            head = text.splitlines()[0].split()
            succeeded.append(
                dict(
                    path=str(f.relative_to(OUT)),
                    sha256=digest(f),
                    image=head[0],
                    bundle=head[1],
                    start=float(head[2]),
                    finish=float(text.strip().split("finish=")[-1]),
                )
            )
    check(len(succeeded) == 1, "Expected one successful run " + name + "/" + task)
    return succeeded[0]


def fits() -> Row:
    from safetensors.numpy import load_file

    banks = load_file(str(SOURCE / "atlas.safetensors"))
    identities = read(SOURCE / "identities.json")
    result = {}
    for n in CORPORA:
        path = OUT / f"fits/decoder-{n}.safetensors"
        record = read(path.with_suffix(".json"))
        check(digest(path) == record["sha256"], "Decoder digest")
        if n in (24, 1000):
            hyper = read(OUT / f"fits/{n}.json")
            weights = OUT / f"fits/{n}.safetensors"
            indices = sorted(hyper["indices"])
        else:
            arm = 2 if n == 10000 else 3
            hyper = read(SOURCE / f"results/{arm}-49.json")
            weights = SOURCE / f"checkpoints/{arm}-49.safetensors"
            indices = banks["masks"][arm].nonzero()[0].tolist()
        check(digest(weights) == hyper["checkpoint"], "Hypernetwork digest")
        cohort = [identities[i] for i in indices]
        crossings = sum(r[3] != "fit" for r in cohort)
        check(
            not crossings
            and all(
                identities[j["idx"]][:3] == [j["repo"], j["revision"], j["component"]]
                and j["idx"] in indices
                for j in record["anchors"]
            ),
            "Teacher crossing",
        )
        entry: Row = dict(
            decoder=record,
            hyper=hyper,
            fit_rows=len(cohort),
            identities=sha(canonical(cohort)),
            crossings=crossings,
            train=trace(str(n), "train"),
        )
        if n < 10000:
            entry["corpus"] = trace(str(n), "corpus")
        else:
            check(
                entry["identities"]
                == read(SOURCE / "splits_manifest.json")["groups"][arm]["sha256"],
                "Fit order",
            )
        result[str(n)] = entry
    return result


def printed(name: str) -> Row:
    folder = OUT / "models" / name
    r = read(folder / "print.json")
    for key, expected in r["sha256"].items():
        check(digest(folder / key) == expected, "Checkpoint file " + name + "/" + key)
    if name in ("ghn3", "pdiff"):
        check(
            digest(OUT / f"fits/{name}.safetensors") == r["details"]["trained"],
            "Trained comparison drift",
        )
    r["stored"] = inspect(folder)
    r["log"] = trace(name, "generate")
    check(
        r["sha256"]["model.safetensors"] in (OUT / r["log"]["path"]).read_text(),
        "Generation log",
    )
    return dict(r)


def native(item: tuple[str, str]) -> tuple[str, str, Row]:
    name, task = item
    folder = OUT / "logs" / name / task
    record = read(folder / "receipt.json")
    for key, h in record.get("artifacts", {}).items():
        p = Path(key)
        check(not p.is_absolute() and ".." not in p.parts, "Invalid artifact name")
        check(digest(folder / "native" / p) == h, "Native output drift")
    if "artifacts" in record:
        record["items"] = upstream(OUT, folder / "native", task, record)
    record["log"] = trace(name, task)
    return name, task, record


def gather() -> Row:
    from corpus import inputs

    source = inputs()
    split = read(ROOT / "splits_manifest.json")
    for key, h in split["selection_files"].items():
        check(digest(OUT / "selection" / key) == h, "Open selection changed")
    check(digest(OUT / "prose.json") == split["prose_sha256"], "Prose changed")
    check(digest(OUT / "evidence/development.json.gz") == CONTROL, "Original controls")
    original = json.loads(
        gzip.decompress((OUT / "evidence/development.json.gz").read_bytes())
    )
    data: Row = dict(
        inventory=read(ROOT / "inventory.json"),
        components=read(OUT / "audits/components.json"),
        fits=fits(),
        control=CONTROL,
        source=source,
        screen=read(SOURCE / "screen.json"),
        jobs=read(SOURCE / "jobs.json"),
    )
    with ThreadPoolExecutor(12) as pool:
        data["prints"] = dict(zip(ROSTER, pool.map(printed, ROSTER), strict=True))
        data["audits"] = {n: read(OUT / f"audits/{n}.json") for n in ROSTER}
        data["measurements"] = {n: {} for n in ROSTER}
        for name, task, r in pool.map(
            native, [(a, t) for a in ROSTER for t in tasks(a)]
        ):
            data["measurements"][name][task] = r
    for n in RETRIEVAL:
        check(
            data["prints"][n]["details"]["routing"]["sketches"]
            == [source[f"sketches/{i:03}.safetensors"] for i in range(48)],
            "Sketch order",
        )
    data["files"] = scan(OUT)
    return dict(original, status="frozen", fitted=data)


def write(data: Row) -> None:
    split = read(ROOT / "splits_manifest.json")
    summary = replay(data, split)
    encoded = gzip.compress(canonical(data), mtime=0)
    (ROOT / "development.json.gz").write_bytes(encoded)
    (ROOT / "scoreboard.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    (ROOT / "RESULTS.md").write_text(results(summary))
    files = data["fitted"]["files"]
    (ROOT / "trained_volume.sha256").write_text(pointer(files))
    (ROOT / "SHA256SUMS").write_text(sums(ROOT))
    for fn in (
        "development.json.gz",
        "scoreboard.json",
        "splits_manifest.json",
        "trained_volume.sha256",
        "SHA256SUMS",
    ):
        print(fn, digest(ROOT / fn))


def preserve(data: Row) -> None:
    from score_frozen import verify

    verify(ROOT)
    dest = OUT / "frozen"
    dest.mkdir(exist_ok=True)
    for name, raw in [
        ("SHA256SUMS", manifest(data["fitted"]["files"])),
        ("development.json.gz", (ROOT / "development.json.gz").read_bytes()),
        ("study.sha256", (ROOT / "SHA256SUMS").read_bytes()),
    ]:
        path = dest / name
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(raw)
        check(path.read_bytes() == raw, "Existing freeze differs")


if __name__ == "__main__":
    packages(ROOT, ROOT.parents[2])
    frozen = gather()
    write(frozen)
    preserve(frozen)
