"""Verify the sealed development archive without Git, site packages or sockets."""

from __future__ import annotations
import argparse
import gzip
import json
import math
import re
import struct
import sys
from pathlib import Path
from typing import Any
from cohort import ATLAS, VOLUME, N
from outcomes import aggregate
from metrics import (
    ARMS,
    MODES,
    LOCKED,
    SEEDS,
    CHARTS,
    STEPS,
    Row,
    need,
    pack,
    sha,
    summary,
)

ROOT = Path(__file__).resolve().parent
SCOPE = "omnimodal_160k_universal_behavioral_hypernetwork_stage2"
SIZES = ((22390, 2), (23, 128), (22, 2), (1, 1024))
TASKS = ("population", "response", "bridge", "operator")


def read(p: Path) -> Any:
    need(p.is_file() and not p.is_symlink(), "unsafe file")
    return json.loads(p.read_bytes())


def hexid(x: str, n: int = 64) -> bool:
    return bool(re.fullmatch("[a-f0-9]{" + str(n) + "}", x))


def array(data: str, n: int) -> tuple[float, ...]:
    raw = bytes.fromhex(data)
    values = struct.unpack(f"<{n}f", raw)
    need(all(map(math.isfinite, values)), "nonfinite values")
    return values


def replay(panel: Row, k: int, arms: dict[str, list[str]]) -> Row:
    n, width = SIZES[k]
    labels = array(panel["target"], n * width)
    groups = panel["tags"]
    need(len(groups) == n and set(groups) <= set(range(6)), "modalities")
    result = {}
    for arm, seeds in arms.items():
        need(len(seeds) == (1 if arm == ARMS[-1] else 3), "seed count")
        values = [array(x, n * width) for x in seeds]
        rows = []
        for i in range(n):
            start = i * width
            t = labels[start : start + width]
            p = [
                sum(column) / len(seeds)
                for column in zip(
                    *(x[start : start + width] for x in values), strict=True
                )
            ]
            norm = sum(x * x for x in t)
            scale = math.sqrt(norm * sum(x * x for x in p))
            dot = sum(x * y for x, y in zip(t, p, strict=True))
            err = sum((x - y) ** 2 for x, y in zip(t, p, strict=True))
            rows.append([float(width), err, norm, dot / scale if scale else 0.0, *t])
        result[arm] = summary(rows)
        result[arm]["by_destination"] = {
            CHARTS[tag]: summary(
                [r for r, g in zip(rows, groups, strict=True) if g == tag]
            )
            for tag in sorted(set(groups))
        }
    return result


def sensitivity(frame: Row, pairs: list[list[str]], split: Row) -> Row:
    """Descriptive checks on the same predictions with no refitting."""
    component = {x[0]: x[2] for x in split["live_validation"]}
    groups = [component[x[0]] for x in pairs]
    need(len(set(groups)) == 8, "bridge lineages")
    truth = array(frame["target"], 44)
    denominator = sum(
        (v - sum(truth[j % 2 :: 2]) / 22) ** 2 for j, v in enumerate(truth)
    )
    report: Row = {}
    for name in ARMS:
        seeds = [array(a, 44) for a in frame["arms"][name]]
        pred = [sum(col) / len(seeds) for col in zip(*seeds, strict=True)]
        report[name] = dict(
            seed_r2=[
                1
                - sum((x - y) ** 2 for x, y in zip(ys, truth, strict=True))
                / denominator
                for ys in seeds
            ],
            omit_component_mse={
                c: sum(
                    (x - y) ** 2
                    for j, (x, y) in enumerate(zip(pred, truth, strict=True))
                    if groups[j // 2] != c
                )
                / (2 * (22 - groups.count(c)))
                for c in sorted(set(groups))
            },
        )
    return report


def behavior(rec: Row, count: int) -> Row:
    cases = rec["cases"]
    expected = {"native", "ablated", *ARMS}
    need(
        len(cases) == count + 12 and len({c["identity"] for c in cases}) == len(cases),
        "panel size",
    )
    for c in cases:
        need(
            set(c["scores"]) == expected and c["tokens"] > 0 and hexid(c["identity"]),
            "paired scores",
        )
        for logp, correct in c["scores"].values():
            need(
                math.isfinite(logp) and logp <= 0 and type(correct) is bool,
                "likelihood",
            )
    result: Row = {}
    for key, flag, n in (("dev", False, count), ("retention", True, 12)):
        rows = [c for c in cases if c["retention"] is flag]
        need(len(rows) == n and len({c["index"] for c in rows}) == n, "case count")
        result[key] = {}
        for name in sorted(expected):
            mean = sum(r["scores"][name][0] for r in rows) / n
            result[key][name] = dict(
                n=n,
                logp=mean,
                delta=mean - sum(r["scores"]["native"][0] for r in rows) / n,
                accuracy=sum(r["scores"][name][1] for r in rows) / n,
            )
    return result


def check_audit(run: Row, jobs: list[Row], suites: list[str]) -> None:
    need(set(run["audit"]) == set(suites), "audit suite")
    for s in suites:
        row = run["audit"][s]
        mass = row["mass"]
        need(
            len(mass) == 48
            and all(0 <= x <= 1 for x in mass)
            and row["excluded"] == 0.0,
            "weights",
        )
        expected = []
        for j in jobs[:48]:
            name = run["arm"]
            allowed = (
                (
                    j["chart"] == "causal_text_llm"
                    and j["repo"].lower().startswith(("meta-llama/llama", "qwen/qwen"))
                )
                if name == ARMS[0]
                else j["chart"] in (CHARTS[0], CHARTS[1], CHARTS[5])
                if name == ARMS[1]
                else True
            )
            expected.append(int(allowed and s in j["clean"]))
        for x, b in zip(mass, expected, strict=True):
            need(
                abs(x - b / max(sum(expected), 1)) < 1e-6 and (b == 1 or x == 0),
                "donor mass",
            )


def validate(data: Row, split: Row) -> Row:
    need(
        [split[k] for k in ("fit", "validation", "reserved", "crossings")]
        == [115060, 22390, 22550, 0],
        "splits",
    )
    need(
        [g["n"] for g in split["groups"]] == [92, 84071, 10000, 115060]
        and len(split["live_validation"]) == 23,
        "cohorts",
    )
    jobs = split["jobs"]
    need(
        len(jobs) == 51
        and len({j["repo"] for j in jobs}) == 51
        and len({j["component"] for j in jobs[:48]}) == 20,
        "donors",
    )
    need(
        all(
            j["donor"] == (i < 48) and j["split"] == ("val" if i == 50 else "fit")
            for i, j in enumerate(jobs)
        ),
        "ineligible checkpoint",
    )
    screen = data["screen"]
    need(
        len(split["suites"]) == 15
        and screen["suites"] == sorted(split["suites"])
        and screen["references"] == 60,
        "signatures",
    )
    need(
        screen["counts"] == [152064, 445440, 451072]
        and screen["states"] == 1048576
        and screen["threshold"] == 0.5
        and 0 < screen["max_cosine"] < 0.5
        and screen["hits"]
        == dict.fromkeys(["exact", "word", "token", "span", "syntax", "semantic"], 0),
        "screen",
    )
    vault = data["vault"]
    need(
        vault["private_before"] is True
        and vault["private_after"] is True
        and hexid(vault["oid"], 40)
        and len(set(vault["shards"])) == 51,
        "private vault",
    )
    for i, (job, r) in enumerate(zip(jobs, data["receipts"], strict=True)):
        need(
            all(r[k] == v for k, v in job.items())
            and r["bank"] == screen["sha256"]
            and 0 < r["peak"] < 4_000_000_000,
            "probe job",
        )
        need(
            sum(r["counts"].values()) == 1048576
            and sum(r["quarter"].values()) == 262144
            and r["start"] < r["end"]
            and hexid(r["sha256"]),
            "counts",
        )
        need(
            bool(
                re.fullmatch(
                    f"study49/tier2/{i:03d}-[a-f0-9]{{64}}[.]safetensors",
                    vault["shards"][i],
                )
            ),
            "payload",
        )
    runs = data["runs"]
    expected = {(a, s) for a in ARMS for s in (SEEDS if a != ARMS[-1] else SEEDS[:1])}
    need(
        len(runs) == 19 and {(r["arm"], r["seed"]) for r in runs} == expected,
        "replicates",
    )
    budgets = set()
    for r in runs:
        idx = ARMS.index(r["arm"])
        need(
            r["mode"] == MODES[idx]
            and r["fit_counts"][0] == split["groups"][min(3, idx)]["n"],
            "cohort",
        )
        if idx < 6:
            budgets.add((r["active"], r["steps"], r["flops"]))
            need(
                r["active"] == 110224
                and r["steps"] == STEPS
                and r["flops"] > 0
                and hexid(r["checkpoint"]),
                "training",
            )
        else:
            need(
                r["checkpoint"] is None
                and r["active"] == r["steps"] == r["flops"] == 0,
                "analytical control",
            )
        check_audit(r, jobs, split["suites"])
    need(len(budgets) == 1, "unmatched training")
    need(
        len(data["pairs"]) == 22 and len({p[0] for p in data["pairs"]}) == 9,
        "directed pairs",
    )
    for panel, nrows in (("response", 23), ("population", 22390)):
        tags = data["panels"][panel]["tags"]
        expected_tags = (
            split["validation_counts"]
            if nrows == 22390
            else [sum(r[4] == c for r in split["live_validation"]) for c in CHARTS]
        )
        need([tags.count(i) for i in range(6)] == expected_tags, "chart coverage")
    need(
        data["panels"]["bridge"]["tags"] == [CHARTS.index(p[2]) for p in data["pairs"]],
        "pair destination",
    )
    for index, suite in [(35, "chartqa"), (48, "mmlu_pro")]:
        body = data["behavior"][suite]
        need(
            body["repo"] == jobs[index]["repo"]
            and body["revision"] == jobs[index]["revision"]
            and body["suite"] == suite,
            "receiver drift",
        )
    scores = {}
    for k, task in enumerate(TASKS):
        panel = data["panels"][task]
        need(set(panel["arms"]) == set(ARMS), "missing comparison")
        scores[task] = replay(panel, k, panel["arms"])
    scores["behavior"] = {
        key: behavior(data["behavior"][key], n)
        for key, n in [("mmlu_pro", 67), ("chartqa", 32)]
    }
    scores["bridge_sensitivity"] = sensitivity(
        data["panels"]["bridge"], data["pairs"], split
    )
    return scores


def check_package(root: Path) -> None:
    p = read(root / "packages.json")
    need(
        p["digest"] == LOCKED == sha(pack(p["files"]))
        and len(p["files"]) == 115
        and p["versions"]
        == {
            "behavioral-fingerprinting": "1.0.0",
            "behavioral-algebra": "1.0.0",
            "weight-decoding": "1.1.0",
        },
        "package identity",
    )
    if len(root.parents) >= 3:
        repo = root.parents[2]
        sources = sorted(repo.glob("0*/[a-z]*-*/src/**/*.py"))
        if sources:
            need(
                {str(f.relative_to(repo)): sha(f.read_bytes()) for f in sources}
                == p["files"],
                "source drift",
            )


EXPORT = "heldout.json.gz"
SUM = "heldout.sha256"


def referee(pin: Row) -> Row:
    return dict(binding=pin, scope=SCOPE, status="independent-pass")


def unsealed(root: Path, binding: Row, split: Row, data: Row) -> Row | None:
    path = root / EXPORT
    checksum = root / SUM
    if not any(p.exists() or p.is_symlink() for p in (path, checksum)):
        return None
    need(
        all(p.is_file() and not p.is_symlink() for p in (path, checksum)),
        "incomplete export",
    )
    raw = path.read_bytes()
    need(checksum.read_bytes() == f"{sha(raw)}  {EXPORT}\n".encode(), "export checksum")
    obj = json.loads(gzip.decompress(raw))
    need(
        isinstance(obj, dict)
        and set(obj) == {"binding", "execution", "referee", "roster", "rows", "report"}
        and obj["binding"] == binding
        and obj["referee"] == referee(binding)
        and isinstance(obj["execution"], str)
        and obj["execution"].startswith("in-"),
        "confirmation identity",
    )
    report = aggregate(
        obj["rows"], obj["roster"], split["confirmation"], data["behavior"]
    )
    need(pack(report) == pack(obj["report"]), "confirmation replay")
    return report


def verify(root: Path = ROOT, *, sealed: bool = False) -> Row:
    sums = root / "SHA256SUMS"
    lines = sums.read_text().splitlines()
    hashes = {}
    for line in lines:
        h, name = line.split("  ")
        file = root / name
        need(
            name not in hashes
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts
            and file.is_file()
            and not file.is_symlink()
            and sha(file.read_bytes()) == h,
            "inventory " + name,
        )
        hashes[name] = h
    expected = {
        p.relative_to(root).as_posix()
        for p in [
            *root.glob("*.py"),
            *root.glob("tests/*.py"),
            *root.glob("*.md"),
            *root.glob("*.json"),
            *root.glob("*.gz"),
            root / "mypy.ini",
            root / "volume.sha256",
        ]
    }
    expected.discard(EXPORT)
    need(set(hashes) == expected and not sums.is_symlink(), "incomplete inventory")
    need(hashes["volume.sha256"] == VOLUME, "volume commitment")
    check_package(root)
    volume = {}
    for entry in (root / "volume.sha256").read_text().splitlines():
        hexdigest, rel = entry.split("  ")
        need(
            hexid(hexdigest)
            and rel not in volume
            and not Path(rel).is_absolute()
            and ".." not in Path(rel).parts,
            "volume index",
        )
        volume[rel] = hexdigest
    data = json.loads(gzip.decompress((root / "development.json.gz").read_bytes()))
    need(volume["bank.safetensors"] == data["screen"]["sha256"], "bank digest")
    for i, receipt in enumerate(data["receipts"]):
        need(
            volume[f"sketches/{i:03d}.safetensors"] == receipt["sha256"],
            "sketch digest",
        )
    for r in data["runs"]:
        if r["checkpoint"]:
            need(
                volume[
                    "checkpoints/%s-%s.safetensors" % (ARMS.index(r["arm"]), r["seed"])
                ]
                == r["checkpoint"],
                "checkpoint digest",
            )
    split = read(root / "splits_manifest.json")
    pin = split["confirmation"]
    need(
        split["atlas"] == ATLAS
        and sha(pack({k: v for k, v in split.items() if k != "confirmation"}))
        == volume["splits_manifest.json"]
        and all(
            hexid(pin[k])
            for k in (
                "repository_sha256",
                "development_sha256",
                "targets_sha256",
                "live_sha256",
            )
        )
        and len(pin["response"]) == 24
        and len(pin["bridge"]) == 28
        and len({i for i, _, _ in pin["response"]}) == 24
        and all(
            0 <= i < N and hexid(c) and t in range(6) for i, c, t in pin["response"]
        )
        and all(
            i in {r[0] for r in pin["response"]}
            and a != b
            and a in range(6)
            and b in range(6)
            for i, a, b in pin["bridge"]
        ),
        "confirmation design",
    )
    scores = validate(data, split)
    need(pack(scores) == pack(read(root / "scoreboard.json")), "score replay")
    binding = dict(
        scope=SCOPE,
        protocol=hashes["PROTOCOL.md"],
        confirmation=hashes["confirmation.py"],
        packages_file=hashes["packages.json"],
        inventory=sha(sums.read_bytes()),
        development=hashes["development.json.gz"],
        volume=hashes["volume.sha256"],
        scorer=hashes["score_frozen.py"],
        split=hashes["splits_manifest.json"],
        packages=LOCKED,
    )
    report = unsealed(root, binding, split, data)
    need(not sealed or report is None, "already confirmed")
    if report is not None:
        return dict(**binding, heldout=report)
    return binding


def offline(event: str, args: tuple[Any, ...]) -> None:
    if event.startswith("socket."):
        raise PermissionError("Offline replay")


if __name__ == "__main__":
    sys.addaudithook(offline)
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(verify(), sort_keys=True))
