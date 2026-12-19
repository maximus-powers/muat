"""Standard library verification and paired development or confirmation scoring."""

from __future__ import annotations
import argparse
import ast
import gzip
import io
import json
from pathlib import Path

from grid import PARTITIONS, PRICE, SEED, context, sizes
from metrics import (
    JOBS,
    integer,
    real,
    Row,
    canonical,
    latency,
    layer_bytes,
    need,
    parse,
    sha,
    summarize,
    serving_score,
)

ROOT = Path(__file__).resolve().parent
SCOPE = "triton_cuda_sublinear_ultra_circuit_engine_and_vllm_plugin_stage2"
SOURCE = "f1bd44a319b01f58d2fbcd9c763aa14a184bfb394c546b588a2853c2972a5f75"
EXPORT = ("heldout.json.gz", "heldout.sha256")
VOLUME = "muat-study48-ultra-circuit-engine-vol"
PROD = "muat-study48-stage2-recovery-vol"
AUDIT = "muat-study48-independent-audit-v2"
IGNORED = {
    ".work",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".git",
}


def inventory(root: Path) -> dict[str, str]:
    found = {}

    def walk(p: Path) -> None:
        for file in p.iterdir():
            rel = str(file.relative_to(root))
            if file.name in IGNORED:
                continue
            need(not file.is_symlink(), "linked file")
            if rel in (*EXPORT, "SHA256SUMS"):
                continue
            if file.is_dir():
                walk(file)
            else:
                found[rel] = sha(file.read_bytes())

    walk(root)
    return found


def sums(files: dict[str, str]) -> bytes:
    return "".join(f"{files[k]}  {k}\n" for k in sorted(files)).encode()


def unpack(raw: bytes) -> Row:
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
        b = f.read(45_000_001)
    need(len(b) <= 45_000_000, "oversized record")
    return parse(b)


def packages(root: Path, repo: Path | None = None) -> None:
    spec = parse((root / "packages.json").read_bytes())
    need(
        len(spec["files"]) == 115
        and spec["digest"] == SOURCE == sha(canonical(spec["files"]).rstrip(b"\n")),
        "package identity",
    )
    need(
        spec["versions"]
        == {
            "behavioral-fingerprinting": "1.0.0",
            "behavioral-algebra": "1.0.0",
            "weight-decoding": "1.1.0",
        },
        "versions",
    )
    if repo is not None:
        actual = {
            str(p.relative_to(repo)): sha(p.read_bytes())
            for p in repo.glob("0*/[a-z]*-*/src/**/*.py")
        }
        need(spec["files"] == actual, "package tree")


def split() -> Row:
    return dict(
        scope=SCOPE,
        production=PROD,
        audit=AUDIT + ":/referee.json",
        jobs=list(JOBS),
        micro_usd_s=PRICE,
        panels={
            p: dict(
                seed=s,
                context=context(p),
                batches=list(sizes(p)),
                prompt=[1, 3, 7, 12, 16, 31]
                if p == "development"
                else [2, 11, 15, 18, 20, 26, 30],
            )
            for p, s in SEED.items()
        },
    )


def binding(root: Path) -> Row:
    return dict(
        scope=SCOPE,
        source=SOURCE,
        **{
            f: sha((root / f).read_bytes())
            for f in (
                "SHA256SUMS",
                "development.json.gz",
                "raw.sha256",
                "splits_manifest.json",
                "score_frozen.py",
                "confirmation.py",
                "scoreboard.json",
                "runtime.json",
            )
        },
    )


def confirmation_code(kind: str, study: Path = ROOT) -> dict[str, str]:
    return {
        name: (study / name).read_text()
        for name in ("grid.py", "worker.py", kind + ".py")
    }


def confirmation_sources(kind: str) -> dict[str, str]:
    return {name: sha(code.encode()) for name, code in confirmation_code(kind).items()}


def check_execution(r: Row, chip: str, job: str, synthetic: bool = False) -> None:
    need(
        integer(r["count"], 1)
        and r["count"] == (PARTITIONS[chip] if job == "layout" else 1),
        "partition",
    )
    need(
        r["distribution"] == "1.1.0"
        and real(r["started"])
        and real(r["finished"])
        and 0 < r["started"] < r["finished"],
        "execution",
    )
    gpu = "A100" if chip == "A100-80GB" else chip
    device = r["device"]
    need(
        type(device) is str
        and bool(device.strip())
        and gpu in device
        and (chip != "L4" or "L40S" not in device)
        and (chip != "A100-80GB" or "80GB" in device)
        and type(r["task"]) is str
        and r["task"].startswith("synthetic-" if synthetic else "ta-"),
        "hardware",
    )


def validate(records: Row, panel: str, runtime: Row, synthetic: bool = False) -> Row:
    need(panel in SEED, "panel")
    for name, r in records.items():
        job = r["job"]
        chip = r["chip"]
        need(
            panel == r["panel"]
            and chip in PRICE
            and job in JOBS
            and name == f"{chip}-{job}",
            "workload identity",
        )
        check_execution(r, chip, job, synthetic)
        data = runtime["serving" if job == "serving" else "cuda"]
        need(all(r[k] == v for k, v in data.items()), "runtime")
        kind = "kernels" if job.isdecimal() else job
        files = (
            confirmation_sources(kind)
            if panel == "heldout"
            else runtime["sources"][kind]
        )
        need(files == r["sources"], "worker source")
    return summarize(records, panel)


def diagnostics(
    rows: Row, records: Row, board: Row, runtime: Row, root: Path = ROOT
) -> dict[str, str]:
    code = rows["code"]
    prefix = "development/eager/"
    expected = (root / "serving.py").read_text()
    start = expected.index("            compilation_config={")
    stop = expected.index("            },", start) + len("            },")
    need(
        code["serving.py"]
        == expected[:start] + "            enforce_eager=True," + expected[stop:],
        "eager substitution",
    )
    need(
        code["grid.py"] == (root / "grid.py").read_text()
        and sha(code["worker.py"].encode())
        == runtime["sources"]["serving"]["worker.py"],
        "diagnostic code",
    )
    sources = {k: sha(v.encode()) for k, v in code.items()}
    files = {prefix + "code/" + k: v for k, v in sources.items()}
    need(set(rows["runs"]) == set(PRICE), "diagnostic coverage")
    for chip, rec in rows["runs"].items():
        captured = records[chip + "-serving"]
        need(
            rec["sources"] == sources
            and rec["panel"] == "development"
            and rec["job"] == "serving"
            and rec["chip"] == chip
            and all(rec[k] == v for k, v in runtime["serving"].items()),
            "diagnostic identity",
        )
        check_execution(rec, chip, "serving")
        data = rec["data"]
        need(data["graphs"] == 0, "eager control")
        stats = serving_score(data, "development", chip)
        stats.update(
            same_checkpoint=data["checkpoint"] == captured["data"]["checkpoint"],
            matches_graph=data["generated"] == captured["data"]["generated"],
        )
        board[chip]["eager_serving"] = stats
        files[prefix + chip + "-serving.json"] = sha(canonical(rec))
    return files


def verify_development(root: Path) -> tuple[Row, Row]:
    checksum = root / "SHA256SUMS"
    need(
        not checksum.is_symlink() and sums(inventory(root)) == checksum.read_bytes(),
        "freeze checksums",
    )
    packages(root)
    need(
        parse((root / "splits_manifest.json").read_bytes()) == split(), "split manifest"
    )
    runtime = parse((root / "runtime.json").read_bytes())
    archive = (root / "development.json.gz").read_bytes()
    need(
        sha(archive)
        == "7e9b549bab8c76102ab2d6df11f20a6cf87216cbbf8c11f1267ff71123d05696",
        "development archive",
    )
    bundle = unpack(archive)
    files = {path: sha(canonical(r)) for path, r in bundle["records"].items()}
    for path, source in bundle["sources"].items():
        files[path] = sha(source.encode())
        name = Path(path).name
        need(
            name in {"grid.py", "layout.py", "serving.py", "worker.py", "kernels.py"},
            "unexpected source",
        )
        if name in {"worker.py", "layout.py"}:
            # Confirmation adds measurement fields absent from the archived scripts.
            continue
        need(
            ast.dump(ast.parse(source))
            == ast.dump(ast.parse((root / name).read_text())),
            "worker syntax drift",
        )
    for path, r in bundle["records"].items():
        need(Path(path).name == r["chip"] + "-" + r["job"] + ".json", "receipt path")
        for filename, digest in r["sources"].items():
            need(
                files[str(Path(path).parent / "code" / filename)] == digest,
                "measured source",
            )
    files.update(runtime["dist"])

    records = {Path(path).stem: r for path, r in bundle["records"].items()}
    need(len(records) == len(bundle["records"]), "duplicate job")
    board = validate(records, "development", runtime)
    files.update(diagnostics(bundle["eager"], records, board, runtime, root))
    need(sums(files) == (root / "raw.sha256").read_bytes(), "volume inventory")
    need(
        canonical(board) == (root / "scoreboard.json").read_bytes(),
        "development scoreboard",
    )
    return records, board


def check_export(raw: bytes, pin: Row, runtime: Row) -> Row:
    report = unpack(raw)
    need(report["binding"] == pin and report["scope"] == SCOPE, "export binding")
    is_fixture = report["kind"] == "synthetic"
    if is_fixture:
        from synthetic import fixture

        need(canonical(report) == canonical(fixture(pin, runtime)), "synthetic fixture")
    else:
        need(
            report["kind"] == "production" and report["execution"].startswith("in-"),
            "execution identity",
        )
        need(
            report["referee"]
            == dict(binding=pin, scope=SCOPE, status="independent-pass"),
            "referee",
        )
    board = validate(report["records"], "heldout", runtime, is_fixture)
    need(canonical(board) == canonical(report["scoreboard"]), "export replay")
    return dict(kind=report["kind"], scoreboard=board)


def verify(root: Path = ROOT) -> Row:
    _, board = verify_development(root)
    data, digest = [root / n for n in EXPORT]
    if not data.exists() and not digest.exists():
        return dict(
            status="sealed",
            cells=sum(r["grid"]["cells"] for r in board.values()),
            binding=binding(root),
        )
    need(data.is_file() and digest.is_file(), "partial export")
    raw = data.read_bytes()
    need(digest.read_bytes() == sums({EXPORT[0]: sha(raw)}), "export checksum")
    return check_export(raw, binding(root), parse((root / "runtime.json").read_bytes()))


def detail(records: Row) -> None:
    for job, r in sorted(records.items()):
        if not r["job"].isdecimal():
            continue
        for row in r["data"]:
            key = row["key"]
            for case in row["cases"]:
                for name, m in case["methods"].items():
                    stats = latency(m["ms"], key[-1], 1, r["chip"], m["peak"])
                    print(
                        json.dumps(
                            dict(
                                job=job,
                                key=key,
                                skip=case["skip"],
                                method=name,
                                **stats,
                                weight_bytes_per_token=layer_bytes(
                                    key, case["skip"], name
                                ),
                                error=m["error"],
                                mismatches=m["mismatches"],
                            )
                        )
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--layers", action="store_true")
    mode.add_argument("--scoreboard", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(), sort_keys=True))
    else:
        rec, table = verify_development(ROOT)
        if args.layers:
            detail(rec)
        else:
            print(json.dumps(table, indent=2))
