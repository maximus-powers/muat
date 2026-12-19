"""Single-use confirmation custody. Import and offline replay have no side effects."""

from __future__ import annotations

import hmac
import json
import os
from pathlib import Path
from typing import Any, Callable

from metrics import Row, check, canonical, sha, grams, SUITES, PINS, IMAGES

SCOPE = "from_scratch_multiresolution_whole_model_scaling_laws_stage2"
APPROVER = "human:88988207-ed6b-428e-923a-8d3985c20ef1:" + SCOPE
REFEREE = "muat-study51-independent-audit:/referee.json"
PRODUCTION = "muat-study51-stage2-prod-vol"
COUNTERS = ("claims", "dispatches", "reads", "evaluations", "exports")
OUTCOMES = ("pass", "fail", "timeout")
WORKERS = 6


def custody() -> Row:
    return dict(
        approver=APPROVER,
        referee=REFEREE,
        production=PRODUCTION,
        counts=dict.fromkeys(COUNTERS, 0),
        workers=[6, 8],
        single_use=True,
        enabled=False,
    )


def verify(manifest: Row) -> None:
    check(
        canonical(manifest["stage2"]) == canonical(custody())
        and manifest["production_items"] == [],
        "Production access or custody change",
    )
    check(set(manifest["open"]) == set(SUITES), "Task coverage")
    for ids in manifest["open"].values():
        check(
            bool(ids) and len(set(ids)) == len(ids),
            "Duplicate or empty development split",
        )


def judge(pair: Any) -> int:
    check(
        isinstance(pair, list) and len(pair) == 2 and all(x in OUTCOMES for x in pair),
        "Invalid EvalPlus outcomes",
    )
    return int(pair == ["pass", "pass"])


def authorize(grant: str, decision: Row, binding: Row) -> None:
    check(
        hmac.compare_digest(grant.encode(), APPROVER.encode()),
        "Human authorization required",
    )
    check(
        binding.get("status") == "frozen"
        and binding.get("eligible") is True
        and binding.get("scope") == SCOPE,
        "Ineligible development result",
    )
    check(
        decision.get("status") == "independent-pass"
        and decision.get("scope") == SCOPE
        and canonical(decision.get("binding")) == canonical(binding),
        "Independent review",
    )
    for value in [
        decision.get("panel_sha256"),
        binding.get("study"),
        binding.get("checkpoint"),
    ]:
        check(
            isinstance(value, str)
            and len(value) == 64
            and all(c in "0123456789abcdef" for c in value),
            "Missing commitment",
        )


def state(base: Path) -> list[int]:
    files = {p.name for p in base.iterdir()}
    check(
        files == {k + ".json" for k in COUNTERS[: len(files)]}
        and all(p.is_file() and not p.is_symlink() for p in base.iterdir()),
        "Custody order",
    )
    return [int(k + ".json" in files) for k in COUNTERS]


def advance(base: Path, volume: Any, index: int, record: Row) -> None:
    volume.reload()
    check(
        state(base) == [1] * index + [0] * (5 - index),
        "Spent or interrupted confirmation",
    )
    path = base / (COUNTERS[index] + ".json")
    raw = canonical(record)
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    volume.commit()
    volume.reload()
    check(
        path.read_bytes() == raw
        and state(base) == [1] * (index + 1) + [0] * (4 - index),
        "Custody readback",
    )


def panel_check(panel: Row, split: Row, decision: Row) -> None:
    check(sha(canonical(panel)) == decision["panel_sha256"], "Panel identity")
    check(set(panel["ids"]) == set(SUITES) - {"gsm8k"}, "Confirmation suite set")
    for task, ids in {**panel["ids"], "passages": panel["passages"]}.items():
        seen = split["passages"] if task == "passages" else split["open"][task]
        check(
            isinstance(ids, list)
            and len(ids) > 0
            and len({str(i) for i in ids}) == len(ids)
            and not set(map(str, seen)).intersection(map(str, ids)),
            "Panel overlap",
        )
    check(len(panel["passages"]) == 128, "Confirmation passages")


def validate_export(
    export: Row, panel: Row, split: Row, decision: Row, binding: Row
) -> Row:
    from metrics import INSTALLATIONS

    verify(split)
    check(
        decision.get("status") == "independent-pass"
        and decision.get("scope") == SCOPE
        and canonical(decision.get("binding")) == canonical(binding)
        and binding.get("status") == "frozen"
        and binding.get("eligible") is True,
        "Unapproved export",
    )
    panel_check(panel, split, decision)
    check(
        canonical(export["binding"]) == canonical(binding)
        and export["panel_sha256"] == decision["panel_sha256"],
        "Export identity",
    )
    check(
        canonical(export["counts"]) == canonical(dict.fromkeys(COUNTERS, 1)),
        "Incomplete custody",
    )
    records = export["records"]
    check(set(records) == set(panel["ids"]) | {"retention"}, "Incomplete export")
    result = {}
    for task, r in records.items():
        pkg = (
            "evalplus"
            if task in ("humaneval", "mbpp")
            else "lighteval"
            if task == "math_500"
            else "lm_eval"
        )
        check(
            r["checkpoint"] == binding["checkpoint"]
            and r["task"] == task
            and r["vllm"] == "0.10.1.1"
            and r["image"] == IMAGES[pkg],
            "Unpaired confirmation record",
        )
        installation = r["installation"]
        check(
            r["panel_sha256"] == decision["panel_sha256"]
            and installation["package"] == pkg
            and installation["version"] == PINS[pkg]
            and installation["image"] == IMAGES[pkg]
            and installation["packages"] == r["packages"]
            and (installation["verified_files"], installation["installed_sha256"])
            == INSTALLATIONS[pkg],
            "Unverified evaluator",
        )
        if task == "retention":
            from metrics import retention

            result[task] = retention(r["witnesses"], panel["passages"])
            continue
        check(
            r["active_suite"] == task
            and r["package"] == pkg
            and r["version"] == PINS[pkg]
            and bool(r["artifacts"]),
            "Evaluator identity",
        )
        check(
            r["command"][:2]
            == {
                "lm_eval": ["lm_eval", "run"],
                "lighteval": ["lighteval", "vllm"],
                "evalplus": ["evalplus.evaluate", "--model"],
            }[pkg],
            "Upstream command",
        )
        scores = r["scores"]
        check(
            set(scores) == set(map(str, panel["ids"][task]))
            and all(x in (0, 1) for x in scores.values()),
            "Panel result coverage",
        )
        if pkg == "evalplus":
            check(
                {k: judge(pair) for k, pair in r["outcomes"].items()} == scores,
                "EvalPlus score mismatch",
            )
        result[task] = dict(correct=int(sum(scores.values())), n=len(scores))
    return result


def coordinate(
    base: Path,
    volume: Any,
    registry: Any,
    grant: str,
    decision: Row,
    binding: Row,
    split: Row,
    read_panel: Callable[[], Row],
    evaluate: Callable[[Row, int], Row],
) -> Row:
    """Called by the sole coordinator after binding the independent review."""
    verify(split)
    authorize(grant, decision, binding)
    volume.reload()
    check(state(base) == [0] * 5, "Already claimed")
    check(
        registry.put(SCOPE, sha(canonical(binding)), skip_if_exists=True) is True,
        "Duplicate production claim",
    )
    advance(base, volume, 0, dict(binding=binding, referee=sha(canonical(decision))))
    advance(
        base, volume, 1, dict(max_containers=WORKERS, panel=decision["panel_sha256"])
    )
    advance(base, volume, 2, dict(panel=decision["panel_sha256"]))
    panel = read_panel()
    panel_check(panel, split, decision)
    advance(base, volume, 3, dict(checkpoint=binding["checkpoint"]))
    records = evaluate(panel, WORKERS)
    export = dict(
        binding=binding,
        panel_sha256=decision["panel_sha256"],
        records=records,
        counts=dict.fromkeys(COUNTERS, 1),
    )
    validate_export(export, panel, split, decision, binding)
    advance(base, volume, 4, export)
    return export


def validate_live(w: Row) -> None:
    from weight_decoding.vllm_ultra_circuit_plugin import (
        validate_vllm_retention_witness,
    )

    check(
        validate_vllm_retention_witness(
            w, max_tokens=512, eos_token_ids=[151645, 151643], vocab_size=152064
        )
        == grams(w),
        "Retention mismatch",
    )


def binding_for(root: Path) -> Row:
    from score_frozen import verify as replay

    board = replay(root)
    return dict(
        scope=SCOPE,
        status=board["status"],
        eligible=board["eligible"],
        study=sha((root / "SHA256SUMS").read_bytes()),
        checkpoint=board["models"]["closed"]["checkpoint"],
    )


def verified_payload(root: Path, bundle: bytes) -> None:
    import io
    import tarfile

    from score_frozen import packages

    packages(root)
    expected = json.loads((root / "packages.json").read_bytes())["files"]
    scripts = {f.name: sha(f.read_bytes()) for f in root.glob("*.py")}
    found = {}
    study = {}
    with tarfile.open(fileobj=io.BytesIO(bundle)) as archive:
        for member in archive:
            check(member.isfile() or member.isdir(), "Non-file payload")
            if not member.isfile():
                continue
            src = archive.extractfile(member)
            check(src is not None, "Invalid source")
            if src is None:
                raise ValueError("No payload")
            path = Path(member.name)
            check(not path.is_absolute() and ".." not in path.parts, "Invalid path")
            if path.suffix == ".py":
                if path.parent.name == root.name:
                    study[path.name] = sha(src.read())
                else:
                    found[member.name] = sha(src.read())
    check(found == expected and study == scripts, "Worker source mismatch")


def fetch_record(
    volume: Any, receipt: str, task: str, panel: str, checkpoint: str
) -> Row:
    """Read a content-addressed record only in the networked coordinator."""
    check(
        isinstance(receipt, str)
        and len(receipt) == 64
        and all(c in "0123456789abcdef" for c in receipt),
        "Invalid transport receipt",
    )
    raw = b"".join(volume.read_file(receipt + ".json"))
    check(hmac.compare_digest(sha(raw), receipt), "Transport digest mismatch")
    record: Row = json.loads(raw)
    check(
        isinstance(record, dict)
        and record.get("task") == task
        and record.get("panel_sha256") == panel
        and record.get("checkpoint") == checkpoint
        and canonical(record) == raw,
        "Transport binding mismatch",
    )
    return record


def confirm(root: Path, grant: str, bundle: bytes) -> Row:
    """Run inside the coordinator with /audit read-only and /production writable."""
    from concurrent.futures import ThreadPoolExecutor

    binding = binding_for(root)
    check(binding["eligible"] is True, "Stage 2 closed")
    review = json.loads(Path("/audit/referee.json").read_bytes())
    authorize(grant, review, binding)
    verified_payload(root, bundle)
    import modal
    from dispatch import TRANSPORT, VOLUME, register

    output = modal.Volume.from_name(PRODUCTION)
    registry = modal.Dict.from_name("muat-study51-single-use", create_if_missing=True)
    split = json.loads((root / "splits_manifest.json").read_bytes())

    def read_panel() -> Row:
        panel: Row = json.loads(Path("/audit/panel.json").read_bytes())
        return panel

    def evaluate_once(panel: Row, n: int) -> Row:
        app = modal.App("muat-study51-confirmation")
        transport = modal.Volume.from_name(TRANSPORT, create_if_missing=True)
        mounts = {
            "/out": modal.Volume.from_name(VOLUME).with_mount_options(read_only=True),
            "/audit": modal.Volume.from_name(
                REFEREE.partition(":")[0]
            ).with_mount_options(read_only=True),
            "/transport": transport,
        }
        workers = {
            image: register(app, image, mounts, sealed=True)
            for image in ("lm", "light", "code")
        }

        def execute(task: str) -> tuple[str, Row]:
            key = (
                "code"
                if task in ("mbpp", "humaneval")
                else "light"
                if task == "math_500"
                else "lm"
            )
            result = (
                workers[key].spawn(bundle, task, "closed", review["panel_sha256"]).get()
            )
            return task, fetch_record(
                transport, result, task, review["panel_sha256"], binding["checkpoint"]
            )

        with app.run(detach=True), ThreadPoolExecutor(n) as pool:
            records = dict(pool.map(execute, [*sorted(panel["ids"]), "retention"]))
        for w in records["retention"]["witnesses"]:
            validate_live(w)
        return records

    return coordinate(
        Path("/production"),
        output,
        registry,
        grant,
        review,
        binding,
        split,
        read_panel,
        evaluate_once,
    )


if __name__ == "__main__":
    raise SystemExit("No confirmation grant or independent referee decision supplied.")
