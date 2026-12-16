"""Score the fixed matrix once after independent human authorization."""

import argparse
import json
import math
import os
import platform
import re
import subprocess
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import fmean, median
from time import perf_counter_ns

import torch
from torch import Tensor

from .. import experiments, measurement, protocol, splits
from .. import schedules as sch
from ..chunkings import KINDS, WIDTH
from ..splits import CFG, Panels, Record, Subject

FREEZE = "3b8fdae7045fedd0047c080855cf888772bfa4439ba8e770406f02fe21ecb18c"
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results"
CLAIMS = protocol.STATE.parent / "unseal_claims"
STUDY = "schedule_and_chunking_matrix"
START = "unseal_start_receipt.json"
SUMMARY = "heldout_summary.json"
REPORT = "heldout.md"


def authorization(ref: str) -> str:
    """Require an explicit human session identifier, independent of review."""
    ref = ref.strip()
    if not re.fullmatch(r"human:[A-Za-z0-9][A-Za-z0-9._:/#-]*", ref) or re.search(
        r"\b(agent|assistant|codex|bot|referee|none|null|unknown)\b",
        ref.replace("_", "-"),
        re.IGNORECASE,
    ):
        raise ValueError("Expected human:<session-reference>")
    return ref


def gpu_processes() -> list[int]:
    result = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    return [int(pid) for pid in result.splitlines()]


def runtime() -> Record:
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "cpu_threads": torch.get_num_threads(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def binding(manifest: Record) -> Record:
    return {
        "freeze_sha256": FREEZE,
        "scorer_sha256": protocol.hash_file(Path(__file__)),
        "initializer_sha256": protocol.hash_file(
            Path(__file__).with_name("__init__.py")
        ),
        "study_checksums_sha256": protocol.hash_file(splits.ROOT / "SHA256SUMS"),
        "study_readme_sha256": protocol.hash_file(splits.ROOT / "README.md"),
        "package": version("behavioral-refinement"),
        "modules": protocol.source_hashes()["package"],
        "runtime": runtime(),
        "protocol": CFG,
        "basis_sha256": manifest["basis_sha256"],
        "panels": manifest["split"]["panels"],
        "validation_selection": manifest["analysis"]["promotion"]["selected"],
        "timing_batch": 512,
    }


def check_binding(manifest: Record) -> str:
    data = (HERE / "scorer_binding.json").read_bytes()
    digest = sha256(data).hexdigest()
    sums = (HERE / "SHA256SUMS_STAGE2").read_text().splitlines()
    if f"{digest}  scorer_binding.json" not in sums or json.loads(data) != binding(
        manifest
    ):
        raise ValueError("Scorer binding mismatch")
    return digest


def panel(name: str, manifest: Record) -> Tensor:
    """Reconstruct one committed panel using its position in the frozen config."""
    seed = CFG["seed"] + 2 * list(CFG["panels"]).index(name)
    n = CFG["panels"][name]
    x = splits.inputs(n, seed, "collateral" in name or "retention" in name)
    if name == "X_screen_and_pretrain":
        x[1::2] = splits.inputs(n // 2, seed + 1, True)
    if splits.digest(x) != manifest["split"]["panels"][name]["raw_sha256"]:
        raise ValueError("Panel digest mismatch")
    return x


def reload_validation(manifest: Record) -> tuple[Tensor, Panels, list[Record]]:
    raw = protocol.BASIS.read_bytes()
    if (
        str(protocol.BASIS) != manifest["basis_path"]
        or sha256(raw).hexdigest() != manifest["basis_sha256"]
    ):
        raise ValueError("Basis digest mismatch")
    basis = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(32, 32)
    dev = {
        k: panel(k, manifest)
        for k in CFG["panels"]
        if not k.endswith("_test") and k != "X_fit"
    }
    rows = [
        json.loads(line)
        for line in (protocol.RESULTS / "validation.jsonl").read_text().splitlines()
    ]
    parity = []
    for regime, index in (("A", 0), ("A", 8), ("B", 0)):
        subject = splits.subject("val", regime, index, dev["X_screen_and_pretrain"])
        saved = next(
            r
            for r in rows
            if (r["subject"], r["schedule"], r["chunking"])
            == (subject.key, sch.CYCLIC, WIDTH)
        )
        net, work = experiments.synthesize(
            subject, dev, basis, WIDTH, sch.CYCLIC, subject.target(dev["P_target"])
        )
        actual = experiments.evaluate(net, subject, dev)
        if work["solves"] != saved["solves"] or any(
            not math.isclose(actual[key], saved[key], rel_tol=1e-5, abs_tol=1e-7)
            for key in ("target_mse", "drift", "zero_delta")
        ):
            raise ValueError("Validation replay mismatch")
        parity.append(
            {
                "subject": subject.key,
                "schedule": sch.CYCLIC,
                "chunking": WIDTH,
                **actual,
            }
        )
    return basis, dev, parity


def encode(value: Record) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def exclusive(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    sync_directory(path.parent)


def sync_directory(path: Path) -> None:
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def claim(receipt: Record) -> None:
    """Permanent exclusive lock. Any interruption consumes the attempt."""
    payload = encode(receipt)
    shared = CLAIMS / f"{STUDY}_claim.json"
    exclusive(CLAIMS / f"{STUDY}.lock", b"single use\n")
    if any(
        os.path.lexists(p)
        for p in (shared, OUTPUT / START, OUTPUT / SUMMARY, OUTPUT / REPORT)
    ):
        raise FileExistsError("Prior scoring artifact")
    OUTPUT.mkdir(exist_ok=True)
    sync_directory(OUTPUT.parent)
    exclusive(shared, payload)
    exclusive(OUTPUT / START, payload)


def screened_subject(
    regime: str, index: int, seed: int, composite: bool, screen: Tensor
) -> Subject:
    """Mirror the development constructor with the separately reserved lineage."""
    scores: Record = {}
    base = (
        splits.fit_teacher(screen, splits.task(seed, None, True), seed + 1, scores)
        if regime == "B"
        else None
    )
    teachers, siblings = [], []
    positive = screen[screen[:, 0] > 0]
    for home in range(4 if composite else 1):
        key = seed + 10 * (home + 1)
        oracle = splits.task(key, home if composite else None, False)
        active = positive[splits.domain(positive) == home] if composite else positive
        teachers.append(splits.fit_teacher(active, oracle, key + 1, scores))
        siblings.append(splits.fit_teacher(active, oracle, key + 2, scores))
    family = "composite" if composite else "circuit" if base is None else "edit"
    return Subject(
        f"test/{regime}/{index}", regime, family, base, teachers, siblings, scores
    )


def cohort(screen: Tensor) -> list[Subject]:
    n = CFG["per_regime"]["test"]
    return [
        screened_subject(
            r, i, splits.lineage("test", r, i), r == "A" and i >= n // 2, screen
        )
        for r in "AB"
        for i in range(n)
    ]


def designs(regime: str) -> list[Record]:
    cells = [cell for cell in sch.matrix() if cell["regime"] == regime]
    extras = [(kind, sch.BUDGET) for kind in KINDS]
    if regime == "A":
        extras.extend([(WIDTH, sch.JOINT_RIDGE), (WIDTH, sch.ORDER)])
    return cells + [
        {"regime": regime, "chunking": kind, "schedule": name, "status": "control"}
        for kind, name in extras
    ]


def measure_subject(
    subject: Subject,
    probes: Panels,
    queries: Panels,
    basis: Tensor,
    stream: torch.cuda.Stream,
    costs: dict[tuple[str, str, str], Record],
) -> list[Record]:
    """Keep synthesis inputs separate and use the frozen validation batch size for timing."""
    x = probes["P_target"]
    y = subject.target(x)
    rows = []
    for cell in designs(subject.regime):
        kind, name = cell["chunking"], cell["schedule"]
        key = subject.regime, kind, name
        start = perf_counter_ns()
        net, charges = experiments.synthesize(subject, probes, basis, kind, name, y)
        elapsed = (perf_counter_ns() - start) * 1e-6
        signature = [
            charges[k]
            for k in ("solves", "gates", "rescored", "jacobians", "proposals")
        ]
        if key not in costs:
            with measurement.Work() as work:
                replay, counts = experiments.synthesize(
                    subject, probes, basis, kind, name, y
                )
            if not torch.equal(replay.blocks, net.blocks) or counts != charges:
                raise ValueError("Cost replay mismatch")
            costs[key] = {
                "flops": work.flops,
                "linear_systems": work.linear_systems,
                "signature": signature,
            }
        if costs[key]["signature"] != signature:
            raise ValueError("Changed solver path")
        times = measurement.latency(net, queries["X_target_val"][:512], stream)
        scores = experiments.evaluate(net, subject, queries)
        probe = experiments.mse(net(x), y)
        target = scores.pop("target_mse")
        drift = scores.pop("drift")
        row = dict(
            subject=subject.key,
            family=subject.family,
            **cell,
            **net.inventory(),
            **charges,
            **costs[key],
            **scores,
            synthesis_ms=elapsed,
            inference_us=times["compiled_us"],
            merged_inference_us=times["inference_us"],
            probe_mse=probe,
            heldout_target_mse=target,
            target_minus_probe_mse=target - probe,
            heldout_collateral_drift_mse=drift if subject.base else None,
            collateral_pass=drift <= CFG["promotion"]["max_subject_collateral_mse"]
            if subject.base
            else None,
        )
        if name in sch.SCHEDULES:
            row.update(
                experiments.controls(
                    subject, {**probes, **queries}, basis, kind, name, y
                )
            )
        rows.append(row)
    if subject.regime == "A":
        width = {r["schedule"]: r for r in rows if r["chunking"] == WIDTH}
        if width[sch.CYCLIC]["trace"][:8] != width[sch.GREEDY]["trace"] or [
            width[k]["solves"]
            for k in (sch.GREEDY, sch.CYCLIC, sch.ORDER, sch.JOINT_RIDGE)
        ] != [8, 24, 24, 1]:
            raise ValueError("Primary solver mismatch")
    return rows


def aggregate(cell: Record, rows: list[Record]) -> Record:
    fields = [
        "heldout_target_mse",
        "probe_mse",
        "target_minus_probe_mse",
        "zero_delta",
        "arbitrary_shuffle_mse",
    ]
    if cell["status"] != "control":
        fields.extend(
            [
                "same_task_competent_sibling_swap",
                "sibling_gap",
                "sibling_own_mse",
                "shuffled_probe_readings",
            ]
        )
    means = {k: fmean(r[k] for r in rows) for k in fields}
    times = {
        k: median(r[k] for r in rows)
        for k in ("synthesis_ms", "inference_us", "merged_inference_us")
    }
    home = [r["home_regret"] for r in rows if r["family"] == "composite"]
    edit = cell["regime"] == "B"
    return dict(
        **cell,
        **means,
        **times,
        n=len(rows),
        flops=rows[0]["flops"],
        solves=rows[0]["solves"],
        proposals=rows[0]["proposals"],
        relative_mse=fmean(r["heldout_target_mse"] / r["zero_delta"] for r in rows),
        relabel_error=max(r["relabel_error"] for r in rows),
        home_regret=[fmean(v) for v in zip(*home, strict=True)],
        heldout_collateral_drift_mse=fmean(
            r["heldout_collateral_drift_mse"] for r in rows
        )
        if edit
        else None,
        collateral_pass_rate=fmean(r["collateral_pass"] for r in rows)
        if edit
        else None,
    )


def primary(width: dict[str, list[Record]]) -> Record:
    """Use the frozen paired estimator, allowing smaller synthetic strata."""
    specs = CFG["primary"]
    gen = splits.rng(specs["seed"])
    first = width[sch.GREEDY]
    pairs = {
        a["subject"]: b["heldout_target_mse"] - a["heldout_target_mse"]
        for a, b in zip(first, width[sch.CYCLIC], strict=True)
    }
    strata = {}
    draws = []
    for family in ("circuit", "composite"):
        values = torch.tensor(
            [pairs[r["subject"]] for r in first if r["family"] == family],
            dtype=torch.float64,
        )
        n = len(values)
        if not n or 2 * n != len(first):
            raise ValueError("Unbalanced primary strata")
        strata[family] = float(values.mean())
        draws.append(
            values[torch.randint(n, (specs["replicates"], n), generator=gen)].mean(1)
        )
    interval = torch.quantile(
        torch.stack(draws).mean(0), torch.tensor([0.025, 0.975], dtype=torch.float64)
    )
    means = {
        name: fmean(r["heldout_target_mse"] for r in width[name])
        for name in (sch.GREEDY, sch.CYCLIC, sch.JOINT_RIDGE, sch.ORDER)
    }
    return {
        "pairs": pairs,
        "means": means,
        "strata": strata,
        "difference": fmean(strata.values()),
        "interval": interval.tolist(),
    }


def summarize(rows: list[Record], selected: list[Record], n: int) -> Record:
    groups: dict[tuple[str, str, str], list[Record]] = {}
    for row in sorted(rows, key=lambda r: r["subject"]):
        groups.setdefault((row["regime"], row["chunking"], row["schedule"]), []).append(
            row
        )
    cells: list[Record] = []
    controls: list[Record] = []
    for regime in "AB":
        ids = sorted(f"test/{regime}/{i}" for i in range(n))
        for cell in designs(regime):
            group = groups[regime, cell["chunking"], cell["schedule"]]
            if [r["subject"] for r in group] != ids:
                raise ValueError("Missing or duplicate subject")
            destination = controls if cell["status"] == "control" else cells
            destination.append(aggregate(cell, group))
    if len(groups) != len(cells) + len(controls):
        raise ValueError("Unexpected design")
    width = {name: g for (r, k, name), g in groups.items() if r == "A" and k == WIDTH}
    secondary = {}
    for regime in "AB":
        effects = {
            k: fmean(
                b["heldout_target_mse"] - a["heldout_target_mse"]
                for a, b in zip(
                    groups[regime, k, sch.GREEDY],
                    groups[regime, k, sch.CYCLIC],
                    strict=True,
                )
            )
            for k in CFG["secondary"]["eligible"]
        }
        secondary[regime] = {**effects, "equal_mean": fmean(effects.values())}
    candidates = [
        {
            "validation": candidate,
            "heldout": {
                c["regime"]: c
                for c in cells
                if (c["chunking"], c["schedule"])
                == (candidate["chunking"], candidate["schedule"])
            },
        }
        for candidate in selected
    ]
    return {
        "primary": primary(width),
        "secondary": secondary,
        "e1_candidates": candidates,
        "cells": cells,
        "cost_controls": controls,
        "rows": rows,
    }


def markdown(result: Record) -> str:
    p = result["primary"]
    lo, hi = p["interval"]
    lines = [
        "# Held-out schedule comparison",
        "",
        f"Freeze `{result['receipt']['freeze_sha256']}`. Binding `{result['receipt']['binding_sha256']}`.",
        "",
        "## Fixed-read parallel width in regime A",
        "",
        (
            f"Three sweeps minus greedy gave {p['difference']:+.7f} target MSE across {len(p['pairs'])} subjects. "
            f"The paired stratified 95% interval was [{lo:+.7f}, {hi:+.7f}]."
        ),
        "",
    ]
    for name, value in p["means"].items():
        lines.append(f"- {name} gave {value:.7f} mean target MSE.")
    lines += ["", "## Secondary comparison", ""]
    for regime, effects in result["secondary"].items():
        lines.append(
            f"The equal mean across structured layouts was {effects['equal_mean']:+.7f} in {regime}."
        )
    lines += ["", "## Validation choices in frozen order", ""]
    for candidate in result["e1_candidates"]:
        a, b = candidate["heldout"]["A"], candidate["heldout"]["B"]
        lines.append(
            f"- {a['schedule']} with {a['chunking']} gave target MSE {a['heldout_target_mse']:.7f} in A and {b['heldout_target_mse']:.7f} in B."
        )
    lines += [
        "",
        "## Matrix and cost controls",
        "",
        (
            "The gap subtracts probe MSE from target MSE. Graph times cover 512 queries. Only B has a collateral constraint. "
            "The [subject records](heldout_summary.json) include swaps, permutations, screening and home regrets."
        ),
        "",
        "| Regime | Schedule | Layout | Target MSE | Gap | Synthesis ms | MFLOPs | Graph us | Merged us | Drift | Pass rate |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in result["cells"] + result["cost_controls"]:
        drift = (
            "n/a | n/a"
            if c["regime"] == "A"
            else f"{c['heldout_collateral_drift_mse']:.6f} | {c['collateral_pass_rate']:.1%}"
        )
        lines.append(
            f"| {c['regime']} | {c['schedule']} | {c['chunking']} | {c['heldout_target_mse']:.7f} | "
            f"{c['target_minus_probe_mse']:+.7f} | {c['synthesis_ms']:.3f} | {c['flops'] / 1e6:.3f} | "
            f"{c['inference_us']:.2f} | {c['merged_inference_us']:.2f} | {drift} |"
        )
    return "\n".join(lines) + "\n"


def preflight(pin: str, ref: str) -> tuple[Record, Tensor, Panels, Record]:
    ref = authorization(ref)
    if pin != FREEZE:
        raise ValueError("Wrong freeze")
    torch.set_num_threads(1)
    torch.manual_seed(CFG["seed"])
    torch.use_deterministic_algorithms(True)
    manifest = protocol.verify(FREEZE)
    if gpu_processes() or torch.cuda.device_count() != 1:
        raise RuntimeError("A dedicated idle GPU is required")
    digest = check_binding(manifest)
    basis, dev, parity = reload_validation(manifest)
    torch.zeros(1, device="cuda")
    processes = gpu_processes()
    if len(processes) != 1:
        raise RuntimeError("Expected one CUDA process")
    receipt = {
        "freeze_sha256": pin,
        "binding_sha256": digest,
        "scorer_sha256": protocol.hash_file(Path(__file__)),
        "human_authorization_ref": ref,
        "scientific_referee_clearance": None,
        "runtime": runtime(),
        "gpu_processes": processes,
        "validation_replay": parity,
        "basis_sha256": manifest["basis_sha256"],
        "utc": datetime.now(UTC).isoformat(),
    }
    return manifest, basis, dev, receipt


def score(pin: str, ref: str) -> None:
    manifest, basis, dev, receipt = preflight(pin, ref)
    claim(receipt)
    subjects = cohort(dev["X_screen_and_pretrain"])
    # The frozen evaluation helpers use validation slot names for fresh queries.
    queries = {
        "X_target_val": panel("X_target_test", manifest),
        "X_collateral_val": panel("X_collateral_test", manifest),
    }
    probes = {k: v for k, v in dev.items() if k.startswith("P_")}
    stream = torch.cuda.Stream()  # type: ignore[no-untyped-call]
    costs: dict[tuple[str, str, str], Record] = {}
    rows = []
    for subject in subjects:
        if gpu_processes() != receipt["gpu_processes"]:
            raise RuntimeError("GPU process set changed")
        rows.extend(measure_subject(subject, probes, queries, basis, stream, costs))
    if gpu_processes() != receipt["gpu_processes"]:
        raise RuntimeError("GPU process set changed")
    result = summarize(
        rows, manifest["analysis"]["promotion"]["selected"], CFG["per_regime"]["test"]
    )
    result.update(
        receipt=receipt,
        screens={s.key: s.screens for s in subjects},
        completed_utc=datetime.now(UTC).isoformat(),
    )
    report = markdown(result)
    exclusive(OUTPUT / SUMMARY, encode(result))
    exclusive(OUTPUT / REPORT, report.encode())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--human-authorization-ref", required=True)
    args = parser.parse_args()
    score(args.freeze_sha256, args.human_authorization_ref)


if __name__ == "__main__":
    main()
