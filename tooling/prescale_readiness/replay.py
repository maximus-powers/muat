"""CPU replay of frozen observations and evaluation records from a plain tree."""

from __future__ import annotations

import io
import json
import math
import platform
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any, cast

import numpy as np

from . import post_hillclimb_scorecard as cards
from .paths import ALGEBRA, DECODING, PROBE_RELEASE, study_path
from .probe_separation import separation
from .profile_metrics import row_metrics
from .scorecard import A1, B1, wave0

Record = dict[str, Any]

PROBES = Path(B1).parents[1]
FIXTURES = PROBES / "fixtures"
TOOL = Path("tooling/prescale_readiness")
FIXTURE_SHA = "c7746a4fefaa7fe5ef56d5d86ef36d076c8ccf38f20d94f5938d098dadf317b4"
COHORTS = ("full", "parent_deduplicated")
TOL = 1e-10


def historical_name(stem: str, version: int = 2) -> str:
    """Original path component in the checksum lists, before the domain split."""
    return f"{stem}_v{version}"


COLLATERAL = historical_name("multiblock_collateral_hillclimb")
PROBE_FIT = historical_name("probe_hillclimb")
JOINT = Path(cards.JOINT).name
SCRATCH_FIT = historical_name("from_scratch_hillclimb")
LORA_FIT = historical_name("transformer_lora_hillclimb")
REPORT_NAMES = {
    PROBE_FIT: "probe_readout_selection",
    JOINT: "probe_joint_readout",
    SCRATCH_FIT: "scratch_decoder_selection",
    LORA_FIT: "transformer_lora_selection",
    COLLATERAL: "multiblock_collateral_selection",
    historical_name("sha256sums").upper(): "selection_checksums",
}


def report_name(path: str) -> str:
    """Use descriptive result keys while authenticating the original receipt paths."""
    return "/".join(REPORT_NAMES.get(part, part) for part in path.split("/"))


def read(path: Path) -> Record:
    return cast(Record, json.loads(path.read_bytes()))


def check(actual: Any, expected: Any, label: str) -> None:
    """Absolute tolerance only. Never accept NaN or omit a key silently."""
    if (
        isinstance(expected, dict)
        and isinstance(actual, dict)
        and actual.keys() == expected.keys()
    ):
        for key in expected:
            check(actual[key], expected[key], f"{label}.{key}")
        return
    if (
        isinstance(expected, (list, tuple))
        and isinstance(actual, (list, tuple))
        and len(expected) == len(actual)
    ):
        for i, value in enumerate(expected):
            check(actual[i], value, f"{label}[{i}]")
        return
    if isinstance(actual, np.generic):
        actual = actual.item()
    if isinstance(expected, float):
        if (
            isinstance(actual, float)
            and math.isfinite(actual)
            and abs(expected - actual) <= TOL
        ):
            return
    elif type(actual) is type(expected) and actual == expected:
        return
    raise ValueError(
        f"Mismatch at {label}: {str(actual)[:120]} vs {str(expected)[:120]}"
    )


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def canonical(data: Record) -> str:
    return sha256(
        (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()
    ).hexdigest()


def entries(path: Path) -> Iterator[tuple[str, str]]:
    for line in path.read_text().splitlines():
        pin, name = line.split(maxsplit=1)
        yield pin, name


def verify_files(root: Path) -> Record:
    folder = root / FIXTURES
    check(digest(folder / "SHA256SUMS"), FIXTURE_SHA, "fixture manifest")
    for pin, name in entries(folder / "SHA256SUMS"):
        check(digest(folder / name), pin, name)
    index = read(folder / "study_checksums.json")
    counts = {}
    with np.load(folder / "historical_pins.npz", allow_pickle=False) as history:
        for manifest, pin in index["manifests"].items():
            if isinstance(pin, dict):
                for name, expected in pin.items():
                    check(digest(root / study_path(name)), expected, name)
                counts[manifest] = len(pin)
                continue
            path = root / study_path(manifest)
            check(digest(path), pin, manifest)
            count = 0
            for expected, name in entries(path):
                file = (
                    root / study_path(name)
                    if name.startswith(("02_", "03_", "04_", "tooling/"))
                    else path.parent / name
                )
                if expected in history:
                    check(
                        sha256(history[expected].tobytes()).hexdigest(), expected, name
                    )
                    expected = index["current"][name]
                check(digest(file), expected, name)
                count += 1
            counts[manifest] = count
        return {
            "verified_entries": {report_name(k): v for k, v in counts.items()},
            "historical_versions": len(history.files),
            "fixture_manifest_sha256": FIXTURE_SHA,
        }


@contextmanager
def study_imports(*folders: Path) -> Iterator[None]:
    """Isolate the original stand-alone scripts and their unqualified imports."""
    old_path, old_flag = sys.path.copy(), sys.dont_write_bytecode
    names = {p.stem for folder in folders for p in folder.glob("*.py")}
    names.update(
        (
            "behavioral_fingerprinting",
            "behavioral_algebra",
            "weight_decoding",
            "weight_editing",
            "behavioral_refinement",
        )
    )

    def local(name: str) -> bool:
        return name.partition(".")[0] in names

    saved = {k: v for k, v in sys.modules.copy().items() if local(k)}
    try:
        for key in saved:
            del sys.modules[key]
        sys.path[:0] = [str(p) for p in folders]
        sys.dont_write_bytecode = True
        yield
    finally:
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_flag
        for key in list(sys.modules):
            if local(key):
                del sys.modules[key]
        sys.modules.update(saved)


def profile(y: np.ndarray, pred: np.ndarray, *, std_tol: float = 1e-12) -> Record:
    rows = row_metrics(y, pred, std_tol)
    if rows.row_cosine is not None:
        check(
            rows.row_standardized_r2,
            2 * rows.row_cosine - 1,
            "standardized profile identity",
        )
    return {
        "unstandardized_within_row_r2": rows.within_row_centered_r2,
        "standardized_zscore_r2": rows.row_standardized_r2,
        "row_cosine": rows.row_cosine,
        "valid_target_rows": rows.valid_target_rows,
        "directional_valid_rows": rows.directional_valid_rows,
    }


def responses(
    folder: Path, protocol: Record
) -> tuple[dict[int, Record], np.ndarray, Record]:
    panel = folder / "probe_saturation/panel.json"
    check(digest(panel), protocol["panel_sha256"], "panel")
    records = read(panel)
    bank = folder / "fixtures/b1_prompt_bank.json"
    check(digest(bank), records["prompt_bank_sha256"], "prompt bank")
    with np.load(
        folder / "fixtures/b1_responses_and_panel.npz", allow_pickle=False
    ) as data:
        raw = data["complete"].tobytes()
        check(
            sha256(raw).hexdigest(), protocol["responses_sha256"], "response manifest"
        )
        receipts = {
            f"{r['index']:03d}.json": r["receipt_sha256"] for r in records["records"]
        }
        check(receipts, json.loads(raw)["receipts"], "response receipts")
        rows = {r["index"]: r for r in records["records"] if r["status"] == "accepted"}
        check(data["indices"].tolist(), list(rows), "panel order")
        values = data["byte_nll"]
        check(values.shape, (200, 768, 4), "response shape")
        check(values.dtype, np.dtype("float32"), "response dtype")
        for row, loss in zip(rows.values(), values, strict=True):
            stream = io.BytesIO()
            np.savez(stream, byte_nll=loss)
            check(
                sha256(stream.getvalue()).hexdigest(),
                row["response_sha256"],
                "response archive",
            )
    return rows, values.astype(float), read(bank)


def multichannel(
    folder: Path, rows: dict[int, Record], protocol: Record
) -> tuple[dict[int, Record], dict[int, Record]]:
    index = read(folder / "multichannel_200_manifest.json")
    complete = index["complete"]
    check(canonical(complete), protocol["complete_sha256"], "multichannel completion")
    check(index["complete_sha256"], protocol["complete_sha256"], "completion pin")
    with np.load(folder / "multichannel_200_bundle.npz", allow_pickle=False) as data:
        arrays = dict(data)
    receipts, legacy = (
        json.loads(arrays.pop(k).tobytes()) for k in ("receipts", "legacy")
    )
    check(
        {k: canonical(v) for k, v in receipts.items()},
        complete["receipts"],
        "channel receipts",
    )
    check(
        {k: canonical(v) for k, v in legacy.items()},
        complete["legacy_eligibility"],
        "legacy eligibility",
    )
    check(
        {k.replace(".json", ".npz"): v["npz_sha256"] for k, v in receipts.items()},
        index["archive_sha256"],
        "archive map",
    )
    x, y = np.triu_indices(64)
    for key in ("last_gram", "mean_gram"):
        upper = arrays[key].transpose(1, 2, 3, 0).copy().view("<f4")[..., 0]
        full = np.empty((200, 4, 64, 64), dtype="<f4")
        full[:, :, x, y] = full[:, :, y, x] = upper
        arrays[key] = full
    records, meta = {}, {}
    for j, (i, row) in enumerate(rows.items()):
        name = f"{i:03d}.json"
        split = "dev" if row["model_type"] in protocol["development"] else "reserved"
        check(
            index["rows"][j],
            [i, row["model_type"], row["parent_lineage_id"], split],
            "channel order",
        )
        receipt = receipts[name]
        for key in (
            "index",
            "entry_sha256",
            "weights_sha256",
            "revision_sha",
            "repo_id",
        ):
            check(receipt["identity"][key], row[key], key)
        meta[i] = legacy[name] if i < 30 else receipt["eligibility"]
        records[i] = {k: v[j] for k, v in arrays.items()}
        for key in ("observation", "target", "relational", "greedy", "fixed", "replay"):
            flag = key + "_valid"
            check(records[i][flag].tolist(), meta[i][flag], flag)
        # Reconstruct the original member order, scalar identity and ZIP bytes.
        original: Record = dict(
            records[i],
            identity=np.array(json.dumps(receipt["identity"], sort_keys=True)),
        )
        keys = index["archive_keys"]["1" if i < 30 else "2"]
        stream = io.BytesIO()
        np.savez_compressed(stream, **{k: original[k] for k in keys})
        check(sha256(stream.getvalue()).hexdigest(), receipt["npz_sha256"], name)
    return records, meta


def saturation(
    rows: dict[int, Record], loss: np.ndarray, bank: Record, summary: Record
) -> Record:
    analyze = import_module("analyze")
    sat = import_module("behavioral_fingerprinting.probe_saturation")

    families = np.array([r["model_type"] for r in rows.values()])
    parents = np.array([r["parent_lineage_id"] for r in rows.values()])
    reps = analyze.first_per_parent(range(len(rows)), parents)
    check(len(reps), 142, "lineages")
    check(len(set(families)), 16, "families")
    obs = sat.contrasts(loss)
    cap = analyze.capability(loss, bank["target"])
    panels = bank["observation_orders"]
    result = {}
    for key, indices in zip(
        (*COHORTS, "all_parents"),
        (range(200), analyze.stratify(reps, families, analyze.SEED)[:120], reps),
        strict=True,
    ):
        ref = summary.get(key)
        orders = [
            analyze.stratify(indices, families, analyze.SEED + i) for i in range(5)
        ]
        if ref:
            check(orders, ref["orders"], key)
        order = orders[0]
        scores = []
        grid = []
        for n in ref["ns"] if ref else [len(order)]:
            for k in analyze.KS:
                entropies, ranks = [], []
                for ids in orders:
                    for panel in panels:
                        design = obs[ids[:n]][:, panel[:k]].reshape(n, -1)
                        s = np.linalg.svd(sat.centered(design), compute_uv=False)
                        p = s[s > 0] ** 2
                        p /= p.sum()
                        entropies.append(-p @ np.log(p))
                        ranks.append(
                            np.count_nonzero(
                                s > max(design.shape) * np.finfo(float).eps * s[0]
                            )
                        )
                point = {
                    "n": n,
                    "k": k,
                    "entropy_rank_geometric_mean": float(np.exp(np.mean(entropies))),
                    "mean_numerical_rank": float(np.mean(ranks)),
                }
                if ref:
                    original = next(
                        r for r in ref["grid"] if (r["n"], r["k"]) == (n, k)
                    )
                    check(point, {k: original[k] for k in point}, key)
                grid.append(point)
        for panel in panels:
            scores.append(
                [
                    float(
                        sat.grouped_r2(
                            obs[order][:, panel[:k]].reshape(len(order), -1),
                            cap[order],
                            families[order],
                            parents[order],
                        )[0]
                    )
                    for k in analyze.KS
                ]
            )
        cv = np.mean(scores, 0).tolist()
        if ref:
            check(scores, ref["cv"]["by_order"], key)
            check(cv, ref["cv"]["grouped_r2"], key)
        result[key] = {"n": len(order), "grid": grid, "grouped_r2": cv}
    return result


def nested(
    rows: dict[int, Record],
    bank: Record,
    load: Callable[[list[Record]], np.ndarray],
    first: Record,
) -> Record:
    study: Any = import_module("diagnostic")

    # This module instance is private to study_imports. Supply fixture rows only.
    study.load_rows = load
    result: dict[str, dict[str, float]] = {}
    for key, ref in first["cohorts"].items():
        cohort = study.Cohort([rows[i] for i in ref["allowed_indices"]], bank)
        check(len(set(cohort.families)), 12, "development families")
        result[key] = {}
        for target, expected in ref["targets"].items():
            if not target.startswith("T"):
                continue
            fits = {a: cohort.fit(target, a) for a in study.candidates()}
            fit, selected = study.readout.nested_search(fits, cohort.families)
            check(
                selected[:, 0].tolist(),
                [expected["nested_selected"][f] for f in np.unique(cohort.families)],
                target,
            )
            score = float(fit.scores[0])
            check(score, expected["nested"]["r2"], target)
            result[key][target] = score
    return result


# These are derived design matrices, after all raw input and source checks.
# Linux x86-64 BLAS and libm give different low bits in log and Gram features.
# Bind each alternate representation to its original digest. The prediction,
# score and saved-report checks below still apply at the original tolerance.
LINUX_X86 = sys.platform == "linux" and platform.machine() == "x86_64"
X86_DESIGNS = {
    "74ca21caf44f7a8c592950fd937953c648dcd7ee4f55302dc5ae5883f0fdf5b6": "7a611f9739b5357fd408447823d5ccd9722c12845b5b8afc82b537593232b17d",
    "853601451b2dd37174b9dfe645d920d60769e3a9cf8a86998648ac53eaf92b0c": "b2f1afa7898baa059f82551ba4680ae9382e338344958d35060c9495dfed485a",
    "8f3b668411d64a4ac4ac531caaffb886e7a9ac03e50b0a1420e37e977a91a6dc": "1af7335cbb57559b31a212636ac0633dcf116847e1f27f3e85dffee8682feab8",
    "a9aacc1ef961ce402d618d066f72ecaf3d5b15281665dfd1343a4fa60d4dd29c": "388dc79b7f97ec0f70ccc540ca861c5198726404a3c91a22b428b9f16ba5894a",
    "763b33874a871f7d870afd1c457b00a75623ad0cbd2a38e2c64135dbcaf8408e": "c829544eb20646a774841295b6f423aac9874cbf195556a46e13198d622af628",
    "e1746b0c148a6d151887104fc469aa1c315969df0553fd9902b0322e8b3748f4": "a812d6799830ca1ddb2c0e9ecb1cb472f868a15cf1b6d9b55c35a884127be291",
}


# OpenBLAS on Haswell accumulates the normalized 4096-column Gram
# products in blocks of 256. Scalar fused multiply-add in that order
# reproduces all six off-diagonal entries for both pools in each cohort.
GRAM_256 = {
    "b2f1afa7898baa059f82551ba4680ae9382e338344958d35060c9495dfed485a": "2a850d5d6c48f44ce36a8fdc978efa0a7bc14407d2b961d70bd755d6255447a0",
    "1af7335cbb57559b31a212636ac0633dcf116847e1f27f3e85dffee8682feab8": "82166f23244910d9181551f46495cde4e46c325d4bc9d230f9e1c7279db25b27",
    "c829544eb20646a774841295b6f423aac9874cbf195556a46e13198d622af628": "618d98685ba1000861c3012994b394b34998f2639d1098d028ad4116a0eff36d",
    "a812d6799830ca1ddb2c0e9ecb1cb472f868a15cf1b6d9b55c35a884127be291": "5afbc33b94b4edfce45210ff4856eb5e3aa2f11bc0452274476decdd8b85dd06",
}


class ScalarMath:
    """Use scalar libm before rounding to the study dtype in isolated imports."""

    @staticmethod
    def log(x: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, np.vectorize(math.log, otypes=[x.dtype])(x))

    @staticmethod
    def exp(x: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, np.vectorize(math.exp, otypes=[x.dtype])(x))

    def __getattr__(self, name: str) -> Any:
        return getattr(np, name)


def native_designs(fit: Record, *, gram_256: bool = False) -> Record:
    models = {}
    for arm, model in fit["models"].items():
        original = model["design_sha256"]
        native = X86_DESIGNS.get(original, original)
        models[arm] = dict(
            model, design_sha256=GRAM_256.get(native, native) if gram_256 else native
        )
    return dict(fit, models=models)


def reserved(
    folder: Path,
    data: SimpleNamespace,
    first: Record,
    second: Record,
    records: dict[int, Record],
    meta: dict[int, Record],
) -> tuple[Record, Record]:
    channels: Any = import_module("channels")
    frozen_fit = import_module("frozen_fit")
    verifier = import_module("joint_unseal_verifier")
    joint = import_module("score_reserved_families")
    metrics = import_module("slice_metrics").metrics

    prior = folder / JOINT
    relative = folder / "probe_relative_normalization_v3"
    expected = read(prior / "joint_results.json")["cohorts"]
    freeze = read(relative / "dev_2c_freeze_manifest.json")
    scored = read(relative / "reserved_results.json")["cohorts"]
    for base, pins in (
        (prior, second["protocol"]["analysis"]),
        (relative, freeze["source_sha256"]),
    ):
        for name, pin in pins.items():
            check(digest(base / name), pin, name)
    held = verifier.split(data, first)
    verifier.validate_choices(data, first, second, meta)
    channels.decode = lambda study, proof, i: records[i]
    channels.eligibility = lambda study, proof, i: meta[i]
    if LINUX_X86:
        channels.np = frozen_fit.m.np = ScalarMath()
    panel = channels.load_panel(data, {}, data.orders["full"])
    joint_scores, profiles = {}, {}
    for key in COHORTS:
        frozen = second["cohorts"][key]
        result = joint.cohort(
            data,
            panel,
            first["cohorts"][key],
            frozen,
            held[key],
            first["protocol"]["seed"],
        )
        check(result, expected[key], key)
        joint_scores[key] = {
            k: v["wave2b"]["pooled"]["r2"] for k, v in result["targets"].items()
        }
        dev = frozen["open_support"][channels.PRIMARY]["allowed_indices"]
        test = result["open_support"][channels.PRIMARY]["allowed_indices"]
        check(dev, freeze["splits"][key]["dev"], "eligible development")
        check(test, freeze["splits"][key]["reserved"], "eligible reserved")
        check(test, scored[key]["indices"], "scored rows")
        part = panel.subset(dev + test, ["open_domain", "open_relative"])
        fit = freeze["cohorts"][key]["final_fit"]
        train = np.arange(len(dev))
        try:
            predictions = frozen_fit.predict(
                part, train, native_designs(fit) if LINUX_X86 else fit
            )
        except ValueError as exc:
            if not LINUX_X86 or str(exc) != "Changed design":
                raise
            predictions = frozen_fit.predict(
                part, train, native_designs(fit, gram_256=True)
            )
        truth = part.y["open_relative"]
        mean = truth[: len(dev)].mean(0)
        check(mean.tolist(), fit["training_mean"], "training mean")
        ladder = {}
        for name in frozen_fit.m.ARMS:
            pred = predictions[name]
            original = scored[key]["ladder"][name]
            check(pred.tolist(), original["predictions"], name)
            y = truth[len(dev) :]
            score = metrics(y, pred, mean)
            check(score, {k: original[k] for k in score}, name)
            ladder[name] = {"pooled_r2": score["r2"], **profile(y, pred)}
        check(sorted(ladder), sorted(scored[key]["ladder"]), "relative arms")
        profiles[key] = {
            "development": len(dev),
            "reserved": len(test),
            "indices": test,
            "arms": ladder,
        }
    return joint_scores, profiles


def fingerprinting(root: Path) -> Record:
    folder = root / PROBES
    src = folder.parent / "behavioral-fingerprinting/src"
    first = read(folder / PROBE_FIT / "dev_2a_freeze_manifest.json")
    second = read(folder / JOINT / "dev_2b_freeze_manifest.json")
    rows, loss, bank = responses(folder, first["protocol"])
    records, meta = multichannel(folder / "fixtures", rows, second["protocol"])
    summary = read(root / B1)
    check(
        digest(folder / "probe_saturation/analyze.py"),
        summary["analysis_code_sha256"],
        "saturation analysis",
    )
    check(
        digest(
            root
            / PROBE_RELEASE
            / "src/behavioral_fingerprinting/probe_saturation.py.in"
        ),
        first["protocol"]["sources"]["probe_saturation.py"],
        "saturation library",
    )
    check(
        summary["response_manifest_sha256"],
        first["protocol"]["responses_sha256"],
        "response ledger",
    )
    texts = read(src / "behavioral_fingerprinting/open_texts.json")
    check([len(items) for items in texts.values()], [16] * 8, "open passages")
    orders = {
        key: [list(rows)[i] for i in summary[key]["orders"][0]] for key in COHORTS
    }
    positions = {i: j for j, i in enumerate(rows)}

    def load(group: list[Record]) -> np.ndarray:
        return loss[[positions[row["index"]] for row in group]]

    data = SimpleNamespace(rows=rows, bank=bank, orders=orders, load=load)
    # Keep the three frozen readouts isolated from the installed package.
    with (
        TemporaryDirectory() as tmp,
        study_imports(Path(tmp), *sorted(folder.glob("probe_*"))),
    ):
        package = Path(tmp) / "behavioral_fingerprinting"
        package.mkdir()
        (package / "__init__.py").touch()
        for module in ("probe_saturation", "multichannel_probes", "readout_hillclimb"):
            source = root / PROBE_RELEASE / "src" / package.name / f"{module}.py.in"
            (package / f"{module}.py").write_bytes(source.read_bytes())
        for resource in ("open_texts.json", "rosetta_probes.py"):
            (package / resource).write_bytes(
                (src / package.name / resource).read_bytes()
            )
        joint, relative = reserved(folder, data, first, second, records, meta)
        ranks = saturation(rows, loss, bank, summary)
        development = nested(rows, bank, load, first)
    return {
        "response_sha256": first["protocol"]["responses_sha256"],
        "prompt_bank_sha256": digest(folder / "fixtures/b1_prompt_bank.json"),
        "complete_2b_sha256": second["protocol"]["complete_sha256"],
        "open_texts": {
            "math": [k for k in texts if k != "programming"],
            "programming": ["programming"],
            "observations_per_domain": 12,
            "evaluation_per_domain": 4,
            "observations": 96,
            "evaluation": 32,
        },
        "probe_saturation": ranks,
        REPORT_NAMES[PROBE_FIT]: development,
        REPORT_NAMES[JOINT]: joint,
        "probe_relative_normalization_v3": relative,
    }


def scratch(root: Path) -> Record:
    folder = (root / study_path(A1)).parent
    follow = folder.with_name(SCRATCH_FIT)
    original = read(root / study_path(A1))
    data = read(follow / "study_summary.json")
    check(
        digest(follow / (historical_name("frozen") + "_manifest.json")),
        data["seal_sha256"],
        "decoder freeze",
    )
    check(original["methods"], data["wave0"], "baseline methods")
    parity = {}
    for device in ("cpu", "mps"):
        record = original["replay"][device]
        tensors = record["tensors"]
        check(len(tensors), 106, "tensor count")
        check(
            record["passed"]
            and all(
                x["passed"]
                and x["byte_equal"]
                and x["finite"]
                and x["max_abs_diff"] == 0
                for x in tensors.values()
            ),
            True,
            "recorded parity",
        )
        parity[device] = len(tensors)
    with study_imports(
        folder,
        root / DECODING / "weight-decoding/src",
        root / PROBES.parent / "behavioral-fingerprinting/src",
        root / ALGEBRA / "behavioral-algebra/src",
    ):
        inference = import_module("inference")

        for report in (original, data):
            check(
                inference.assignment(report["assignment_costs"]),
                report["assignment"],
                "assignments",
            )
        baseline = original["methods"]
        sane = baseline["SANE-ChunkParallel"]

        def tasks(arm: str) -> np.ndarray:
            return np.asarray(baseline[arm]["split1_task_kl"])

        paired = inference.paired(
            tasks("RPG-LayerAutoregressive") - tasks("RPG-RecurrentStateOnly")
        )
        check(paired, original["paired"], "baseline paired")
        for name, method in baseline.items():
            check(float(tasks(name).mean()), method["metrics"]["split1"]["kl"], name)
        results: dict[str, dict[str, dict[str, float]]] = {}
        count = 0
        for name, groups in data["methods"].items():
            results[name] = {}
            for split, panel in groups.items():
                layouts = [
                    v[name]
                    for k, v in data["rows"].items()
                    if k.startswith(split + ".")
                ]
                check(
                    [len(v) for v in layouts],
                    [8] * (3 if split == "split1" else 1),
                    split,
                )
                count += sum(map(len, layouts))
                by_task = {
                    k: np.mean([[v[k] for v in group] for group in layouts], axis=0)
                    for k in layouts[0][0]
                }
                means = {k: float(v.mean()) for k, v in by_task.items()}
                check(means, panel["means"], name)
                check(by_task["kl"].tolist(), panel["task_kl"], name)
                check(
                    by_task["student_accuracy"].tolist(), panel["task_accuracy"], name
                )
                check(
                    sum(v["disagreements"] for group in layouts for v in group),
                    panel["disagreement_count"],
                    name,
                )
                results[name][split] = {k: means[k] for k in ("kl", "student_accuracy")}
                if split == "split1" and name == cards.SKIP:
                    test = inference.paired(by_task["kl"] - tasks("SANE-ChunkParallel"))
                    check(
                        test,
                        data["paired"][name][
                            "split1.task_kl.minus.Wave0-SANE-ChunkParallel"
                        ],
                        name,
                    )
        check(count, 320, "task count")
    return {
        "from_scratch_bakeoff": {
            "assignment": original["assignment"],
            "recorded_byte_equal_tensors": parity,
            "sign_flip_count": round(256 * paired["two_sided_p"]),
            "sign_flips": 256,
            "sane": {
                k: {m: v[m] for m in ("kl", "student_accuracy")}
                for k, v in sane["metrics"].items()
            },
        },
        REPORT_NAMES[SCRATCH_FIT]: {
            "assignment": data["assignment"],
            "task_rows": count,
            "split1_vs_sane": test,
            "methods": results,
        },
    }


def geometry(record: Record) -> Record:
    result = {}
    for probe, row in record["rows"].items():
        panel = np.asarray(row["probe_rms"])
        for n in (16, 20):
            for name, distances in record["targets"].items():
                value = separation(
                    np.asarray(distances)[:n, :n],
                    record["epsilon"],
                    panel=panel[:n, :n],
                    tol=record["tol"],
                )
                check(value.l_min, row[str(n)][name]["l_min"], probe)
                if n == 16 and name == "operator_frobenius":
                    result[probe] = value.l_min
    return result


def lora_panel(data: Record) -> Record:
    """Average replicates within a unit before averaging the four units."""
    groups = data["groups"] if "groups" in data else data["units"]
    metrics = ("byte_nll", "token_accuracy", "exact_accuracy")

    def average(tables: list[Record]) -> Record:
        return {
            name: {k: float(np.mean([r[name][k] for r in tables])) for k in metrics}
            for name in tables[0]
        }

    units = []
    totals: dict[str, int] = {}
    check(len(groups), 4, "paired units")
    for group, ref in groups.items():
        pair = [
            v.get("scores", v.get("overall"))
            for k, v in data["rows"].items()
            if k.split(".")[0] == group
        ]
        check(len(pair), 2, group)
        scores = average(pair)
        check(scores, ref.get("scores", ref.get("overall", ref)), group)
        units.append(scores)
        for name in scores:
            count = 0
            for table in pair:
                r = table[name]
                exact = r["examples"] * r["exact_accuracy"]
                check(exact, float(r.get("exact_count", round(exact))), name)
                count += round(exact)
            if "counts" in ref:
                check(count, ref["counts"][name]["exact_count"], name)
            totals[name] = totals.get(name, 0) + count
    summary = average(units)
    check(
        summary,
        data.get("methods", data.get("scores", data.get("summary"))),
        "adapter summary",
    )
    base = "Base" if "Base" in summary else "BaseModel-ZeroLoRA"
    return {
        k: {
            **v,
            "exact_count": totals[k],
            "byte_nll_minus_base": v["byte_nll"] - summary[base]["byte_nll"],
        }
        for k, v in summary.items()
    }


def decoding(root: Path) -> Record:
    result = scratch(root)
    base = root / study_path(cards.DECODING)
    for version, study in enumerate(
        (
            historical_name("hillclimb"),
            "conic_multitoken_v3",
            "secant_kl_v4",
            "scale_gate_410m_v5",
        ),
        2,
    ):
        folder = base / ("transformer_lora_" + study)
        source = folder / "results" if version >= 4 else folder
        panels = {}
        if version == 5:
            panels["compositional"] = lora_panel(read(source / "results_5b.json"))
            panels["l_min"] = geometry(read(source / "dev_5b_separation.json"))
        else:
            suffix = "" if version == 2 else f"_v{version}"
            for key in ("part1", "compositional"):
                panels[key] = lora_panel(read(source / f"{key}{suffix}_results.json"))
            if version == 3:
                panels["l_min"] = {
                    k: geometry(v)
                    for k, v in read(source / "probe_separation_lmin.json").items()
                }
        result[report_name(folder.name)] = panels
    return result


def ppl(row: Record) -> float:
    check(len(row["tokens"]), 64, "anchor windows")
    check(len(row["nll"]), 64, "anchor losses")
    return math.exp(sum(row["nll"]) / sum(row["tokens"]))


def edit_metrics(row: Record, misses: list[bool]) -> Record:
    if "labels" in row:
        labels = np.asarray(row["labels"])
        check((row["base_top1"] != labels).tolist(), misses, "base misses")
        check(
            ((row["full_top1"] == labels) & misses).tolist(),
            row["flips"],
            "edited hits",
        )
        hit = np.asarray(row["para_top1"]).reshape(-1, 2) == labels[:, None]
        base = np.asarray(row["para_base"]).reshape(-1, 2) == labels[:, None]
        check((hit & ~base).mean(1).tolist(), row["paraphrase"], "paraphrase flips")
        if "hit_counts" in row:
            check(hit.sum(1).tolist(), row["hit_counts"], "paired hits")
    flags = [
        miss and flip and not omit
        for miss, flip, omit in zip(
            misses, row["flips"], row["omitted_hits"], strict=True
        )
    ]
    check(flags, row["causal"], "strict LOEO")
    anchor = ppl(row)
    if "anchor_ppl" in row:
        check(anchor, row["anchor_ppl"], "anchor PPL")
    return {"strict_loeo": sum(flags), "anchor_ppl": anchor}


def multiblock(folder: Path) -> Record:
    scoring: Any = import_module("scoring")

    if LINUX_X86:
        scoring.np = ScalarMath()
    settings = read(next(folder.glob("frozen_track*manifest.json")))["settings"]
    result = {}
    for model in ("pythia-70m", "SmolLM2-135M"):
        edits = read(folder / (model + ".json"))["edits"]
        for n in (8, 16, 32):
            group = {r["arm"]: r for r in edits if r["size"] == n}
            scores = {}
            for name, row in group.items():
                items = row["items"]
                scores[name] = edit_metrics(items, row["base_misses"])
                refs = (
                    row["paired"]
                    if "paired" in row
                    else {"Origin-Unedited": row["summary"]}
                )
                for other, expected in refs.items():
                    report = scoring.summarize(
                        items,
                        group[other]["items"],
                        settings["bootstrap_draws"],
                        settings["seed"] + n,
                    )
                    check(report, expected, name)
                    if other == "Origin-Unedited":
                        scores[name]["loeo_difference_ci"] = report["causal"][
                            "difference_ci"
                        ]
            result[f"{model}_{n}"] = scores
    return result


def routed(folder: Path, prior: Path) -> Record:
    inference = import_module("inference")
    stats_v3 = import_module("stats_v3")

    result = {}
    for path in sorted((folder / "results").glob("eval_*_[0-9]*.json")):
        data = read(path)
        arms, n = data["arms"], data["size"]
        base = ppl(data["base_loss"])
        scores = {}
        for name, row in arms.items():
            misses = (
                row["base_misses"]
                if "base_misses" in row
                else arms["early_opt"]["base_misses"]
            )
            check(len(misses), n, "subjects")
            scores[name] = edit_metrics(row, misses)
        if "within_scale" in data:
            pair = inference.compare(arms["early"], arms["late"])
            check(pair, data["within_scale"], "within scale")
            model = "pythia-70m" if "pythia" in data["repo"] else "SmolLM2-135M"
            small = read(prior / "results" / f"eval_{model}_{n}.json")
            for name, row in arms.items():
                reference = small["arms"][name + "_opt"]
                check(
                    inference.compare(row, reference),
                    data["cross_scale"][name],
                    "cross scale",
                )
                check(
                    inference.scorecard(row, base, n),
                    data["scorecards"]["large"][name],
                    name,
                )
                check(
                    inference.scorecard(reference, ppl(small["base_loss"]), n),
                    data["scorecards"]["small"][name],
                    name,
                )
            interval = pair["paired_bootstrap"]["strict_loeo"]["ci95"]
        else:
            hits = data["base_hit_counts"]
            if "early_opt" in data:
                old = read(prior / "results" / path.name)["arms"]["early_opt"]
                check(old, data["early_opt"], "historical pairing")

                def compare(
                    left: Record, right: Record, hits: list[int] = hits, n: int = n
                ) -> Record:
                    return cast(
                        Record,
                        stats_v3.compare([left, right], [1, -1], hits, seed=119 + n),
                    )

                tests = {
                    k + "_minus_4c_early_opt": compare(v, old) for k, v in arms.items()
                }
                pair = compare(arms["SuffixDiverse-6Frame"], arms["PrefixOnly-1Frame"])
                tests["diverse_minus_prefix"] = pair
            else:
                tests = stats_v3.contrasts(arms, n, hits)
                pair = tests["route_bounded"]
            check(tests, data["contrasts"], path.name)
            interval = pair["causal"]["ci95"]
        result[path.stem] = {
            "base_ppl": base,
            "arms": scores,
            "mcnemar": pair["mcnemar"],
            "loeo_difference_ci": interval,
        }
    check(len(result), 9 if folder.name.endswith("v5") else 6, folder.name)
    return result


def editing(root: Path) -> Record:
    folder = root / study_path(cards.EDITING)
    old = folder / "multiblock_editing_and_merging"
    prior = folder / "causal_subject_routing_v3"
    scale = folder / "scale_gate_paraphrase_v5"
    with study_imports(old, prior, scale):
        result = {
            report_name(path.name): multiblock(path)
            for path in (old, folder / COLLATERAL)
        }
        for path in (prior, folder / "relation_frame_paraphrase_v4", scale):
            result[path.name] = routed(path, prior)
    return result


class TreeReceipts(cards.Receipts):
    """Read each committed input from the supplied tree without Git history."""

    def __init__(self, root: Path):
        self.root = root
        self.inputs = {}

    def read(self, path: str, expected: str | None = None) -> Record:
        raw = (self.root / study_path(path)).read_bytes()
        self.inputs[path] = sha256(raw).hexdigest()
        if expected:
            check(self.inputs[path], expected, path)
        return cast(Record, json.loads(raw))


def scorecards(root: Path) -> Record:
    source = TreeReceipts(root)
    baseline = source.read(
        cards.BASELINE,
        "24ac352a5ddc0e04a94b1257ed0de644fc31f660b3d0bd2e3c4188ecbbed177b",
    )
    check(wave0(root), baseline, "baseline scorecard")
    report = {
        "cifar100": cards.cifar100(source, baseline),
        "lora": cards.lora(source),
        "editing": cards.editing(source),
        "lora_scale_gate": cards.lora_scale_gate(source),
        "paraphrase_scale_gate": cards.paraphrase_scale_gate(source),
        "fingerprinting": cards.fingerprinting(source, baseline),
        "inputs": source.inputs.copy(),
    }
    path = str(TOOL / "overnight_hillclimb_scorecard.json")
    check(
        report,
        source.read(
            path, "c80879725931a680f5d67f5d0fd12c061c53b7973d2e8004c7d914d97bf7ab93"
        ),
        path,
    )
    return {k: source.inputs[k] for k in (cards.BASELINE, path)}


def check_fidelity_arms(dec: Record) -> None:
    """Recompute the eight-subject means for all six decoding comparisons."""
    cross = "CrossDomainProbeControl"
    names = (
        "Base",
        "MeanAdapter",
        "SameDomainSiblingProbeControl",
        "ClosedFormProbeRidge",
        "ProbeKLRefined",
        cross,
    )
    domains = ("JSON", "SQL", "Python", "Science")
    metrics = (
        "forward_kl",
        "reverse_kl",
        "js_divergence",
        "target_token_nll",
        "candidate_token_nll",
        "top1_agreement",
        "top5_agreement",
        "top1_in_target_top5",
        "mean_cosine",
        "mean_cka",
        "mean_relative_l2",
        "mean_token_relative_l2",
        "layer_cosine",
        "depth_cka",
        "layer_relative_l2",
        "layer_token_relative_l2",
    )

    def arms(panel: Record, label: str) -> Record:
        # The archived summary stores the cross-domain comparison separately.
        if cross not in panel:
            raise ValueError(f"Missing {cross} in {label}")
        check(sorted([*panel["arms"], cross]), sorted(names), f"fidelity arms {label}")
        return {**panel["arms"], cross: panel[cross]}

    pooled = arms(dec, "pooled")
    check(sorted(dec["domains"]), sorted(domains), "fidelity domains")
    panels = []
    for i, domain in enumerate(domains):
        panel = arms(dec["domains"][domain], domain)
        check(
            panel[cross]["probe_domain"],
            domains[(i + 1) % len(domains)],
            f"{domain} {cross}",
        )
        for name, pair in panel.items():
            check(len(pair["subjects"]), 2, f"{domain} {name} subjects")
        panels.append(panel)

    for name, arm in pooled.items():
        if name != cross:
            for key in ("disagreement_count", "total_tokens"):
                check(
                    sum(panel[name]["swap"][key] for panel in panels),
                    arm["swap"][key],
                    f"{name}.{key}",
                )
        subjects = [row for panel in panels for row in panel[name]["subjects"]]
        for row in subjects:
            check(
                sorted(row),
                sorted((*metrics, "total_tokens")),
                f"{name} subject metrics",
            )
        means = {
            key: np.mean([row[key] for row in subjects], axis=0).tolist()
            for key in metrics
        }
        check(means, {k: v for k, v in arm.items() if k != "swap"}, name)


def fidelity(root: Path, required: bool) -> Record:
    path = root / TOOL / "consistent_fidelity_summary.json"
    if not path.is_file():
        if required:
            raise ValueError("Missing required fidelity benchmark")
        return {"present": False}
    data = read(path)
    models = read(
        root / study_path(cards.EDITING) / COLLATERAL / "frozen_track4b_manifest.json"
    )["models"]
    check(
        data["revisions"],
        {k: v["revision"] for k, v in models.items()},
        "fidelity revisions",
    )
    check(
        data["sha256"],
        {k: v["sha256"] for k, v in models.items()},
        "fidelity model identities",
    )
    check(sorted(data["editing"]), sorted(models), "fidelity models")
    for model, arms in data["editing"].items():
        check(len(arms), 2, model)
        for name, row in arms.items():
            check(row["anchor_passages"], 64, name)
            check(len(row["causal"]), 32, name)
            check(sum(row["causal"]), row["strict_loeo"], name)
            check(sum(row["flips"]), row["exact_flips"], name)
            check(math.exp(row["candidate_token_nll"]), row["anchor_ppl"], name)
            check(math.exp(row["target_token_nll"]), row["base_ppl"], name)
            check(
                float(np.mean(row["target_logp_shifts"])),
                row["mean_target_logp_shift"],
                name,
            )
    if "decoding" in data:
        dec = data["decoding"]
        check(
            [dec[k] for k in ("bank_size", "validation_size", "test_size")],
            [12, 4, 8],
            "teacher splits",
        )
        check(
            dec["selection"],
            min(dec["grid"], key=lambda r: r["validation_kl"]),
            "fidelity selection",
        )
        check(
            [s["role"] for s in dec["strong"]["teachers"]],
            ["bank"] * 12 + ["validation"] * 4 + ["test"] * 8,
            "teacher order",
        )
        for group, start, gate in (
            ("weak", 0, "gate"),
            ("strong", 0, "gate"),
            ("strong", 16, "test_gate"),
        ):
            teacher = dec[group]
            base = np.asarray(teacher["base_losses"][start:])
            fitted = np.asarray(teacher["teacher_losses"][start:])
            passed = (fitted <= base - 0.15) & (fitted <= base - 0.10 * base)
            check(bool(passed.all()), teacher[gate]["passed"], group)
            check(float(passed.mean()), teacher[gate]["fraction_passing"], group)
            check((base - fitted).tolist(), teacher[gate]["absolute_gains"], group)
        check_fidelity_arms(dec)
    else:
        raise ValueError("Missing fidelity decoding results")
    return {
        "present": True,
        "sha256": digest(path),
        "decoding": True,
        "verification": "Summary SHA-256 and aggregate invariants",
        "sequence_bootstrap_ci95": "Recorded by the benchmark. Aggregate JSON lacks sequence resamples.",
    }


REQUIRED_STUDIES = (
    "planted_resolution_tree",
    "query_pool_decoupling",
    "specialist_pareto_and_secant",
    "schedule_and_chunking_matrix",
    "recurrent_parameter_generation",
    "cross_family_llm_synthesis",
)
REQUIRED_HISTORICAL_ENTRIES = 269
REFINEMENT = DECODING / "C_controlled_small_experiments"
SPECIALIST = ALGEBRA / REFINEMENT.name / "specialist_pareto_and_secant"
PACKAGE_PREFIX = "behavioral-refinement/src/behavioral_refinement/"
# Module SHA-256 digests at f42904902f40d844dee7ba24aea0c62df4565468.
PACKAGE_RELEASES = {
    "0.1.1": {
        "__init__.py": "672861e2566d48b932c1f9d29757a21a6a7a8e0bceb162496b0d8228603157e1",
        "atoms.py": "a9a2d06d9b76c0bdffd3517473e73523e3fc522b10c2202a811796312b11e39c",
        "beam_search.py": "024fbee2143b7668efe7def352fc5f593f23cbed4ca4b8d3976d521509c60c27",
        "diagnostics.py": "6f6c948966e2281d265b4e8aebeebff5046b81a8067ef18bcb42ba10ea9646c6",
        "refiner.py": "4541f674ef71b19b043f80c6cb752407189dfbeb1964d86860a752d840829d51",
        "stability.py": "4f8d8d88183cc6253f2634b24262a31459022da4f14fce99385dca1988287445",
        "stream.py": "1bdbc7d321ca3e45bb0c1474ffd64c74ee1cc6f2f3d476bf97223d935e08a577",
        "targets.py": "8b237238c7c1afb5ff190f97a0ce6b3f4b76bf8ce69388fef0870e98fd24204c",
        "types.py": "a292be3a4fba310cc6d7f3ee9ece51f2ca66aafcfaa470e2cc628eeaff113325",
    },
    # Final release before the targets and decoders became separate packages.
    "0.2.0": {
        "__init__.py": "5cfb441d4d614b548678cd876dba903c5a5ce908684cca3466a6e63085dd412a",
        "atoms.py": "a9a2d06d9b76c0bdffd3517473e73523e3fc522b10c2202a811796312b11e39c",
        "beam_search.py": "024fbee2143b7668efe7def352fc5f593f23cbed4ca4b8d3976d521509c60c27",
        "diagnostics.py": "a209a6042d1d92381aede192f0b6d0f671c00f25d6cc2a1e5f04666de10d6d6b",
        "refiner.py": "4541f674ef71b19b043f80c6cb752407189dfbeb1964d86860a752d840829d51",
        "ridge_refiner.py": "684ac3e064152e96891341c075496b31491f07f6dc2e94186ea1599e67d65686",
        "stability.py": "4f8d8d88183cc6253f2634b24262a31459022da4f14fce99385dca1988287445",
        "stream.py": "1bdbc7d321ca3e45bb0c1474ffd64c74ee1cc6f2f3d476bf97223d935e08a577",
        "targets.py": "a71abf4199fc6b09663b144e3eb6d3d738563542b6da1026094958b96e8c0d83",
        "types.py": "a292be3a4fba310cc6d7f3ee9ece51f2ca66aafcfaa470e2cc628eeaff113325",
    },
}
FREEZES = {
    "planted_resolution_tree": (
        "ff0d6c73a46ba49ac39fd06f554ebf3f975c2fbe8a723ddc77b938501e995fa8",
        "manifest_sha256",
        "manifest_sha256",
        "started_utc",
    ),
    "query_pool_decoupling": (
        "6fe541583e91528ad3697ab9007caa186a2204a947946e21b69b0d716ddcb7a0",
        "approved_sha256",
        "freeze",
        "started",
    ),
    "specialist_pareto_and_secant": (
        "f358dd6982566a0ed681bdc9c9e8cc6a4d9b5fba2c639871352ab337a5780d42",
        "freeze_sha256",
        "freeze_sha256",
        "utc",
    ),
}


def refinement_modules(frozen: Record) -> dict[str, str]:
    """Resolve a single recorded release, even in an uninstalled archive."""
    versions = {
        section["package"].removeprefix("behavioral-refinement==")
        for key in ("config", "environment", "protocol")
        if "package" in (section := frozen.get(key, {}))
    }
    if len(versions) != 1:
        raise ValueError("Missing or inconsistent refinement package version")
    version = versions.pop()
    if version not in PACKAGE_RELEASES:
        raise ValueError(f"Unknown refinement package version {version}")
    return PACKAGE_RELEASES[version]


def refinement_records(folder: Path) -> tuple[Record, Record]:
    from datetime import datetime, timedelta

    pin, start_key, result_key, time_key = FREEZES[folder.name]
    listed = set()
    for expected, name in entries(folder / "SHA256SUMS"):
        path = folder / name
        if not path.resolve().is_relative_to(folder.resolve()) or path in listed:
            raise ValueError(f"Invalid checksum entry {name}")
        check(digest(path), expected, name)
        listed.add(path)
    results = folder / "results"
    manifest = results / "dev_freeze_manifest.json"
    receipt = results / "unseal_start_receipt.json"
    summary = results / "heldout_summary.json"
    sidecar = manifest.with_suffix(".sha256")
    if not {manifest, sidecar, receipt, summary} <= listed:
        raise ValueError(f"Incomplete checksum list for {folder.name}")
    check(digest(manifest), pin, "freeze")
    check(sidecar.read_text().split()[0], pin, "freeze sidecar")
    start, held = read(receipt), read(summary)
    check(start[start_key], pin, "start receipt")
    check(datetime.fromisoformat(start[time_key]).utcoffset(), timedelta(0), "UTC")
    check(held[result_key], pin, "held-out binding")
    frozen = read(manifest)
    modules = refinement_modules(frozen)
    sources = {p.name: digest(p) for p in folder.glob("*.py")}
    config = "configs/study_config.json"
    if "code" in frozen:
        check(
            {"package": modules, "study": sources, "config": digest(folder / config)},
            frozen["code"],
            "code",
        )
    else:
        sources[config] = digest(folder / config)
        if "sources" in frozen:
            check(sources, frozen["sources"], "study sources")
            check(
                sha256("".join(modules.values()).encode()).hexdigest(),
                frozen["environment"]["package_hash"],
                "package",
            )
        else:
            sources.update(
                {"behavioral_refinement/" + k: v for k, v in modules.items()}
            )
            check(sources, frozen["source_sha256"], "source hashes")
    return frozen, held


def planted_interaction(frozen: Record, held: Record) -> Record:
    import torch

    check(held["teacher_ids"], frozen["teacher_ids"]["test"], "teacher order")
    rows = held["conditioning"]
    check(rows["depths"], [1, 2, 4, 8, 12, 16, 24], "depths")

    def loss(arm: str) -> torch.Tensor:
        values = torch.tensor(rows["mse"][arm]["teacher_values"], dtype=torch.float32)
        check(tuple(values.shape), (32, 7), arm)
        return values

    paired = (
        loss("dual_state")
        - loss("weight_only")
        - loss("residual_only")
        + loss("open_loop")
    )
    check(paired.tolist(), rows["interaction"]["teacher_values"], "interaction")
    mean = paired[:, :4].mean(1)
    check(mean.tolist(), rows["primary"]["teacher_values"], "teacher contrasts")
    cfg = frozen["config"]["bootstrap"]
    draws = torch.randint(
        32, (cfg["draws"], 32), generator=torch.Generator().manual_seed(cfg["seed"])
    )
    # Accumulate in double to avoid CPU-dependent float32 reduction order.
    # The frozen scorer interpolates quantiles on float32 sample means.
    samples = mean[draws].double().mean(1).float()
    q = torch.tensor(cfg["quantiles"], dtype=torch.float32)
    bounds = torch.quantile(samples.double(), q.double()).float().tolist()
    check(bounds, rows["primary"]["ci95"], "teacher interval")
    interaction = float(mean.double().mean().float())
    check(interaction, rows["primary"]["mean"], "interaction mean")
    swaps = {}

    def balanced(arm: Record, suffix: str) -> float:
        return (
            sum(float(arm["branches"][s + suffix]["mse"]) for s in ("plus", "minus"))
            / 2
        )

    for name, arm in held["witness"]["arms"].items():
        check(balanced(arm, ""), arm["mean_mse"], name)
        check(balanced(arm, "_swap"), arm["swap_mean_mse"], name)
        swaps[name] = balanced(arm, "_swap") - balanced(arm, "")
    return {
        "interaction": interaction,
        "ci95": bounds,
        "swap_minus_intact": swaps,
    }


def query_contrasts(frozen: Record, held: Record) -> Record:
    import torch

    report = held["report"]
    check(report["in_task_counts"], [1000] * 8, "task sizes")
    check(
        report["metrics"],
        ["task_accuracy", "task_kl", "task_agreement", "all_kl", "all_agreement"],
        "metric order",
    )
    grid = report["part_a"]
    check(sorted(grid), sorted(frozen["cells"]), "query cells")
    for group in (grid, report["part_b"]):
        for cell, arms in group.items():
            for name, row in arms.items():
                if group is report["part_b"] and name == "order":
                    continue
                values = np.asarray(row["tasks"], dtype=float)
                check(values.shape, (8, 5), name)
                check(values.mean(0).tolist(), row["macro"], f"{cell}.{name}")
    selected = grid["panel1024_fit256"]["dual_4"]
    check(held["validation_selected"], selected, "validation selection")

    def kl(suffix: str) -> np.ndarray:
        return np.asarray(grid["panel256_fit256" + suffix]["dual_8"]["tasks"])[:, 3]

    diff = torch.from_numpy(kl("") - kl("_reuse"))
    seed = frozen["protocol"]["seeds"]["bootstrap"]
    draws = torch.randint(8, (10000, 8), generator=torch.Generator().manual_seed(seed))
    interval = torch.quantile(
        diff[draws].mean(1), diff.new_tensor([0.025, 0.975])
    ).tolist()
    primary = {
        "tasks": diff.tolist(),
        "mean": float(diff.mean()),
        "descriptive_interval": interval,
    }
    check(primary, report["primary"], "disjoint minus reuse")
    return {
        "primary": primary,
        "selected_macro": selected["macro"],
        "dual_8_macro": {cell: arms["dual_8"]["macro"] for cell, arms in grid.items()},
    }


def specialist_contrasts(frozen: Record, held: Record) -> Record:
    check(held["C"], frozen["C"], "probe diagnostic")
    for part, key in (("A", "S_test"), ("B", "seeds")):
        check(sorted(map(int, held[part])), frozen["config"][part][key], part)
    cohorts: dict[str, dict[str, Record]] = {}
    for seed, cohort in held["A"].items():
        check(cohort["gates"], [True] * 4, "competence")
        home = np.asarray(cohort["home"], dtype=np.float32)
        cohorts[seed] = {}
        for name, row in cohort["rows"].items():
            loss = np.asarray(row["byte_nll"], dtype=np.float32)
            check(loss.shape, (4,), name)
            regret = loss - home
            check(regret.tolist(), row["regret"], "home regret")
            # Reproduce the two pairwise float32 reductions on the scoring device.
            total = float((loss[0] + loss[2]) + (loss[1] + loss[3]))
            count = int((regret > 0).sum())
            check(
                [total, total / 4, count],
                [row["sum"], row["macro"], row["regressions"]],
                name,
            )
            if name in ("dual_k8", "parallel_k8", "uniform_prob_mixture"):
                cohorts[seed][name] = {
                    "sum": total,
                    "regret": regret.tolist(),
                    "regressions": count,
                }
    for seed, row in held["B"].items():
        check(row["secants"], frozen["B"][seed]["secants"], "secant ceilings")
    contrasts = {}
    labels = ["chart_squared", "forward_kl", "byte_nll", "exact"]

    def metrics(group: str, name: str) -> np.ndarray:
        return np.array(
            [[row[group][name][k] for k in labels] for row in held["B"].values()]
        )

    for group in ("compiled", "students"):
        raw, clamped, temp = (
            metrics(group, k) for k in ("raw_2.0", "clamped_2.0", "temperature")
        )
        for gamma in ("1.25", "1.5", "3.0"):
            check(
                metrics(group, "clamped_" + gamma).tolist(),
                clamped.tolist(),
                "shared clamp",
            )
        contrasts[group] = {
            "raw_minus_temperature": (raw - temp).mean(0).tolist(),
            "clamped_minus_temperature": (clamped - temp).mean(0).tolist(),
            "raw_minus_clamped": (raw - clamped).mean(0).tolist(),
        }
    return {
        "cohorts": cohorts,
        "metrics": labels,
        "gamma_2": contrasts,
    }


MATRIX = REFINEMENT / "schedule_and_chunking_matrix"
RECURRENT = (
    REFINEMENT.parent / "D_reproduced_medium_experiments/recurrent_parameter_generation"
)

# Stage 1 predates the scorer. Its checksum list is itself pinned by the binding.
STAGED_PINS = {
    MATRIX.name: (
        21,
        "3b8fdae7045fedd0047c080855cf888772bfa4439ba8e770406f02fe21ecb18c",
        "a884466eb63d45b33381eef1f9105f837013d613b2a16b49a0659966247eb2af",
        "63204915ffe84120550e78ac625191d4c6187060f576c2d9404dd1b4fe0dd20b",
    ),
    RECURRENT.name: (
        28,
        "0ef375ceb3fb384e39918a7e0e1de35d91a5266fab0c9cdcbc01a7cbea5d1850",
        "d96d437e881dc22f2966fc45dee90635aed27b299665475b0c46a1e4c92978d8",
        "88a41faee6d1919b749b8f061654883f22ef98ae0d16245aef06fa953e6d9129",
    ),
}


def checksum_lists(lists: tuple[tuple[Path, str, int], ...]) -> Record:
    integrity = {}
    for path, expected, size in lists:
        check(digest(path), expected, path.name)
        files = list(entries(path))
        check(len(files), size, path.name)
        for pin, name in files:
            check(digest(path.parent / name), pin, name)
        integrity[path.name] = {"entries": size, "sha256": expected}
    return integrity


def staged_records(folder: Path) -> tuple[Record, Record, Record]:
    """Resolve both checksum lists relative to their own directories."""
    from datetime import datetime, timedelta

    count, freeze_pin, binding_pin, output_pin = STAGED_PINS[folder.name]
    scorer = folder / "stage2_scorer"
    manifest = folder / "results/dev_freeze_manifest.json"
    binding_path = scorer / "scorer_binding.json"
    check(digest(manifest), freeze_pin, "freeze")
    check(manifest.with_suffix(".sha256").read_text().split()[0], freeze_pin, "sidecar")
    check(digest(binding_path), binding_pin, "scorer binding")
    frozen, binding = read(manifest), read(binding_path)
    check(binding["freeze_sha256"], freeze_pin, "bound freeze")
    scorer_pin = digest(scorer / "evaluate_heldout.py")
    check(scorer_pin, binding["scorer_sha256"], "scorer")
    matrix = folder.name == MATRIX.name
    if matrix:
        study_pin = binding["study_checksums_sha256"]
        check(binding["protocol"], frozen["protocol"], "protocol")
        check(binding["panels"], frozen["split"]["panels"], "panels")
        check(binding["basis_sha256"], frozen["basis_sha256"], "basis")
        check(
            binding["validation_selection"],
            frozen["analysis"]["promotion"]["selected"],
            "solvers",
        )
        check(binding["modules"], frozen["source"]["package"], "frozen modules")
        check(refinement_modules(frozen), binding["modules"], "scorer modules")
    else:
        sources = binding["sources"]
        study_pin = sources[
            str(RECURRENT.relative_to(REFINEMENT.parent) / "SHA256SUMS")
        ]
        modules = {
            name.removeprefix(PACKAGE_PREFIX): pin
            for name, pin in sources.items()
            if name.startswith(PACKAGE_PREFIX)
        }
        check(modules, PACKAGE_RELEASES[binding["package"]], "bound release")
        for name, pin in sources.items():
            if not name.startswith(PACKAGE_PREFIX):
                check(digest(folder.parents[1] / name), pin, name)
        check(binding["selection"], frozen["selection"], "budgets")

    integrity = checksum_lists(
        (
            (folder / "SHA256SUMS", study_pin, count),
            (scorer / "SHA256SUMS_STAGE2", output_pin, 8),
        )
    )

    results = (scorer if matrix else folder) / "results"
    start = read(results / "unseal_start_receipt.json")
    held = read(results / "heldout_summary.json")
    check(held["receipt"], start, "embedded receipt")
    for key, expected in (
        ("freeze", freeze_pin),
        ("binding", binding_pin),
        ("scorer", scorer_pin),
    ):
        check(start[key + "_sha256"], expected, "start receipt " + key)
    stamp = start["utc" if matrix else "started_utc"]
    check(datetime.fromisoformat(stamp).utcoffset(), timedelta(0), "UTC")
    if matrix:
        check(start["basis_sha256"], binding["basis_sha256"], "receipt basis")
    return frozen, held, integrity


def paired_interval(
    strata: list[np.ndarray],
    seed: int,
    replicates: int,
    quantiles: tuple[float, ...] = (0.025, 0.975),
) -> list[float]:
    """Reproduce the CPU scorer's draw order, weighting each stratum equally."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    samples = []
    for values in strata:
        n = len(values)
        indices = torch.randint(n, (replicates, n), generator=generator)
        samples.append(torch.from_numpy(values)[indices].mean(1))
    means = torch.stack(samples).mean(0)
    return torch.quantile(means, means.new_tensor(quantiles)).tolist()


def schedule_contrasts(frozen: Record, held: Record) -> Record:
    specs = frozen["protocol"]["primary"]
    groups: dict[tuple[str, str, str], list[Record]] = {}
    for row in sorted(held["rows"], key=lambda r: r["subject"]):
        groups.setdefault((row["regime"], row["chunking"], row["schedule"]), []).append(
            row
        )

    def mse(regime: str, chunking: str, schedule: str) -> np.ndarray:
        rows = groups[regime, chunking, schedule]
        ids = sorted(f"test/{regime}/{i}" for i in range(16))
        check([r["subject"] for r in rows], ids, schedule + " subjects")
        return np.array([r["heldout_target_mse"] for r in rows], dtype=float)

    greedy, cyclic = "closed_loop_greedy_ar", "cyclic_backfitting"
    layout = specs["regime"], specs["chunking"]
    values = {arm: mse(*layout, arm) for arm in (greedy, cyclic, *specs["controls"])}
    diff = values[cyclic] - values[greedy]
    rows = groups[(*layout, greedy)]
    families = [r["family"] for r in rows]
    check([r["family"] for r in groups[(*layout, cyclic)]], families, "paired families")
    strata = {
        name: diff[np.array(families) == name] for name in ("circuit", "composite")
    }
    check([len(v) for v in strata.values()], [8, 8], "stratum sizes")
    primary = {
        "pairs": dict(zip((r["subject"] for r in rows), diff.tolist(), strict=True)),
        "means": {k: float(v.mean()) for k, v in values.items()},
        "strata": {k: float(v.mean()) for k, v in strata.items()},
        "difference": float(diff.mean()),
        "interval": paired_interval(
            list(strata.values()), specs["seed"], specs["replicates"]
        ),
    }
    check(primary, held["primary"], "width contrast")
    selected = frozen["analysis"]["promotion"]["selected"]
    candidates = held["e1_candidates"]
    check([c["validation"] for c in candidates], selected, "validation selection")
    solvers: dict[str, dict[str, float]] = {}
    for candidate in candidates:
        choice = candidate["validation"]
        arm = choice["schedule"]
        check(choice["chunking"], "spectral_rank_atoms", "selected layout")
        record = candidate["heldout"]
        check(sorted(record), ["A", "B"], arm)
        solvers[arm] = {}
        for regime, cell in record.items():
            key = regime, choice["chunking"], arm
            check(
                (cell["regime"], cell["chunking"], cell["schedule"]),
                key,
                "solver identity",
            )
            mean = float(mse(*key).mean())
            check(cell["n"], 16, arm)
            check(mean, cell["heldout_target_mse"], arm)
            solvers[arm][regime] = mean
    check(
        list(solvers),
        [cyclic, "joint_residual_flow", "one_shot_parallel"],
        "solver order",
    )
    return {
        "primary": primary,
        "improved": int((diff < 0).sum()),
        "spectral_mse": solvers,
    }


def recurrent_contrasts(frozen: Record, held: Record) -> Record:
    cfg = frozen["config"]
    check(held["draws"], cfg["draws"], "paired draws")
    check(
        held["denominators"],
        {"all": 10000, "union": 2000, "in_task": [1000] * 8},
        "images",
    )
    check(held["selection"], frozen["selection"], "validation budgets")
    regimes = held["regimes"]
    canonical = "canonical_aligned"
    check(
        sorted(regimes), [canonical, "cross_architecture", "hidden_permuted"], "regimes"
    )

    def kl(regime: str, arm: str) -> np.ndarray:
        metric = regimes[regime]["original"]["arms"][arm]["metrics"]["all_10000_kl"]
        draws = np.asarray(metric["draw_task"], dtype=float)
        check(draws.shape, (2, 8), arm)
        check(metric["undefined"], 0, arm)
        check(draws.mean(0).tolist(), metric["tasks"], arm)
        check(float(draws.mean()), metric["mean"], arm)
        return draws

    # The scorer subtracts in float32 before averaging paired draws in float64.
    behavior = kl(canonical, "rpg_diffusion_behavioral_kl")
    noise = kl(canonical, "rpg_diffusion_noise_mse")
    delta = np.subtract(behavior, noise, dtype=np.float32).mean(0, dtype=float)
    primary = {
        "tasks": delta.tolist(),
        "mean": float(delta.mean()),
        "descriptive_95": paired_interval([delta], cfg["bootstrap"], 10000),
    }
    check(primary, held["primary"], "behavioral minus noise")
    arms = [
        "one_step_ridge_panel",
        "closed_loop_ridge_refiner/2",
        "closed_loop_ridge_plus_dual/2",
        "probe_sgd_steps/128",
    ]
    means = {}
    for regime in regimes:
        scores = {arm: float(kl(regime, arm).mean()) for arm in arms}
        if any(scores[arm] >= scores["probe_sgd_steps/128"] for arm in arms[:-1]):
            raise ValueError(f"Ridge failed to improve on AdamW in {regime}")
        means[regime] = scores
    return {
        "primary": primary,
        "positive_tasks": int((delta > 0).sum()),
        "images": held["denominators"]["all"],
        "original_kl": means,
    }


CROSS_FAMILY = ALGEBRA / "E_empirical_large_experiments/cross_family_llm_synthesis"


def cross_family_records(folder: Path) -> tuple[Record, Record]:
    """Verify the frozen code and both checksum lists without opening model state."""
    from datetime import datetime, timedelta

    scorer = folder / "stage2_scorer"
    results = folder / "results"
    manifest = results / "dev_freeze_manifest.json"
    binding_path = scorer / "scorer_binding.json"
    freeze_pin = "c48a5580b3900a2cd2cae98cc5464b676a8cba8e3ac663c7095ecc1ae08b7002"
    binding_pin = "e0588db691b81ee00857de0ceff4131acefd8bc848a31489af64c9ee194a5327"
    check(digest(manifest), freeze_pin, "freeze")
    check(manifest.with_suffix(".sha256").read_text().strip(), freeze_pin, "sidecar")
    check(digest(binding_path), binding_pin, "scorer binding")
    frozen, binding = read(manifest), read(binding_path)
    check(binding["manifest"], freeze_pin, "bound freeze")
    check(frozen["package"], PACKAGE_RELEASES["0.2.0"], "synthesis release")
    check(binding["contrasts"], frozen["contrasts"], "contrasts")
    for base, pins, count in (
        (folder, frozen["sources"], 16),
        (scorer, binding["scorer"], 4),
    ):
        check(len(pins), count, "source count")
        for name, pin in pins.items():
            check(digest(base / name), pin, name)

    start = read(results / "unseal_start_receipt.json")
    check(start["manifest_sha256"], freeze_pin, "start receipt manifest")
    check(start["binding_sha256"], binding_pin, "start receipt binding")
    check(
        start["scorer_sha256"],
        binding["scorer"]["evaluate_heldout.py"],
        "start receipt scorer",
    )
    check(datetime.fromisoformat(start["started_utc"]).utcoffset(), timedelta(0), "UTC")
    integrity = checksum_lists(
        (
            (
                folder / "SHA256SUMS",
                "3ba2194119076c2c21440a0a4321e466743b5cbbc338d08d5ba977279fbbeb49",
                22,
            ),
            (
                scorer / "SHA256SUMS_STAGE2",
                "ec38674eb58edbac0824520a74e44fd231481a594c7f99b168cd19d809fd7f99",
                10,
            ),
        )
    )
    held = read(results / "heldout_summary.json")
    check(held["binding"], binding_pin, "held-out binding")
    splits = held["splits"]
    for key in ("identity", "anchors"):
        check(splits[key], frozen["splits"][key], key)
    prompts = splits["prompt_sha256"]
    check(len(prompts["heldout"]), 192, "held-out prompts")
    check(
        {k: v for k, v in prompts.items() if k != "heldout"},
        frozen["splits"]["prompt_sha256"],
        "development prompts",
    )
    check(
        len(set(splits["anchors"]).union(*prompts.values())),
        704,
        "unique prompts and anchors",
    )
    return held, integrity


def cross_family_contrasts(held: Record) -> Record:
    """Rebuild paired losses from the ordered predictions, clustering prose by fact."""
    import torch

    observed = held["observed"]
    for key in ("billion", "large"):
        if (
            observed["observed_" + key]["byte_nll"] is None
            or observed[key]["byte_nll"] is not None
        ):
            raise ValueError(f"Confused observed and forecast rows for {key}")
    receiver = held["receivers"]["small_combined_spectral_cyclic_backfitting"]["8"]
    ratio = receiver["ppl_ratio"]
    check(receiver["collateral_pass"], ratio <= 1.01, "anchor gate")
    scale = held["scale_kl"]["large"]
    # C stores losses in subtraction order, with temperature on the left.
    endpoints = {
        "A": (
            observed["super"]["accuracy"],
            observed["best_single_specialist"]["accuracy"],
        ),
        "B": (receiver["accuracy"], observed["small"]["accuracy"]),
        "C": (scale["large_temperature"], scale["large"]),
    }
    check(sorted(held["contrasts"]), sorted(endpoints), "primary contrasts")
    result = {}
    for track, (lhs, rhs) in endpoints.items():
        row = held["contrasts"][track]
        left, right = (
            np.asarray(row[side + "_per_item"], dtype=np.float64)
            for side in ("left", "right")
        )
        for side, values, expected in (("left", left, lhs), ("right", right, rhs)):
            if values.shape != (192,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {track} {side} observations")
            check(float(values.mean()), expected, f"{track} {side} mean")
        diff = left - right
        if not np.array_equal(diff, row["diff_per_item"]):
            raise ValueError(f"Inconsistent {track} differences")
        strata = list(diff.reshape(4, 48))
        strata[-1] = strata[-1].reshape(12, 4).mean(axis=1)
        intervals = paired_interval(
            strata, 571, 10000, (0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3)
        )
        mean = float(torch.from_numpy(diff).mean())
        if abs(lhs - rhs - mean) > 1e-12:
            raise ValueError(f"Inconsistent {track} aggregate difference")
        stats = {
            "mean": mean,
            "paired_95": intervals[:2],
            "family_adjusted": intervals[2:],
            "collateral_ppl_ratio": ratio if track == "B" else None,
            "passes": intervals[2] > 0 and (track != "B" or ratio <= 1.01),
        }
        check(stats, {key: row[key] for key in stats}, f"contrast {track}")
        result[track] = stats
    return result


def behavioral_refinement(root: Path) -> Record:
    """Check the one-use records and replay paired statistics on CPU."""
    folders = {name: REFINEMENT / name for name in REQUIRED_STUDIES}
    for path in (SPECIALIST, RECURRENT, CROSS_FAMILY):
        folders[path.name] = path
    for name, folder in folders.items():
        if not (root / folder).is_dir():
            raise FileNotFoundError(f"Missing required study: {name}")

    result = {}
    for name, compute in zip(
        FREEZES,
        (planted_interaction, query_contrasts, specialist_contrasts),
        strict=True,
    ):
        folder = root / folders[name]
        frozen, held = refinement_records(folder)
        result[name] = {
            "checksums_sha256": digest(folder / "SHA256SUMS"),
            **compute(frozen, held),
        }
    for path, evaluate in (
        (MATRIX, schedule_contrasts),
        (RECURRENT, recurrent_contrasts),
    ):
        frozen, held, integrity = staged_records(root / path)
        result[path.name] = {"integrity": integrity, **evaluate(frozen, held)}
    held, integrity = cross_family_records(root / CROSS_FAMILY)
    result[CROSS_FAMILY.name] = {
        "integrity": integrity,
        "contrasts": cross_family_contrasts(held),
    }
    return result


def bridge_recovery(folder: Path, runner: Path) -> Record:
    """Trace the two attempts from the original scorer to the published outputs."""
    stage = folder / "stage2_scorer"
    results = folder / "results"
    binding = runner / "recovery_binding.json"
    recovery = read(binding)
    receipt = read(results / "heldout_recovery_receipt.json")
    original = digest(stage / "scorer_binding.json")
    for key, value in {
        "original_manifest_sha256": digest(results / "dev_freeze_manifest.json"),
        "original_scorer_binding_sha256": original,
        "original_evaluate_heldout_sha256": digest(stage / "evaluate_heldout.py"),
        "stage2_sums_sha256": digest(stage / "SHA256SUMS_STAGE2"),
    }.items():
        check(recovery[key], value, f"recovery binding {key}")
    abort = recovery["attempt1_abort_record"]
    check(
        [
            abort["heldout_items_loaded"],
            abort["study_base_7b_cache_entries"],
            abort["heldout_results_present"],
            abort["spent_dict_value"],
        ],
        [0, 0, False, original],
        "bridge pre-data abort",
    )
    check(receipt["attempt1_abort_record"], abort, "recovery receipt abort")
    links: Record = {
        "original_scorer_binding_sha256": original,
        "recovery_binding_sha256": digest(binding),
        "output_sha256": {
            name: digest(results / name)
            for name in ("heldout_paired_vectors.json", "heldout_summary.json")
        },
    }
    for key, value in links.items():
        check(receipt[key], value, f"recovery receipt {key}")
    return links


def run(root: Path, *, verify: bool, require_fidelity: bool = False) -> Record:
    from ._frontier_pins import BRIDGE
    from .comparisons import HELD_OUT, PILOTS, held_out
    from .confirmations import pilot_results
    from .frontier import frontier_studies
    from .paired import paired_studies
    from .releases import release_tree

    studies = behavioral_refinement(root)
    check(sorted(studies), sorted(REQUIRED_STUDIES), "required studies")
    files = verify_files(root)
    check(
        sum(files["verified_entries"].values()),
        REQUIRED_HISTORICAL_ENTRIES,
        "historical entries",
    )
    optional = fidelity(root, require_fidelity)
    paired = paired_studies(root)
    frontier = frontier_studies(root)
    with release_tree(root, studies=HELD_OUT + PILOTS) as repo:
        comparisons = {path: held_out(repo, path) for path in HELD_OUT}
        comparisons.update(pilot_results(repo))
    combined = frontier | paired | comparisons
    check(len(set(studies) | {p.name for p in combined}), 41, "required study count")
    check(frontier[BRIDGE]["count"], 375, "required bridge observations")
    if verify:
        expected = read(root / TOOL / "offline_replay_summary.json")
        if optional["present"]:
            check(optional, expected["fidelity"], "fidelity integrity")
        else:
            expected["fidelity"] = optional
    algebra = {name: studies.pop(name) for name in (SPECIALIST.name, CROSS_FAMILY.name)}
    result = {
        "integrity": files,
        "scorecards": scorecards(root),
        "fidelity": optional,
        "02_behavioral_fingerprinting": fingerprinting(root),
        ALGEBRA.name: algebra,
        DECODING.name: {**decoding(root), "editing": editing(root), **studies},
    }
    for path, findings in combined.items():
        result[path.parts[0]][path.name] = findings
    if verify:
        check(result, expected, "replay")
    return result


if __name__ == "__main__":
    from .cli import main

    main(["replay", *sys.argv[1:]])
