"""Single-use scoring. Only main may cross the real data boundary."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import re
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import behavioral_refinement
import torch
import torch.nn.functional as F
from behavioral_refinement.diagnostics import hash_tensor_rows
from query_pool_decoupling import data as prior
from query_pool_decoupling import specialists
from torch import Tensor, nn

from .. import experiments as exp
from .. import rpg_arms as rpg
from .. import score_frozen, teachers
from ..data import CFG, ROOT, STATE, Record, digest, validate
from ..refinement_arms import Controls, Result
from ..teachers import Bank

HERE = Path(__file__).resolve().parent
BINDING = HERE / "scorer_binding.json"
RESULTS = ROOT / "results"
CLAIMS = STATE.parent / "unseal_claims"
MANIFEST = RESULTS / "dev_freeze_manifest.json"
FEATURES = prior.STATE / "development.pt"
ARCHIVE = Path(prior.CFG["dataset"])
FREEZE = "0ef375ceb3fb384e39918a7e0e1de35d91a5266fab0c9cdcbc01a7cbea5d1850"
BASE = "5eba9c6df2037552dc9ca1e4468d5dc6ffb801c7"
BUDGETS = {
    "closed_loop_ridge_refiner": 2,
    "closed_loop_ridge_plus_dual": 2,
    "probe_sgd_steps": 128,
}
CONTROL_ORDER = ("original", "same_task_sibling_swap", "shuffled_probe_logits")


def runtime() -> Record:
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
    }


def source_hashes() -> dict[str, str]:
    domain = ROOT.parents[1]
    package = Path(behavioral_refinement.__file__).resolve().parent
    files = [
        *package.rglob("*.py"),
        *prior.ROOT.glob("*.py"),
        prior.CONFIG,
        HERE / "__init__.py",
        HERE / "evaluate_heldout.py",
        ROOT / "SHA256SUMS",
    ]
    return {str(p.relative_to(domain)): digest(p) for p in files}


def verify_binding(approved: str) -> Record:
    score_frozen.verify()
    pins = json.loads(BINDING.read_text())
    if (
        approved != FREEZE
        or digest(MANIFEST) != FREEZE
        or pins["freeze_sha256"] != FREEZE
    ):
        raise ValueError("Freeze digest mismatch")
    report: Record = json.loads(MANIFEST.read_text())
    if (
        pins["base"] != BASE
        or pins["sources"] != source_hashes()
        or pins["scorer_sha256"] != digest(Path(__file__))
        or pins["partition_sha256"] != digest(prior.RESERVATION)
        or pins["partition_sha256"] != CFG["partition"]
        or pins["development_sha256"] != digest(FEATURES)
        or pins["development_sha256"] != CFG["features"]
        or pins["runtime"] != runtime()
        or pins["runtime"]["device"] != "NVIDIA L4"
        or not (
            pins["package"]
            == version("behavioral-refinement")
            == behavioral_refinement.__version__
            == "0.2.0"
        )
    ):
        raise ValueError("Source, state or runtime mismatch")
    checks = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in checks:
        expected, name = line.split(maxsplit=1)
        if digest(ROOT / name) != expected:
            raise ValueError(f"Changed development file {name}")
    from torchvision.datasets import CIFAR100  # type: ignore[import-untyped]

    official = dict(CIFAR100.train_list + CIFAR100.test_list)
    if pins["md5"] != official or official != {
        "train": "16019d7e3df5f24257cddd939b257f8d",
        "test": "f0ef6b0ae62326f3e7ffdfab6717acfc",
    }:
        raise ValueError("Archive pins changed")
    selected = json.loads((STATE / "selection.json").read_text())
    if (
        report["selection"] != selected["selection"]
        or report["selection"] != pins["selection"]
        or exp.selection(report["validation"][exp.ALIGNED]) != report["selection"]
        or {k: v["budget"] for k, v in report["selection"].items()} != BUDGETS
        or CFG["draws"] != [171, 247]
    ):
        raise ValueError("Selection changed")
    return report


def check_archive(name: str) -> None:
    with (ARCHIVE / name).open("rb") as stream:
        if (
            hashlib.file_digest(stream, "md5").hexdigest()
            != json.loads(BINDING.read_text())["md5"][name]
        ):
            raise ValueError(f"Changed CIFAR archive {name}")


def projector(state: Record) -> specialists.Stem:
    net = specialists.Stem()
    net.load_state_dict(state["stem"])
    return net.cuda().eval().to(memory_format=torch.channels_last)


def project(net: specialists.Stem, raw: Tensor, state: Record) -> Tensor:
    return specialists.project(
        specialists.encode(net, raw),
        {k: state[k].cuda() for k in ("mean", "W_pca", "scale")},
    )


def development_inputs(report: Record, state: Record) -> Record:
    """Seek only to audited development rows in the pinned CIFAR protocol-2 train file."""
    plan = json.loads(prior.RESERVATION.read_text())
    net = projector(state)
    data: Record = {
        "candidate": state["features"]["candidate"][:256].cuda(),
        "validation": state["features"]["validation"].cuda(),
        "validation_labels": state["labels"].cuda(),
        "val": torch.tensor(report["data"]["validation_slots"]),
    }
    validate(data["val"], 60, 80)
    # The last four bytes are the pickle trailer after the contiguous CHW block.
    width = 3 * 32 * 32
    with (ARCHIVE / "train").open("rb", buffering=0) as stream:
        stream.seek(-50000 * width - 9, os.SEEK_END)
        if stream.read(5) != b"T" + (50000 * width).to_bytes(4, "little"):
            raise ValueError("Unexpected train serialization")
        offset = stream.tell()
        for role, counts in (
            ("teacher_fit", [115] * 60 + [170] * 20),
            ("screen", [30] * 80),
        ):
            ids = report["data"]["ids"][role]
            if ids[: sum(counts)] != plan["train_ids"][role][: sum(counts)]:
                raise ValueError("Development class blocks changed")
            pixels = bytearray(len(ids) * width)
            for j, i in enumerate(ids):
                stream.seek(offset + i * width)
                if (
                    stream.readinto(memoryview(pixels)[j * width : (j + 1) * width])
                    != width
                ):
                    raise ValueError("Short development row")
            raw = torch.frombuffer(pixels, dtype=torch.uint8).view(-1, 3, 32, 32)
            if hash_tensor_rows(raw) != tuple(
                plan["sha256_by_global_id"][i] for i in ids
            ):
                raise ValueError("Changed development row")
            # Preserve batch geometry. Surplus fit rows follow the sorted class
            # blocks and are never among the first 115 examples of any class.
            labels = torch.arange(80).repeat_interleave(torch.tensor(counts))
            data[role + "_labels"] = labels.cuda()
            data[role] = project(net, raw, state)[: len(labels)]
    return data


@dataclass
class Restored:
    models: dict[str, exp.Models]
    controls: Controls
    panel: Tensor
    state: Record


def restore(report: Record) -> Restored:
    controls = Controls()
    saved = torch.load(STATE / "controls.pt", map_location="cpu", weights_only=True)
    for key, module in (
        ("parallel", controls.trained.parallel),
        ("receiver", controls.trained.control),
        ("dual", controls.dual),
        ("stream", controls.stream),
    ):
        module.load_state_dict(saved[key], strict=True)
        module.eval().requires_grad_(False)
    models: dict[str, exp.Models] = {}
    for regime in (exp.ALIGNED, exp.PERMUTED):
        models[regime] = {}
        for arm in (rpg.NOISE, rpg.BEHAVIOR):
            path = STATE / report["training"][regime][arm]["checkpoint"]
            checkpoint = torch.load(path, map_location="cuda", weights_only=True)
            net = rpg.create(torch.device("cuda"))
            net.load_state_dict(checkpoint["weights"], strict=True)
            codec = rpg.Codec.__new__(rpg.Codec)
            codec.stats = checkpoint["stats"]
            if list(codec.stats) != list(rpg.SHAPES) or any(
                not (mean.isfinite() and scale.isfinite() and scale > 0)
                for mean, scale in codec.stats.values()
            ):
                raise ValueError("Invalid codec statistics")
            models[regime][arm] = (net.eval().requires_grad_(False), codec)
    models[exp.PERMUTED].update(
        {"canonical_" + k: v for k, v in models[exp.ALIGNED].items()}
    )
    models[exp.CROSS] = models[exp.ALIGNED]
    state = torch.load(FEATURES, map_location="cpu", weights_only=True)
    return Restored(
        models, controls, state["features"]["candidate"][:256].cuda(), state
    )


def compare_validation(
    actual: object, expected: object, path: str = "validation"
) -> None:
    if (
        isinstance(actual, dict)
        and isinstance(expected, dict)
        and actual.keys() == expected.keys()
    ):
        for key in actual:
            if key != "cost":
                compare_validation(actual[key], expected[key], f"{path}/{key}")
    elif (
        isinstance(actual, list)
        and isinstance(expected, list)
        and len(actual) == len(expected)
    ):
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare_validation(a, b, f"{path}/{i}")
    elif isinstance(actual, float) and isinstance(expected, float):
        if not math.isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError(f"Parity failure at {path}: {actual} versus {expected}")
    elif actual != expected:
        raise ValueError(f"Parity failure at {path}")


def development_parity(report: Record) -> Restored:
    torch.set_num_threads(1)
    frozen = restore(report)
    data = development_inputs(report, frozen.state)
    for regime, models in frozen.models.items():
        a, b = [
            teachers.train(data, data["val"], seed, regime == exp.CROSS)[0]
            for seed in (CFG["seed_a"], CFG["seed_b"])
        ]
        if regime == exp.PERMUTED:
            a, b = [teachers.permute(bank, frozen.panel)[0] for bank in (a, b)]
        training = report["training"][
            exp.PERMUTED if regime == exp.PERMUTED else exp.ALIGNED
        ]
        actual = exp.validation(models, frozen.controls, data, a, b, training)
        compare_validation(actual, report["validation"][regime], regime)
    return frozen


def train_heldout_teachers(
    data: Record,
    tasks: Tensor,
    seed: int,
    deep: bool = False,
    *,
    development: bool = False,
) -> tuple[Bank, Record]:
    """Retain the frozen optimizer and slot order with a separate class range."""
    low, high = (0, 80) if development else (80, 100)
    validate(tasks, low, high)
    if tasks.shape != (8, 10) or seed not in (CFG["seed_a"], CFG["seed_b"]):
        raise ValueError("Unexpected tasks or teacher seed")

    def rows(role: str, n: int) -> tuple[Tensor, Tensor]:
        labels = data[role + "_labels"]
        if labels.min() < low or labels.max() >= high:
            raise ValueError("Specialist class mismatch")
        indices = [(labels == i).nonzero().flatten()[:n] for i in range(low, high)]
        if any(len(ids) != n for ids in indices):
            raise ValueError("Insufficient independent examples")
        ids = torch.stack(indices)[tasks - low]
        target = (
            torch.arange(10, device="cuda").repeat_interleave(n).expand(len(tasks), -1)
        )
        return data[role][ids].flatten(1, 2), target

    torch.manual_seed(seed)
    bank: Bank = {
        key: nn.Parameter(v.repeat(len(tasks), *([1] * v.ndim)).cuda())
        for key, v in teachers.receiver(deep).state_dict().items()
    }
    x, t = rows("teacher_fit", 115)
    sx, st = rows("screen", 30)
    opt = torch.optim.AdamW(list(bank.values()), lr=CFG["teacher_lr"], fused=True)
    for _ in range(CFG["teacher_steps"]):
        y = teachers.logits(bank, F.dropout(x, p=CFG["input_dropout"]))
        loss = F.cross_entropy(y.transpose(1, 2), t, label_smoothing=0.1)
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        opt.step()
    frozen = {k: v.detach() for k, v in bank.items()}
    output = teachers.logits(frozen, sx)
    acc, entropy = teachers.screen_metrics(output, st)
    if (
        not output.isfinite().all()
        or not ((acc >= CFG["competence"]) & (entropy >= CFG["entropy_nats_min"])).all()
    ):
        raise ValueError("Competence or unigram gate failed")
    return frozen, {"accuracy": acc.tolist(), "entropy": entropy.tolist(), "seed": seed}


def exclusive(path: Path, text: str) -> None:
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write(text)
        out.flush()
        os.fsync(out.fileno())
    directory = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def encode_json(record: Record) -> str:
    return json.dumps(record, indent=2, allow_nan=False) + "\n"


def claim(receipt: Record) -> None:
    name = "recurrent_parameter_generation"
    lock = CLAIMS / (name + ".lock")
    durable = CLAIMS / (name + "_claim.json")
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (
            any(p != lock for p in CLAIMS.glob("*" + name + "*"))
            or any(
                p.name
                not in {
                    "dev_freeze_manifest.json",
                    "dev_freeze_manifest.sha256",
                    "validation.md",
                }
                for p in RESULTS.iterdir()
            )
            or any(
                p for p in STATE.iterdir() if "heldout" in p.name or "unseal" in p.name
            )
        ):
            raise FileExistsError("Scoring already started or partial output present")
        receipt["started_utc"] = datetime.now(UTC).isoformat()
        content = encode_json(receipt)
        # A failure between files permanently consumes the durable claim.
        exclusive(durable, content)
        exclusive(RESULTS / "unseal_start_receipt.json", content)


def reservation(plan: Record, labels: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
    maps = plan["slot_to_class"]
    ordered = maps["test"] if "test" in maps else maps["heldout"]
    if ordered != prior.tasks()["heldout"]:
        raise ValueError("Changed task order")
    tasks = torch.tensor(ordered)
    validate(tasks, 80, 100)
    ids = plan["train_ids"]
    active = [i for group in ids.values() for i in group]
    hashes = plan["sha256_by_global_id"]
    if (
        len(plan["inactive"]) != 24
        or sorted(active + plan["inactive"]) != list(range(50000))
        or plan["official_offset"] != 50000
        or len(hashes) != 60000
        or len({hashes[i] for i in active}) != len(active)
        or {hashes[i] for i in active}.intersection(hashes[50000:])
    ):
        raise ValueError("Invalid quarantine or split")
    selected = {}
    for role, n in (("teacher_fit", 115), ("screen", 30)):
        pool = torch.tensor(ids[role])
        rows = [pool[labels[pool] == i][:n] for i in range(80, 100)]
        if any(len(row) != n for row in rows):
            raise ValueError("Invalid specialist reservation")
        selected[role] = torch.cat(rows)
    return tasks, selected


def subjects(
    frozen: Restored, data: Record, tasks: Tensor
) -> tuple[dict[str, tuple[Bank, Bank]], Record]:
    screens: Record = {}
    banks = {}
    for regime in (exp.ALIGNED, exp.CROSS):
        a, sa = train_heldout_teachers(data, tasks, CFG["seed_a"], regime == exp.CROSS)
        b, sb = train_heldout_teachers(data, tasks, CFG["seed_b"], regime == exp.CROSS)
        banks[regime] = (a, b)
        screens[regime] = {"original": sa, "sibling": sb}
        if regime == exp.ALIGNED:
            ap, pa = teachers.permute(a, frozen.panel)
            bp, pb = teachers.permute(b, frozen.panel)
            banks[exp.PERMUTED] = (ap, bp)
            screens[exp.PERMUTED] = {"original": pa, "sibling": pb}
    return banks, screens


def read_specialists(frozen: Restored) -> tuple[Record, Tensor, Record]:
    plan = json.loads(prior.RESERVATION.read_text())
    raw, meta = prior.read_pixels("train")
    labels = torch.tensor(meta["fine_labels"])
    tasks, selected = reservation(plan, labels)
    net = projector(frozen.state)
    data: Record = {}
    for role, ids in selected.items():
        if hash_tensor_rows(raw[ids]) != tuple(
            plan["sha256_by_global_id"][i] for i in ids.tolist()
        ):
            raise ValueError("Changed specialist rows")
        data[role] = project(net, raw[ids], frozen.state)
        data[role + "_labels"] = labels[ids].cuda()
    return data, tasks, {role: ids.tolist() for role, ids in selected.items()}


def official_inputs(frozen: Restored) -> tuple[Tensor, Tensor]:
    check_archive("test")
    raw, meta = prior.read_pixels("test")
    plan = json.loads(prior.RESERVATION.read_text())
    if hash_tensor_rows(raw) != tuple(plan["sha256_by_global_id"][50000:]):
        raise ValueError("Changed official rows")
    return project(projector(frozen.state), raw, frozen.state), torch.tensor(
        meta["fine_labels"]
    )


@dataclass
class Masks:
    slot: Tensor
    task: Tensor
    union: Tensor

    @classmethod
    def build(cls, labels: Tensor, tasks: Tensor) -> "Masks":
        validate(tasks, 80, 100)
        if (
            tasks.shape != (8, 10)
            or labels.shape != (10000,)
            or labels.min() < 0
            or labels.max() > 99
            or torch.bincount(labels, minlength=100).tolist() != [100] * 100
            or len(set(tasks.flatten().tolist())) != 20
        ):
            raise ValueError("Invalid official labels or slot maps")
        match = labels[None, :, None] == tasks[:, None, :]
        union = labels >= 80
        task = match.any(-1)
        if int(union.sum()) != 2000 or task.sum(1).tolist() != [1000] * 8:
            raise ValueError("Invalid denominators")
        return cls(match.long().argmax(-1), task, union)


def summary(values: Tensor) -> Record:
    if values.shape != (2, 8) or values.isinf().any():
        raise ValueError("Expected two complete task rows")
    return {
        **exp.summarize(values),
        "draw_task": [
            [None if math.isnan(v) else v for v in row] for row in values.tolist()
        ],
    }


def grade(
    outputs: dict[str, Result], truth: Tensor, sibling: Tensor, masks: Masks
) -> Record:
    truth, sibling = truth.cpu(), sibling.cpu()
    if not (truth.isfinite().all() and sibling.isfinite().all()):
        raise ValueError("Nonfinite teacher predictions")
    original, other = truth.argmax(-1), sibling.argmax(-1)
    different = (original != other) & masks.task
    records: Record = {}
    for name, r in outputs.items():
        pred = r.prediction.cpu()
        stochastic = name.endswith((rpg.NOISE, rpg.BEHAVIOR))
        if (
            pred.shape != (2 if stochastic else 1, 8, 10000, 10)
            or not pred.isfinite().all()
        ):
            raise ValueError("Missing or invalid predictions")
        kl = exp.forward_kl(pred, truth)
        if not kl.isfinite().all():
            raise ValueError("Nonfinite forward KL")
        pick = pred.argmax(-1)
        agree = pick == original

        def rate(values: Tensor, mask: Tensor, arm: str = name) -> Tensor:
            result = (values * mask).sum(-1) / mask.sum(-1)
            if arm == "uniform_chance" and values.dtype == torch.bool:
                result.masked_fill_(mask.sum(-1) > 0, 0.1)
            return result

        metrics = {
            "in_task_accuracy": rate(pick == masks.slot, masks.task),
            "in_task_kl": rate(kl, masks.task),
            "in_task_agreement": rate(agree, masks.task),
            "same_task_sibling_disagreement_follow": rate(pick == other, different),
            "same_task_original_disagreement_follow": rate(agree, different),
            "union_2000_kl": kl[:, :, masks.union].mean(-1),
            "union_2000_agreement": rate(agree, masks.union),
            "all_10000_kl": kl.mean(-1),
            "all_10000_agreement": rate(agree, torch.ones_like(masks.union)),
            "profile_r2": exp.profile(pred, truth),
        }
        records[name] = {
            "stochastic_draws": 2 if stochastic else 0,
            "metrics": {k: summary(v.expand(2, -1)) for k, v in metrics.items()},
        }
    return {"in_task_disagreements": different.sum(-1).tolist(), "arms": records}


def evaluate(
    frozen: Restored,
    banks: dict[str, tuple[Bank, Bank]],
    tasks: Tensor,
    x: Tensor,
    labels: Tensor,
) -> Record:
    masks = Masks.build(labels, tasks)
    panel = frozen.panel
    full = torch.cat([panel, x])
    shuffle = torch.randperm(
        len(panel), generator=torch.Generator().manual_seed(CFG["shuffle"])
    )
    regimes: Record = {}
    for regime, (subject, sibling) in banks.items():
        teacher = teachers.logits(subject, full)
        twin = teachers.logits(sibling, full)
        y = teacher[:, :256]
        regimes[regime] = {}
        for control, read in zip(
            CONTROL_ORDER, (y, twin[:, :256], y[:, shuffle]), strict=True
        ):
            outputs = exp.generate(
                frozen.models[regime], frozen.controls, panel, read, full
            )
            for result in outputs.values():
                result.prediction = result.prediction[:, :, 256:]
            regimes[regime][control] = grade(
                outputs, teacher[:, 256:], twin[:, 256:], masks
            )
    canonical = regimes[exp.ALIGNED]["original"]["arms"]

    def draws(arm: str) -> Tensor:
        return torch.tensor(
            canonical[arm]["metrics"]["all_10000_kl"]["draw_task"], dtype=torch.float32
        )

    primary = score_frozen.paired_difference(draws(rpg.BEHAVIOR), draws(rpg.NOISE))
    return {
        "regimes": regimes,
        "primary": primary,
        "draws": CFG["draws"],
        "slot_to_class": tasks.tolist(),
        "denominators": {
            "in_task": masks.task.sum(-1).tolist(),
            "union": int(masks.union.sum()),
            "all": len(labels),
        },
    }


def markdown(report: Record) -> str:
    primary = report["primary"]
    lines = [
        "# Recurrent parameter generation on reserved tasks",
        "",
        "Canonical behavioral minus noise forward KL over 10,000 images, in nats.",
        f"Mean {primary['mean']:.6f}. Negative favors behavioral loss.",
        f"Descriptive paired 95% interval {primary['descriptive_95']}.",
        f"Ordered differences {primary['tasks']}. Tasks share images and classes.",
        "",
        "The JSON retains each draw and task. Dashes mark undefined means.",
    ]
    for regime, controls in report["regimes"].items():
        for control, block in controls.items():
            rows = block["arms"]
            keys = list(next(iter(rows.values()))["metrics"])
            lines.extend(
                [
                    "",
                    f"## {regime} / {control}",
                    "",
                    "| Arm | " + " | ".join(keys) + " |",
                    "|---|" + "---|" * len(keys),
                ]
            )
            for name, row in rows.items():
                values = [row["metrics"][k]["mean"] for k in keys]
                cells = ["-" if v is None else f"{v:.6f}" for v in values]
                lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def authorization(reference: str) -> str:
    # The reference points to an existing human decision. A reviewer cannot issue it.
    ref = reference.strip()
    if not re.fullmatch(r"human:[A-Za-z0-9][A-Za-z0-9_./:#-]*", ref) or re.search(
        r"(?i)\b(agent|codex|referee|reviewer|assistant|none|null|pending|test|placeholder)\b",
        ref.replace("_", " "),
    ):
        raise ValueError(
            "Expected human:<session-reference> for prior human authorization"
        )
    return ref


def checkout_head() -> str:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    git("merge-base", "--is-ancestor", BASE, "HEAD")
    for item in (BINDING, HERE / "evaluate_heldout.py", HERE / "__init__.py"):
        relative = item.relative_to(ROOT).as_posix()
        if git("rev-parse", "HEAD:./" + relative) != git("hash-object", relative):
            raise ValueError("Uncommitted scorer changes")
    return git("rev-parse", "HEAD")


def score(approved: str, reference: str) -> None:
    ref = authorization(reference)
    report = verify_binding(approved)
    head = checkout_head()
    check_archive("train")
    frozen = development_parity(report)
    if checkout_head() != head:
        raise ValueError("Checkout changed during replay")
    receipt = {
        "checkout": str(ROOT.parents[2]),
        "HEAD": head,
        "freeze_sha256": approved,
        "scorer_sha256": digest(Path(__file__)),
        "binding_sha256": digest(BINDING),
        "human_authorization_ref": ref,
        "scientific_review_is_authorization": False,
    }
    claim(receipt)
    data, tasks, ids = read_specialists(frozen)
    banks, screens = subjects(frozen, data, tasks)
    x, labels = official_inputs(frozen)
    results = evaluate(frozen, banks, tasks, x, labels)
    results.update(
        receipt=receipt,
        selection=report["selection"],
        screens=screens,
        specialist_ids=ids,
    )
    summary_text = encode_json(results)
    table = markdown(results)
    exclusive(RESULTS / "heldout_summary.json", summary_text)
    exclusive(RESULTS / "heldout.md", table)


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--human-authorization-ref", required=True)
    args = parser.parse_args()
    score(args.freeze_sha256, args.human_authorization_ref)


if __name__ == "__main__":
    main()
