"""Paired evaluation. No evaluation rows enter the receiver or the panel design."""

import hashlib
import os
import platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
import torch
import behavioral_fingerprinting.probing_strategies as selectors

from experiment import (
    Array,
    WIDTH,
    acquire,
    panels,
    decode,
    draw,
    estimate,
    gate,
    observe,
    scales,
    teacher,
)
from protocol import FIT, BUDGETS, GAUGES, OPERATORS, POLICIES, Row, digest

ONES = np.ones(WIDTH)


def runtime() -> Row:
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        if os.environ.get(name) != "3":
            raise ValueError(f"Set {name}=3")
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        or torch.get_num_threads() != 3
        or os.environ.get("PYTHONDONTWRITEBYTECODE") != "1"
    ):
        raise ValueError("CPU runtime mismatch")
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        torch=torch.__version__,
        package=version("behavioral-fingerprinting"),
        selector_sha256=digest(Path(selectors.__file__)),
        threads=3,
        dtype="float64",
        device="cpu",
    )


def predict(x: Array, u: Array, a: Array) -> Array:
    return np.asarray(gate(x[:, :WIDTH], a) * (x[:, WIDTH:] @ u.T))


def diagnostics(banks: dict[str, Array]) -> list[Row]:
    out = []
    for name, bank in banks.items():
        for budget in BUDGETS:
            p = bank[:budget]
            responses = np.stack([predict(p, teacher(i), ONES) for i in FIT], axis=1)
            phi = (responses - responses.mean(1, keepdims=True)).reshape(budget, -1)
            gram = phi @ phi.T
            info = gate(p[:, :WIDTH], ONES).T ** 2
            values = p[:, WIDTH:]
            minimum = np.linalg.eigvalsh(
                (values.T[None, :, :] * info[:, None, :]) @ values / budget
            )[:, 0]
            out.append(
                dict(
                    policy=name,
                    budget=budget,
                    sha256=hashlib.sha256(p.tobytes()).hexdigest(),
                    participation=float(np.trace(gram) ** 2 / (gram**2).sum()),
                    top_share=float(np.linalg.eigvalsh(gram)[-1] / np.trace(gram)),
                    mean_min_eigenvalue=float(minimum.mean()),
                )
            )
    return out


def mse(y: Array, z: Array) -> float:
    return float(np.mean((y - z) ** 2))


def logprob(y: Array) -> Array:
    return np.asarray(y - np.logaddexp.reduce(y, axis=1, keepdims=True))


def evaluate(ids: tuple[int, ...], banks: dict[str, Array]) -> list[Row]:
    rows = []
    # Enrollment is evaluation-only. All identities use one independent common panel.
    enroll = draw(64, 805)
    gallery = np.stack([predict(enroll, teacher(i), ONES) for i in ids])
    for index, uid in enumerate(ids):
        u = teacher(uid)
        tests = [draw(256, uid + 10000), draw(256, uid + 20000, True)]
        canonical = [predict(x, u, ONES) for x in tests]
        truth = {
            g: [observe(x, u, scales(uid, g), uid, g != "identity")[0] for x in tests]
            for g in GAUGES
        }
        for budget in BUDGETS:
            for policy in POLICIES:
                p = banks[policy][:budget]
                reference: dict[str, list[Array]] = {}
                for gauge in GAUGES:
                    a = scales(uid, gauge)
                    y, balanced = observe(p, u, a, uid, gauge != "identity")
                    for op, scale in zip(
                        OPERATORS, (ONES, balanced, estimate(p, y)), strict=True
                    ):
                        fit = decode(p, y, scale)
                        pred = [predict(x, fit, ONES) for x in tests]
                        if gauge == "identity":
                            reference[op] = pred
                        record: Row = dict(
                            teacher=uid,
                            budget=budget,
                            policy=policy,
                            gauge=gauge,
                            operator=op,
                        )
                        for j, name in enumerate(("normal", "boundary")):
                            for prefix, target, output in (
                                ("", canonical[j], pred[j]),
                                (
                                    "observed_",
                                    truth[gauge][j],
                                    predict(tests[j], fit, scale),
                                ),
                            ):
                                label = prefix + name
                                record[label + "_mse"] = mse(target, output)
                                lp = logprob(target)
                                record[label + "_kl"] = max(
                                    0.0,
                                    float(
                                        (np.exp(lp) * (lp - logprob(output)))
                                        .sum(1)
                                        .mean()
                                    ),
                                )
                        record["mse"] = (
                            record["normal_mse"] + record["boundary_mse"]
                        ) / 2
                        record["teacher_drift"] = mse(
                            np.vstack(truth[gauge]), np.vstack(canonical)
                        )
                        record["decoder_drift"] = mse(
                            np.vstack(pred), np.vstack(reference[op])
                        )
                        record["scale_mae"] = float(np.mean(abs(scale - a)))
                        record["relative_code_error"] = mse(fit, u) / float(
                            np.mean(u**2)
                        )
                        distances = np.mean(
                            (gallery - predict(enroll, fit, ONES)) ** 2, axis=(1, 2)
                        )
                        record["id_error"] = int(int(distances.argmin()) != index)
                        rows.append(record)
    return rows


def develop() -> None:
    from protocol import VAL, ROOT, dump, validation, report

    env = runtime()
    banks = panels(acquire())
    panel_stats = diagnostics(banks)
    rows = evaluate(VAL, banks)
    summary, manifest = validation(rows, env, panel_stats)
    for name, content in (
        ("validation_paired_vectors.json", dump(rows)),
        ("validation_summary.json", dump(summary)),
        ("validation.md", report(summary, "Stage 1 validation")),
        ("dev_freeze_manifest.json", dump(manifest)),
    ):
        (ROOT / "results" / name).write_text(content)
    print(summary["chosen"], summary["contrasts"])


if __name__ == "__main__":
    develop()
