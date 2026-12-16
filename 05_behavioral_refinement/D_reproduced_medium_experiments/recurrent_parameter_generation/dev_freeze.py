"""Development only. No official dataset or held-out teacher loader."""

import sys
import time
from pathlib import Path

import torch

from .data import CFG, ROOT, STATE, Record, development, digest, moment, save
from .experiments import ALIGNED, CROSS, PERMUTED, fit_pair, selection, validation
from .refinement_arms import Controls
from .rpg_arms import smoke
from .teachers import logits, permute, train


def guard(event: str, args: tuple[object, ...]) -> None:
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        name = Path(str(args[0])).name.strip("'")
        if (
            name in ("test", "test_batch")
            or "heldout_summary" in name
            or "unseal_start" in name
        ):
            raise PermissionError("Sealed resource")


def preparation() -> Record:
    STATE.mkdir(exist_ok=True)
    data = development()
    bank, screen = train(data, data["train"], CFG["seed_a"])
    panel = data["candidate"]
    parity = smoke(bank, moment(panel, logits(bank, panel)), STATE / "aligned")
    print("smoke", parity, flush=True)
    return {"data": data, "bank": bank, "screen": screen, "parity": parity}


def main() -> None:
    sys.addaudithook(guard)
    start = time.perf_counter()
    torch.set_num_threads(1)
    prep = preparation()
    data, bank = prep["data"], prep["bank"]
    val = data["val"]
    a, sa = train(data, val, CFG["seed_a"])
    b, sb = train(data, val, CFG["seed_b"])
    p, x = data["candidate"], data["fit"]
    other, parity = permute(bank, p)
    ap, pa = permute(a, p)
    bp, pb = permute(b, p)
    aligned, fit = fit_pair(bank, p, x, ALIGNED)
    refit, second = fit_pair(other, p, x, PERMUTED)
    controls = Controls()
    control_fit = controls.fit(
        p.cpu(), logits(bank, p).cpu(), x.cpu(), logits(bank, x).cpu()
    )
    fit.update(control_fit)
    second.update(control_fit)
    path = STATE / "controls.pt"
    torch.save(
        {
            "parallel": controls.trained.parallel.state_dict(),
            "dual": controls.dual.state_dict(),
            "stream": controls.stream.state_dict(),
            "receiver": controls.trained.control.state_dict(),
        },
        path,
    )
    report: Record = {
        "config": CFG,
        "data": data["audit"],
        "smoke": prep["parity"],
        "training": {ALIGNED: fit, PERMUTED: second},
        "controls_sha256": digest(path),
        "screens": {"train": prep["screen"], "validation": sa, "sibling": sb},
        "symmetry": {"train": parity, "validation": pa, "sibling": pb},
        "validation": {},
        "seal": {
            "heldout_fit": 0,
            "heldout_screen": 0,
            "heldout_predictions": 0,
            "official_reads": 0,
        },
    }
    results = report["validation"]
    results[ALIGNED] = validation(aligned, controls, data, a, b, fit)
    report["selection"] = selection(results[ALIGNED])
    print("frozen choices", report["selection"], flush=True)
    save(
        STATE / "selection.json",
        {
            "selection": report["selection"],
            "controls": report["controls_sha256"],
            "training": report["training"],
            "config": CFG,
        },
    )
    report["selection_sha256"] = digest(STATE / "selection.json")
    results[PERMUTED] = validation(
        {**refit, **{"canonical_" + k: v for k, v in aligned.items()}},
        controls,
        data,
        ap,
        bp,
        {**second, **{"canonical_" + k: v for k, v in fit.items()}},
    )
    deep, da = train(data, val, CFG["seed_a"], True)
    twin, db = train(data, val, CFG["seed_b"], True)
    report["screens"].update(cross=da, cross_sibling=db)
    results[CROSS] = validation(aligned, controls, data, deep, twin, fit)
    report["seconds"] = time.perf_counter() - start
    report["environment"] = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(),
    }
    report["sources"] = {
        str(f.relative_to(ROOT)): digest(f)
        for f in [
            *ROOT.glob("*.py"),
            ROOT / "configs/study_config.json",
            ROOT / "UPSTREAM_PROVENANCE.json",
        ]
    }
    dest = ROOT / "results/dev_freeze_manifest.json"
    save(dest, report)
    dest.with_suffix(".sha256").write_text(digest(dest) + "  " + dest.name + "\n")
    print("freeze", digest(dest), report["seconds"], flush=True)


if __name__ == "__main__":
    main()
