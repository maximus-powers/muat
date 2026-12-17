"""Bind fitted code, measurements, package dependencies and the offline scorer."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from audit import audit
from runtime import PACKAGES
from score_frozen import (
    BINDING,
    MANIFEST,
    RESULTS,
    ROOT,
    SCORER,
    binding,
    checks,
    development,
    digest,
    encode,
    read,
    stage_checks,
    verify,
)


def inventory() -> dict[str, str]:
    # Restrict the pin to imports and data used here. Additional independent
    # package modules do not change the identity of an existing experiment.
    from probes import CONFIGS, banks

    banks()
    importlib.import_module("benchmark")
    for package in PACKAGES:
        importlib.import_module(package)
    paths = {}
    for module_name, module in tuple(sys.modules.items()):
        name = module_name.split(".")[0]
        filename = getattr(module, "__file__", None)
        if name in PACKAGES and filename:
            path = Path(filename).resolve()
            root = ROOT.parents[2] / PACKAGES[name] / "src"
            paths["packages/" + str(path.relative_to(root))] = digest(path)
    data = "behavioral_fingerprinting/open_texts.json"
    paths["packages/" + data] = digest(
        ROOT.parents[2] / PACKAGES["behavioral_fingerprinting"] / "src" / data
    )
    for filename in (
        "decontamination_certificate.json",
        "wire_equivariant_decoder_ablation.json",
    ):
        paths["configs/" + filename] = digest(CONFIGS / filename)
    return paths


def freeze() -> None:
    run = read(RESULTS / "development.json")
    proof = read(RESULTS / "durability.json")
    deps = inventory()
    for name, expected in run["source"].items():
        actual = (
            digest(ROOT / name)
            if (ROOT / name).exists()
            else next(v for k, v in deps.items() if Path(k).name == name)
        )
        if expected != actual:
            raise ValueError("Training source drift: " + name)
    (RESULTS / "open_summary.json").write_text(encode(audit(run["validation"], False)))
    manifest = {
        "base": "ff57dcdf55948403dae197aa5a251b45e0abe95e",
        "checkpoints": run["checkpoints"],
        "stage2": proof["state"],
        "dependencies": deps,
        "package_roots": PACKAGES,
        "python": "3.12",
        "modal": "1.7.0",
        "torch": run["torch"],
        "device": run["device"],
        "input": run["input"],
        "claim_created": False,
    }
    MANIFEST.write_text(encode(manifest))
    (ROOT / "SHA256SUMS").write_text(checks([*development(), MANIFEST]))
    BINDING.write_text(encode(binding()))
    (SCORER / "SHA256SUMS_STAGE2").write_text(stage_checks())
    verify(digest(BINDING))
    print(digest(BINDING))


if __name__ == "__main__":
    freeze()
