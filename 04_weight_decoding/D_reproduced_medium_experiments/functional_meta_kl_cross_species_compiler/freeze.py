"""Bind the open results to the training sources, dependencies and referee."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

from score_frozen import (
    BINDING,
    CLAIM,
    MANIFEST,
    PACKAGES,
    REF,
    RESULTS,
    ROOT,
    checksum,
    development_files,
    digest,
    encode,
    package_file,
    read,
    verify,
)


def dependencies() -> dict[str, str]:
    # Pin the imported closure, so unrelated new compiler modules can coexist.
    for name in (
        *PACKAGES,
        "behavioral_fingerprinting.decontamination",
        "weight_decoding.functional_meta_kl_compiler",
    ):
        importlib.import_module(name)
    paths = {
        "configs/decontamination_certificate.json",
        "configs/functional_meta_kl_compiler_ablation.json",
        "behavioral_fingerprinting/open_texts.json",
    }
    for key, module in list(sys.modules.items()):
        package = key.split(".")[0]
        if package in PACKAGES and getattr(module, "__file__", None):
            path = Path(str(module.__file__)).resolve()
            paths.add(
                str(
                    path.relative_to(
                        (ROOT.parents[2] / PACKAGES[package] / "src").resolve()
                    )
                )
            )
    return {k: digest(package_file(k)) for k in sorted(paths)}


def prepare() -> None:
    training = read(RESULTS / "training.json")
    files = {str(p.relative_to(ROOT)): digest(p) for p in development_files()}
    packages = dependencies()
    sources = {Path(k).name: v for k, v in {**files, **packages}.items()}
    if any(sources[k] != v for k, v in training["source_sha256"].items()):
        raise ValueError("Training code differs from the worker snapshot")
    MANIFEST.write_bytes(
        encode(
            {
                "base": "ff57dcdf55948403dae197aa5a251b45e0abe95e",
                "checkpoint": training["checkpoint_sha256"],
                "files": files,
                "packages": packages,
                "stage": 1,
                "sealed": True,
                "separation": "Open validation uses P_core and new teacher seeds",
                "decision": "Positive paired lower bound, strict unique identity and retention in every target mode",
            }
        )
    )
    scorer = REF / "evaluate_heldout.py"
    BINDING.write_bytes(
        encode({"claim": CLAIM, "freeze": digest(MANIFEST), "scorer": digest(scorer)})
    )
    (REF / "SHA256SUMS_STAGE2").write_bytes(checksum([BINDING, scorer], REF))
    verify(digest(BINDING), False)


def finish() -> None:
    files = [
        *development_files(),
        MANIFEST,
        RESULTS / "durability.json",
        RESULTS / "compute_cost_receipt.json",
        REF / "SHA256SUMS_STAGE2",
    ]
    (ROOT / "SHA256SUMS").write_bytes(checksum(files, ROOT))
    verify(digest(BINDING))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "finish"))
    if parser.parse_args().phase == "prepare":
        prepare()
    else:
        finish()
    print(digest(BINDING))
