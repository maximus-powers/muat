"""Bind open evidence and the independently executable scorer."""

from reporting import summarize
from score_frozen import (
    BINDING,
    RESULTS,
    ROOT,
    SCORER,
    binding_record,
    checksums,
    encode,
    inventory,
    read,
    sources,
    stage_files,
)


def freeze() -> None:
    fit = read(RESULTS / "fit.json")
    manifest = {
        "checkpoint": fit["checkpoint"],
        "torch": fit["torch"],
        "sources": inventory(),
        "base": "ff57dcdf55948403dae197aa5a251b45e0abe95e",
        "splits": ["P_core", "P_fit", "P_select", "G_cov", "G_cal"],
        "validation_seed": 35881,
        "sealed": True,
    }
    (RESULTS / "dev_freeze_manifest.json").write_text(encode(manifest))
    (RESULTS / "summary.json").write_text(
        encode(summarize(read(RESULTS / "validation.json"), False))
    )
    (ROOT / "SHA256SUMS").write_text(checksums(sources()))
    BINDING.write_text(encode(binding_record()))
    (SCORER / "SHA256SUMS_STAGE2").write_text(checksums(stage_files()))


if __name__ == "__main__":
    freeze()
