"""Prepare a development binding using a fresh, read-only volume reader."""

import modal

from analysis_plan import summary
from cloud import IMAGE, RO
from score_frozen import (
    BINDING,
    BOUND,
    MANIFEST,
    RESULTS,
    SUMS,
    all_files,
    binding,
    checksums,
    hashes,
    read,
    report,
    sources,
    stage_files,
    verify,
)
from storage import PINS, canonical, packages

app = modal.App("muat-trust-region-inventory")


@app.function(
    image=IMAGE,
    volumes={"/vol": RO},
    timeout=1800,
    cpu=4,
    serialized=True,
    single_use_containers=True,
    retries=0,
)
def collect() -> dict[str, str]:
    from storage import inventory

    RO.reload()
    return inventory()


if __name__ == "__main__":
    if list(RESULTS.glob("heldout_*")):
        raise ValueError("Export present")
    stats = summary(read(RESULTS / "validation_paired_vectors.json"))
    (RESULTS / "validation_summary.json").write_text(canonical(stats))
    (RESULTS / "validation_report.md").write_text(report(stats))
    with app.run(environment_name="main"):
        call = collect.spawn()
        print(call.object_id, flush=True)
        files = call.get()
    MANIFEST.write_text(
        canonical(
            {
                "sources": hashes(sources()),
                "selected": stats["selected"],
                "volume": files,
                "models": PINS,
                "packages": packages(),
            }
        )
    )
    BINDING.write_text(canonical(binding()))
    BOUND.write_text(checksums(stage_files()))
    SUMS.write_text(checksums(all_files()))
    verify()
