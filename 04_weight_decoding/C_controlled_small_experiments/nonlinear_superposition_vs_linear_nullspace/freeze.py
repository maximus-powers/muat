"""Seal completed development records and bind the separate scoring package."""

from score_frozen import ROOT, STAGE, RESULTS, checksums, digest, encoded, read, require
from stage2_scorer.evaluate_heldout import LOCK, MIN_FREE
from development import STATE


def freeze() -> None:
    require(
        not LOCK.exists() and not any(RESULTS.glob("heldout_*")),
        "Claim or result exists",
    )
    manifest = RESULTS / "dev_freeze_manifest.json"
    require(
        digest(STATE) == read(manifest)["state_sha256"]
        and STATE.stat().st_size < 30 * 1024**2,
        "State mismatch",
    )
    sums = ROOT / "SHA256SUMS"
    sums.write_text(checksums(ROOT))
    binding = dict(
        lock=str(LOCK),
        retries=0,
        minimum_free_bytes=MIN_FREE,
        manifest_sha256=digest(manifest),
        development_sums_sha256=digest(sums),
        scorer_sha256=digest(STAGE / "evaluate_heldout.py"),
    )
    (STAGE / "scorer_binding.json").write_text(encoded(binding))
    (STAGE / "SHA256SUMS_STAGE2").write_text(checksums(STAGE, True))


if __name__ == "__main__":
    freeze()
