"""Write only the sibling binding and its inventory."""

from verify_recovery import BOUND, HERE, SUMS, binding, check, checksums, frozen

if __name__ == "__main__":
    check(
        not list(frozen.RESULTS.glob("heldout_*")) and not (HERE / "results").exists(),
        "Already exported",
    )
    contract = binding()
    BOUND.write_text(frozen.canonical(contract))
    SUMS.write_text(checksums(contract))
