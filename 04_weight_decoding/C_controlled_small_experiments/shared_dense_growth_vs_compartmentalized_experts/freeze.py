"""Record validation selection and commit all source and data identities."""

from analysis import POLICY, encode, metrics, read, report, select, summary
from measure import collect, load_models, runtime
from score_frozen import (
    BINDING,
    MANIFEST,
    RESULTS,
    ROOT,
    SCORER,
    binding,
    inventory,
    pack,
    verify,
)
from tasks import development, edges


def main() -> None:
    if BINDING.exists() or any(RESULTS.glob("heldout_*")):
        raise FileExistsError("Existing freeze or results")
    vectors = collect(load_models(), development()[2])
    choices = select(metrics(vectors))
    result = summary(vectors, choices)
    (RESULTS / "validation_paired_vectors.json").write_bytes(pack(vectors))
    (RESULTS / "validation_summary.json").write_bytes(encode(result))
    (RESULTS / "validation.md").write_bytes(report(result, "Validation"))
    manifest = dict(
        policy=POLICY,
        selection=choices,
        training=read(RESULTS / "training.json"),
        runtime=runtime(),
        split=dict(
            fit_edges=edges(0),
            validation_edges=edges(1),
            reserved_outer_minus_inner_modulo_eight=[4, 5],
            reserved_primitive_indices=[28, 29, 30, 31],
            reserved_log_offset=6,
        ),
        status="Development frozen. Stage 2 remains sealed.",
    )
    MANIFEST.write_bytes(encode(manifest))
    (ROOT / "SHA256SUMS").write_bytes(inventory(ROOT))
    BINDING.write_bytes(encode(binding()))
    (SCORER / "SHA256SUMS_STAGE2").write_bytes(inventory(SCORER))
    verify()


if __name__ == "__main__":
    main()
