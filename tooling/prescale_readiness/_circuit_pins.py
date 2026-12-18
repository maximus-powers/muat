"""Independent pins for the three circuit studies, including post-freeze records."""

from pathlib import Path

ATOMIC = Path(
    "04_weight_decoding/D_reproduced_medium_experiments/atomic_micro_expert_factorization_and_zero_sgd_routers"
)
PLACEMENT = Path(
    "04_weight_decoding/D_reproduced_medium_experiments/superposition_moe_placement_and_coherent_expert_circuits"
)
SHOOTOUT = Path(
    "04_weight_decoding/E_empirical_large_experiments/flagship_architecture_shootout_dense_nonuniform_circuit_moe"
)
CIRCUITS: dict[Path, dict[str, str]] = {
    ATOMIC: {
        "SHA256SUMS": "271821d8eebc352a144fbea93325c7de4dbeac217b60f01498816c4293cdbdd3",
        "heldout_receipt.json": "ee118d1492ac9388b849c157f9a9582dbf4dfb4dff46160f0e8778f1ecf9d48f",
        "heldout_commitment.sha256": "a9083cf69de937fa4f56cbc917976c5266e3754a83989e26d962c68a29accb3a",
        "heldout_retention_witness.json": "aa47dded6134b9197020187059d61dd8b5857a35895709ee27cf01f46a6e0643",
        "HELDOUT_NOTES.md": "a563e2a89063c3715cd81616d6ce9d31f4676e147ae25c5499e89b121fcb2d34",
    },
    PLACEMENT: {
        "SHA256SUMS": "fa9526579359d3d469075a603f6c871324f54c3484c77d885379539b8ff6dd79",
        "heldout.json.gz": "d6143932baa562f7a5e5e21eb4c791971b6e1db07d925761d0404dbcfb3c0819",
        "heldout.sha256": "1e35391d40802bee2de0a20ff20216c447cd68874538f1ddef3a782836c4b7df",
    },
    SHOOTOUT: {
        "SHA256SUMS": "be17a5c62ff78977d232c441150837e11e33e861b6c8e547cd3e9b1ac60f0a37",
        "stage2_recovery/SHA256SUMS": "107ea452c1b5df8fc5cd175e13c5afbb68c271acf42c81d211345b4162bc9d6a",
        "heldout/claim.json": "dd07afd0a32c7c289c84f148944e0ec2cf4c7d6dee25bda173e4fcb7ae4c8e43",
        "heldout/scores.json": "38cbfe78f1ecc577d95de1a2961a309ee11073651cb3245538d60e9457753323",
        "heldout/commitment.sha256": "adf1d29b68b02ea3a5be2737d2615609652c15177a559a8c1290535a87526d2f",
        "recovery_receipt.json": "f0c17a3f1e3470b3271a91d92d3691866261382b6ca6b52264d858443c35ac94",
    },
}
