"""Immutable checksum lists and published results, independent of the saved replay."""

from pathlib import Path

COSCALING = Path(
    "04_weight_decoding/C_controlled_small_experiments/coscaling_and_symmetry_stress_matrix"
)
LEXICON = Path(
    "02_behavioral_fingerprinting/E_empirical_large_experiments/cross_tokenizer_dense_observables"
)
SCALING = Path(
    "04_weight_decoding/E_empirical_large_experiments/zero_base_probe_scaling_law"
)
# Each checksum list is pinned by size and digest. Result paths start at results/.
PINS: dict[Path, tuple[tuple[int, str], tuple[int, str], dict[str, str]]] = {
    COSCALING: (
        (17, "a37c321db7e5f24e89a736cb6087ed3bd07844153b142ab46b73fce818816e3f"),
        (5, "6a6afc03e14c95d063d0d4cf2327fcdc3d08757cb2f45dce356f422ecdbf7f06"),
        {
            "heldout/SHA256SUMS": "463a7ba1591922de4e3ef067509500b0061ffd6c4592f071bcfd1925084f6809",
        },
    ),
    LEXICON: (
        (36, "03fda16fe915cc3836247eae25a7de889a80449e855e6454e0d36bfa10af69b9"),
        (5, "f4af771585a5515e7a07a2abc73d95e9bf5f390e2531e556cc77a142938e8580"),
        {
            "heldout_receipt.json": "c390d3032be927fe365b4b7008b933a3ee9f20d012887439b2936991934b9f03",
            "heldout_summary.json": "648ed5b38ac50bec79ed6328c557f386f5d15274943c088185aa367e284dc0ed",
            "unseal_start_receipt.json": "3b14d4f9f6003ac1e2e29a864d0674ed1f83ca3e44b8f345ce294f57f95cab14",
        },
    ),
    SCALING: (
        (15, "276e00411bcbb9e449764a3a005256717a3e0c48a3698eb0b467e1b5d6066d7a"),
        (5, "c5903540f731d08887106dd7a39559366a0ae42671fcca910387466c1c92fd0f"),
        {
            "confirmation.json": "4bc69c230315afbeb7c6886e11edb811f31f772fc6fb0f62279fdb398f4866bb",
            "heldout_summary.json": "e106c7453376bc3c8cc64a98fa425148b67c2959283191ac0ad3c8a4c2e7363f",
            "unseal_start_receipt.json": "fac036297317184ded1ae03b0ca2fe26143d744933686270c8146455da3ec2a3",
        },
    ),
}
