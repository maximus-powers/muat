"""Immutable checksum lists and published results, independent of the saved replay."""

from pathlib import Path

COSCALING = Path(
    "04_weight_decoding/C_controlled_small_experiments/coscaling_and_symmetry_stress_matrix"
)
ROUTING = Path(
    "03_behavioral_algebra/E_empirical_large_experiments/label_free_lcb_and_post_emergence_flow"
)
LEXICON = Path(
    "02_behavioral_fingerprinting/E_empirical_large_experiments/cross_tokenizer_dense_observables"
)
SCALING = Path(
    "04_weight_decoding/E_empirical_large_experiments/zero_base_probe_scaling_law"
)
GSVD = Path(
    "04_weight_decoding/E_empirical_large_experiments/coupled_multilayer_gsvd_decoding"
)
GROWTH = Path(
    "04_weight_decoding/E_empirical_large_experiments/routed_block_growth_and_subspace_beam"
)
RECURSION = Path(
    "04_weight_decoding/E_empirical_large_experiments/cross_paradigm_ssm_transformer_and_recursion"
)
PURIFICATION = Path(
    "03_behavioral_algebra/E_empirical_large_experiments/compact_anchor_and_verifier_purification"
)
BRIDGE = Path(
    "04_weight_decoding/E_empirical_large_experiments/orthogonal_1b_8b_bridge_gate"
)
RECOVERY = BRIDGE.with_name("bridge_stage2_function_runner")
RECOVERY_PIN = (5, "2d5080b55fcf4d4939e80a13e0accf32a6af32ee3e7761b4463b8765d6273ea0")

# Each checksum list is pinned by size and digest. Result paths start at results/.
PINS: dict[Path, tuple[tuple[int, str], tuple[int, str], dict[str, str]]] = {
    COSCALING: (
        (17, "a37c321db7e5f24e89a736cb6087ed3bd07844153b142ab46b73fce818816e3f"),
        (5, "6a6afc03e14c95d063d0d4cf2327fcdc3d08757cb2f45dce356f422ecdbf7f06"),
        {
            "heldout/SHA256SUMS": "463a7ba1591922de4e3ef067509500b0061ffd6c4592f071bcfd1925084f6809",
        },
    ),
    ROUTING: (
        (31, "3426b1518892c20b52798aa915fe52504d0513cc6e141f577b2f0396b4e30eab"),
        (5, "2307dc820bd08da09f60652b73fdba2ae3e746290b7e685b238c0e511129e90e"),
        {
            "heldout_summary.json": "2d914e17ce5eae15089abee24eefe10bd8687e21783bf0c1edc7aacc9f41e29a",
            "unseal_start_receipt.json": "9457675bc44f40b51a60f806f71c02564ce88ad683605b77954b19a011b8160a",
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
    GSVD: (
        (95, "df66f12a0d4c5edb744c2a4883958d40bd7b78021cbae00e22c13e90f9f4c9c1"),
        (3, "9835f4e7482d67ba0b0abaa4f278c9a55425f8d599d77ee29ccd455a1c084473"),
        {
            "panel_reuse_scope.json": "86a2e64cd9c059360753ef8e71752a8b41bbe20e4b6fe7988e9d4406f765b88d",
            "heldout.json": "8f62db980eaa4ff90fd9469a3d937f2f803b94dbe0b8a9d03717afcf964e2f21",
        },
    ),
    GROWTH: (
        (21, "f27cf5ba853881a66895f877bae4985b8206861646c5e282a96666929fb7f60f"),
        (5, "9eb62e847ce35cb9ddbfab67ff9edde90bf8efd3b6cb379327ca8e3e06e13554"),
        {
            "heldout_paired_vectors.json": "a738075fad921b8ac1ffa756d6256e095f156c52b3200bfe949a42c2f901b771",
        },
    ),
    RECURSION: (
        (16, "1ab5bf4b258d5e99413b3ce7c07d36130ff859161fabbe3c85c56c3807507109"),
        (5, "c434b1b0eada8bba6a976c57a6aedfde9aa9bdc84b3ceff6566e92353b8ec685"),
        {
            "heldout_paired_vectors.json": "d2051e07f90936a957072f3474f939708393d0a340794e5a94d975928f497dd9",
        },
    ),
    PURIFICATION: (
        (26, "3ac8a0e3d43f05ff23cf18cc6ad9be56a106101b43d133203a3731145578e6f3"),
        (5, "95b80b87a6e79f8c743deb6532a2b4d7f76e6a1bf7c01974c71a61daaf1c32d9"),
        {
            "heldout_paired_orbits.json": "3678ab8c62a79958b39e019a9960fd596415f9c206b2317ae4de96c8f8e637b0",
            "heldout_report.json": "793f49935775dd2ab5548659414d5c046c2d7f1e54ee6bdc8425c34e0788cbdc",
            "blinded_key_audit.json": "7bb8e9f441e52ac3b4a435f021280961735bb409f3fe4b2aa0c2e364b0b5a24f",
            "unseal_receipt.json": "a347141c2044bbaec2f5db3af1918080a653d729665644608abb77c0cce778b3",
        },
    ),
    BRIDGE: (
        (25, "9cbc74f2ff652cf083e77203544da9b26363c285a4eaf9f5d509c21042c9299f"),
        (5, "ab0dcc78ec6a83dc84e757b114bca149c5d4d1b3655ac984896bbf1ae1490511"),
        {
            "heldout_paired_vectors.json": "5ba1697d2131affb7a93716872e145501f008f16edc5cb16bfee6d2cc917956d",
            "heldout_summary.json": "72f8f17676cab8a201d8e968d0f1eedafd259c2de967c6699afd12c109bd0cee",
            "heldout_recovery_receipt.json": "2a9c0a6ae714c742537b158e30cde3b2042bfb16265389efd08289fec4ce5ebe",
            "heldout_report.md": "3592d07e7616535f92f9fc95466668c194fb3ab7ba7b5d12d2ad5957fdc9093a",
        },
    ),
}
