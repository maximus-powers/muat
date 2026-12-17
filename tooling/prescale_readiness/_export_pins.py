"""Independent pins for the upstream harness exports and their offline scorers."""

from pathlib import Path
from typing import NamedTuple


class Export(NamedTuple):
    inventory: str
    payload: str
    sha256: str
    anchor: tuple[str, str] | None = None


ROUTING = Path(
    "03_behavioral_algebra/E_empirical_large_experiments/label_free_lcb_and_post_emergence_flow"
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
CROSS_FAMILY = Path(
    "03_behavioral_algebra/E_empirical_large_experiments/cross_family_llm_synthesis"
)
FUSION = Path(
    "03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion"
)
SYNTHESIS = Path(
    "04_weight_decoding/E_empirical_large_experiments/clean_slate_dense_transformer_synthesis"
)
EXPANSION = Path(
    "04_weight_decoding/E_empirical_large_experiments/elastic_dense_expansion_and_repacking_1b_8b"
)
TRUST = Path(
    "04_weight_decoding/E_empirical_large_experiments/trust_region_repacking_and_superposition_net2wider_1b_3b"
)
OBS = Path(
    "04_weight_decoding/D_reproduced_medium_experiments/second_order_obs_streaming_tree_compiler"
)
CONES = Path(
    "03_behavioral_algebra/E_empirical_large_experiments/frontier_scale_deltas_and_cot_trajectory_cones"
)
HUB = Path(
    "03_behavioral_algebra/E_empirical_large_experiments/wild_hub_1k_stratified_ingestion_and_decontamination"
)
WILD_ATLAS = Path(
    "02_behavioral_fingerprinting/E_empirical_large_experiments/wild_hub_10k_atlas_and_isotropic_rosetta"
)
FUSED = Path(
    "04_weight_decoding/E_empirical_large_experiments/fused_gauss_seidel_obs_compiler_ablation_1b_3b"
)
VOCABULARY = Path(
    "04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_a_frozen_vocab_3b_8b_unmodified_harness"
)
BLUEPRINT = Path(
    "04_weight_decoding/E_empirical_large_experiments/pareto_pilot_track_b_superposition_custom_blueprint_unmodified_harness"
)
TIKHONOV = Path(
    "02_behavioral_fingerprinting/D_reproduced_medium_experiments/tikhonov_shrinkage_rosetta_and_per_benchmark_harvester"
)

EXPORTS = {
    ROUTING: Export(
        "61863b83191d678e0195a6b7c50401d857e0c9fcf4516eabe28766b25964adcf",
        "results/heldout.json",
        "16f14560f67db698b1effed6cb46dbbb9042597836c5d59effbe857146d74a8f",
    ),
    GSVD: Export(
        "bcf25595d37a5d9c064029c7c6c9106f764f481f2b017f42163976c62dc786e8",
        "results/heldout.json",
        "5beedadc949d71b9aff71784740746f4b8d6c076c7ff1eaa76a5d23e9748104e",
    ),
    GROWTH: Export(
        "7e1ebd649109d32cc4b04772553c19f878ac32a8cb5e50fcacafd393ae6e7e55",
        "results/heldout.json",
        "9d99acc65ad9da280bdc0cd9c0b0b818cc6eab9bb00e5ae955a91257b7a48851",
    ),
    RECURSION: Export(
        "c0383ac7f7da1809468c1c7db8b499c32cb2400949654f55f8c30470d254105a",
        "results/heldout.json",
        "923f3237809c58220fadbaa55177a1b0d324f1a1dc5a12d44cf91e8f3831a6ca",
    ),
    PURIFICATION: Export(
        "d26cf1c6516126138b69395a523b1aafa27c4c08434442ee8a152846ea0ff9ad",
        "results/heldout.json",
        "1107026cd2e1dbcb08c7645c9be79e84e8ecf24c4cf63691d2cec3030905efa8",
    ),
    BRIDGE: Export(
        "575db90f65ad4d2e382785940b8782b487fa25511303639226907afa0c354813",
        "results/heldout.json",
        "06d82955940dfd5989fa3363a7fc1bbda7e2a235e1bf7e17f03a75cf266156dd",
    ),
    CROSS_FAMILY: Export(
        "53cbf2f0fea075bf64133b91e75088bd3d64d3bc5b279167ba603e74c21d17dc",
        "results/heldout.json",
        "fb8bd2ceda682da58807ac04bba27306a5a93a62d506fd294cb733ef59cc49bb",
    ),
    FUSION: Export(
        "b8f9aa9368f51e389851e795bcb54dcf32e60ee5735513d57f8edddbf468642e",
        "results/heldout_receipt.json",
        "4b204f1b30668891d801485a4a9564e8bc06f23ece6700db35df33421e4cbf3e",
    ),
    SYNTHESIS: Export(
        "94aa595072b43c3de2d8edf97bcdbdc4d62966fccb345f61ed0588ec87284347",
        "results/heldout_receipt.json",
        "0b2417c7fec1f0eeb891c4960b6331d130e01e4862c7a7e4898eb27e2010f717",
    ),
    EXPANSION: Export(
        "44f087286510ddb8ddd9c1191fb7ab3c8a92b69583cc19d14f3a3aa0408c5d44",
        "results/heldout_receipt.json",
        "94cae57bc6c4bbd8ca2282de2f72b1b708e2b58db772ede1b7eabdcce3084010",
    ),
    TRUST: Export(
        "2fdcd6f0c749f40f13c1730344cfaa6a83f6cf77fd6da9da8a2489f452a12ea3",
        "results/heldout_receipt.json",
        "f90d82b5a679ced894d859743751bc90e414591a726afa1c9d6ff615abc3c088",
    ),
    OBS: Export(
        "a637ffce448ab4a6178ac52928de670e7ff5693455ac9c7de8b68ec05cc674b7",
        "results/heldout_receipt.json",
        "2c1654bd888b4d6ad6e461bfc82e3af3b1cdef48fb503bff5d0d130b27f461d5",
        (
            "results/heldout_commitment.sha256",
            "2c1654bd888b4d6ad6e461bfc82e3af3b1cdef48fb503bff5d0d130b27f461d5",
        ),
    ),
    CONES: Export(
        "f32994390328d1647641df01d6fead2067398a76611a7e3e003ed63dc8ac9745",
        "results/heldout.json",
        "255e0065bc7fa5692f8c7dcf97a38297c60972564f2544787e0002dac4715b25",
        (
            "results/heldout_commitment.sha256",
            "255e0065bc7fa5692f8c7dcf97a38297c60972564f2544787e0002dac4715b25",
        ),
    ),
    HUB: Export(
        "8c699bac2f5d66d78b823fa102a2b5fb3cfe255601d643c87ee2b033f09e38e6",
        "results/heldout.json",
        "bb5bbd83841cd7f264e70f04172eeab2b535a166782c376905d2eb3351fbcf7c",
        (
            "heldout_commitment.sha256",
            "277aabb1cc1e937b7de331361370df1a1df2f27d944318e7b737956575db0c6a",
        ),
    ),
    WILD_ATLAS: Export(
        "570473c1e152a558a8de43a670bd90a896987999eb2bc1a38a75476b2b184eab",
        "heldout/heldout_receipt.json",
        "ffd3b00ed28ee3fa669f048ed7cd4636e7523941f6bfa7c88e62f88ab14fe30c",
        (
            "heldout_commitment.sha256",
            "6014b6def6fb0cb4772d1f447274c11a8d54b18d0ed8fff1134720a46449ea92",
        ),
    ),
    FUSED: Export(
        "7e01252f570b4c83f6740ac861cf284c05a64608877bb9c0c2a3022bfb91c893",
        "results/heldout.json",
        "8c55f3de873a1165481c618ac29536f68176b4095e16b0e8c88bec737fa1234a",
        (
            "results/heldout_commitment.sha256",
            "8c55f3de873a1165481c618ac29536f68176b4095e16b0e8c88bec737fa1234a",
        ),
    ),
    VOCABULARY: Export(
        "ea6341ef134271aea943642061399e4fceb34991ef2d2b3a936dfe0920f96407",
        "results/stage2/measurements.json",
        "599bb91bc89e25ff3472f5e905685c8099a21d3d694c8d29efabf1318449e8a4",
        (
            "heldout_commitment.sha256",
            "e4357afa6e62d586369e635b99b8777ee74499a8b7c5c571b5ddae96a6455925",
        ),
    ),
    BLUEPRINT: Export(
        "a8c0229eb32df67f33e48715f4d65c811d369e7436b715542902f8e6de12f9c8",
        "results/stage2/measurements.json",
        "ec8e393e0afa57004a7a16225dd6535a05b753803f9fc8c1a7ba98af28c0bfdc",
        (
            "heldout_commitment.sha256",
            "b1acec879e15a7aa7e87e1b72fddedbb052fc8549f2603fe435b71c47537705e",
        ),
    ),
    TIKHONOV: Export(
        "2a0ece092cb0a88131146c2bfafce0c71e0e5db1c53a56b928a7ce8134fb97f1",
        "heldout/heldout_receipt.json",
        "3a930ea992a11da3ff965e201d5fd8fefe5b049ef885ed700a1d15f405471a36",
        (
            "heldout_commitment.sha256",
            "f4904633161af69928441f32d8141e247d4e2c3cfb12e095de579dc561285eb7",
        ),
    ),
}
