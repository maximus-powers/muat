"""Frozen checksum lists and independent receipt pins for paired studies."""

from pathlib import Path
from typing import NamedTuple


class Pins(NamedTuple):
    development: tuple[int, str]
    scorer: tuple[int, str]
    receipt: str


BOUNDARY = Path(
    "02_behavioral_fingerprinting/C_controlled_small_experiments/active_boundary_probes_and_gauge_canonicalization"
)
POLISH = Path(
    "04_weight_decoding/C_controlled_small_experiments/hypernet_prior_plus_analytic_readout_polish"
)
EXPERTS = Path(
    "04_weight_decoding/C_controlled_small_experiments/shared_dense_growth_vs_compartmentalized_experts"
)
NONLINEAR = Path(
    "04_weight_decoding/C_controlled_small_experiments/nonlinear_superposition_vs_linear_nullspace"
)
FUSION = Path(
    "03_behavioral_algebra/E_empirical_large_experiments/generalist_manifold_denoising_and_fusion"
)
BAKEOFF = Path(
    "04_weight_decoding/D_reproduced_medium_experiments/unstarved_chunked_hypernetwork_bakeoff"
)

LOAD = Path(
    "02_behavioral_fingerprinting/C_controlled_small_experiments/behavioral_superposition_load_meter"
)
TRANSFER = Path(
    "03_behavioral_algebra/E_empirical_large_experiments/cross_architecture_manifold_transfer"
)
SYNTHESIS = Path(
    "04_weight_decoding/E_empirical_large_experiments/clean_slate_dense_transformer_synthesis"
)
EXPANSION = Path(
    "04_weight_decoding/E_empirical_large_experiments/elastic_dense_expansion_and_repacking_1b_8b"
)
RECOVERY = Path(
    "04_weight_decoding/E_empirical_large_experiments/elastic_expansion_stage2_recovery_runner"
)

# The bakeoff receipt only names the two JSON outputs.
BAKEOFF_REPORT = "01d807216bf2dec4b2671d84f1dd9c14bc348ac56b84e727271478c62c3e8628"

PINS = {
    BOUNDARY: Pins(
        (11, "a8a2f9bdf9ee62a4d2f89388350bd8a0562ef52ba1ef50f3036f06a4282250ff"),
        (5, "09a2447b5ac19fb97d4881b7895cc6e1bf0d5f0304525414e4ab856530dd0816"),
        "3a47c2b369be5eae4fea62b51a9eede5347e0411ae170fb9fe8246855664a8cc",
    ),
    POLISH: Pins(
        (14, "c5fadbbe934ebbbc3b8dff3104f99eec61408ab5ca4a6ccc8ca62c62dbc53934"),
        (5, "4ddfe2935670f04b1a9698c28d8df6f9357bc0d3abd484ef31dd515c1501c7c0"),
        "ed8e861e94b2f9efa6f4a34ed0d1ea655fef445f277688e21e1b18bb2f1cca46",
    ),
    EXPERTS: Pins(
        (15, "eb40936fca5e71a01ceb90a879b96647561bad857e859c53b4fa8ef7a3ec53b6"),
        (5, "e6301cb3ddff932de7be795030d5db3418fc2b1d9249a7786b973bec17c9341a"),
        "38cf0ad3074723e7b11693e212e0c9ef28fcdebc3fd4b68f065bc8949f9dd0a5",
    ),
    NONLINEAR: Pins(
        (15, "fb25c18a6c55f754e24e08413697e1f1eb72c04006a04ff59165dc1339d99be4"),
        (5, "c7a75ec6fe4977dd7e5ee1777c524ffb0f446da10229ee260af3eb38cd097775"),
        "d4e85d5c34e6509004b529d26448beeb21c947ab19cacfe46ef2994bb9169836",
    ),
    FUSION: Pins(
        (21, "31ec6930777d0ca1d890f5ea548b63a80d5e3abb2ade89655f480e67cfb8e3ca"),
        (4, "aae850d076db7a3e8f08656353cf566592a98b462dee3e401371f7e423345259"),
        "950ad36903764c1988313ce7efd3d33e26960156d63463ba121cf8ffdef7e335",
    ),
    BAKEOFF: Pins(
        (25, "bab7accac40d0e11368771a03cd32974d432416f1d71c2e6760a8710b20f5c87"),
        (3, "a57a8be8958130c0c1bbb00cbc391b81d9b3b9e5a95654385bf8e2cfecfb8d28"),
        "713b2ea179bb8d08e0437286587b3719c4a39ad1513e68fd7f314932cf74fafc",
    ),
    SYNTHESIS: Pins(
        (28, "8c84d39ea9503b0c32c84a75a319d9cb6c1e33c4d70535ba262170d35fbea54e"),
        (3, "afb5fdc9c7996df236e2517058d564c08e6372fdd159bc326bbcb8c35ff92536"),
        "189aa186d16f5aa11dac4b0e0a3ee3d19baa7ee3d454c8a59b1977fb24008ed8",
    ),
    EXPANSION: Pins(
        (24, "190f602e107753e04058c308871d28ecb2f012a02ce61d5374540fa5343364f8"),
        (4, "2a6ebf8637ef812d3170bcf1574f09439bab213b9770d8f755f8a0c5472730b7"),
        "b5b8e439a921a77a660419e8c672b3a86e436633d453d02c421250c71b699799",
    ),
}


# These studies embed the file map in the manifest instead of SHA256SUMS.
class ManifestPins(NamedTuple):
    entries: int
    manifest: str
    binding: str
    receipt: str


MANIFEST_PINS = {
    LOAD: ManifestPins(
        17,
        "d26c95d72f5a53c31e88ca33658b88023255f32e341a429ceda3c59d9d6ebf33",
        "32e5443e940b101e1155c6db28373abab84f64aa23951f9a57a25eac45d0672b",
        "0ff562cfb94b552f22b05070072142d452dbb934d8e17cdf2d5fda5a8e909c08",
    ),
    TRANSFER: ManifestPins(
        21,
        "0979810780382c3f12b8141f19fdf8c7ef6c5725fcd936a62bdc682b979a0bea",
        "3a243b566ebb749f8598521d0c1d05803f3b1b00dc0c5151ade16151754d1d1b",
        "5a73c4af99a16ef73b2206f76fcfac4d0cf32f4e49b2eedf0e5bcac0475ea62b",
    ),
}
RECOVERY_PIN = (11, "90906386eb676955ecbffc62be2ba211c5e8733cd114c3e87f5a9cd02700a66d")
RECOVERY_RECEIPT = "64e6607fd136a1ae737ab378dc576d63ecb8ee6a4f8696ce713cca7b55d659f6"
ORIGINAL_BINDING = "73116c096c3fbd2a29409df7706c830694a8154003fad422fb4eba1305e79fb5"
RECOVERY_BINDING = "6b93fc2a913ecf8a05543665f1a0886f6dcc067d0294b42b18d9b0543d896adc"
RECOVERY_REFERENCE = "human:recovery:ba448c22-72a2-4165-921b-ec8b99913400"
