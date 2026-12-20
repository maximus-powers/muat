"""Independent inventory and export digests for weight-decoding 1.1.0 and 1.2.0."""

from pathlib import Path

PRODUCT_KEYS = Path(
    "04_weight_decoding/E_empirical_large_experiments/triton_cuda_sublinear_ultra_circuit_engine_and_vllm_plugin"
)
HYPERNETWORK = Path(
    "04_weight_decoding/E_empirical_large_experiments/omnimodal_160k_universal_behavioral_hypernetwork"
)
WHOLE_MODEL = Path(
    "04_weight_decoding/D_reproduced_medium_experiments/from_scratch_multiresolution_whole_model_scaling_laws"
)
CIRCUIT_SYNTHESIS = Path(
    "04_weight_decoding/E_empirical_large_experiments/zero_gradient_circuit_synthesis_and_seams"
)
SOURCE_DIGEST = "f1bd44a319b01f58d2fbcd9c763aa14a184bfb394c546b588a2853c2972a5f75"
SYNTHESIS_SOURCE_DIGEST = (
    "c9af80523b0f86e60d0eb3ce5ab67da2f8a70873121ea7984e0065410d8f6cd3"
)
DECODING_STUDIES = {
    PRODUCT_KEYS: {
        "SHA256SUMS": "7af214a4e0349b3fc1129e1c5b372ddd59e2e721945d457e711e17f8e3e2af67",
        "heldout.json.gz": "c0bb8bc6580b20da23d49d04fd97076b351aaf73bd9ce918fffe193c2d6f87f8",
        "heldout.sha256": "65acc83d868a3ab01a65ab4302679adc8b620ba2ae80a817f80212d40dbf9036",
    },
    HYPERNETWORK: {
        "SHA256SUMS": "270957c532eafe5df4ae9240b1c7e88486334a2a3da0c958817f0848d08ceb4d",
        "heldout.json.gz": "1ca00b84f2130a33febd4bcfa8378b7afdb625ed10fb06cab4f646e6680b9c8e",
        "heldout.sha256": "a1e22ce8548d0edad7371e625058081020cb8a737f818f63ac007463477f2ae0",
    },
    WHOLE_MODEL: {
        "SHA256SUMS": "47c0308ad6925f469feacbfc8a29ca755c5ef2fbb0927b7faa107f8541a90317",
    },
    CIRCUIT_SYNTHESIS: {
        "SHA256SUMS": "2638fbab17821f8a34bd466a9eb90098ec7201f7a55591605a001f5bd4af2464",
    },
}
