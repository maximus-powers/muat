"""Independent commitments to the atlas and its downstream confirmation."""

from pathlib import Path

HUB_ATLAS = Path(
    "02_behavioral_fingerprinting/E_empirical_large_experiments/full_hub_160k_behavioral_and_superposition_atlas"
)
FLAGSHIP = Path(
    "04_weight_decoding/E_empirical_large_experiments/flagship_pareto_breaker_open_weight_suite"
)
OMNIMODAL = {
    HUB_ATLAS: {
        "SHA256SUMS": "d448efae07243ecda95e1758f36e7471e1fb9fde47aef5d383902521f626fbd2",
        "heldout.json": "cb264e873d6e20195158c1dd646555ff7dc021a6bb390701ee54ae01919e2fe9",
        "heldout.sha256": "28437dce01b569f355bff283857cf9c2ad974f55ade878d760488121110de178",
    },
    FLAGSHIP: {
        "SHA256SUMS": "2593741b78cba0216883a370d9d4263e5edd68cfc4877c50ebc922176fb8f5f0",
        "heldout.json.gz": "518832b14e2d1eec99627f4cff745f33372a6d7549cdf8b9133cc483a18230e4",
        "heldout.sha256": "860168e8d45957b02dd978cc01873e43d3301a186de8d44c4b97f8874b31e20c",
    },
}
