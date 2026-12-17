"""Locate only the pinned study helpers in a checkout or a plain archive."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOMAIN = ROOT.parents[1]
ATLAS = (
    DOMAIN / "E_empirical_large_experiments/wild_hub_10k_atlas_and_isotropic_rosetta"
)
INGEST = (
    DOMAIN.parent
    / "03_behavioral_algebra/E_empirical_large_experiments/wild_hub_1k_stratified_ingestion_and_decontamination"
)
SCENES = ROOT.parent / "multimodal_rosetta_stone_and_relational_atlas"
sys.path.extend(map(str, (ATLAS, INGEST, SCENES)))
