"""Donor identities for the original fitted representations."""

REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
SOURCE = "HuggingFaceTB/SmolLM2-135M"
SEEDS = (101, 211, 307, 401)
BANK = [(d, s) for d in range(6) for s in SEEDS]
STAGES = {"early": 4, "mid": 32, "late": 60, "specialist": 88}
BATCH = 32
