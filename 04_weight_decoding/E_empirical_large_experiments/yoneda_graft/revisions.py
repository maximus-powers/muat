"""Fixed inputs shared by the micro-gate, extraction caches and full study."""

import hashlib
import json
from pathlib import Path

ATLAS_ROSTER_SHA256 = "3636b4ea7c472ab5497626b9fe31a6641902799a8af02c67be5c49e796fc3630"
ATLAS_ROSETTA_META_SHA256 = (
    "c0d0a4ad1b0247b2d97679ec789ae4687d6360b8d5b0d81cc0643f9a2a28693c"
)
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
PINNED_REVISIONS = {
    "Qwen/Qwen2.5-3B-Instruct": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
    "Qwen/Qwen2.5-3B": "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b",
    "unsloth/Llama-3.2-3B-Instruct": "006f5dcd1393c3add266de40994ba96225e9689d",
    "BAAI/bge-large-en-v1.5": "d4aa6901d3a41ba39fb536a557fa166f842b0e09",
    "thenlper/gte-large": "4bef63f39fcc5e2d6b0aae83089f307af4970164",
    "intfloat/e5-large-v2": "f169b11e22de13617baa190a028a32f3493550b6",
    "google/vit-base-patch16-224": "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3",
    "google/siglip-base-patch16-224": "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
    "microsoft/resnet-50": "34c2154c194f829b11125337b98c8f5f9965ff19",
    "facebook/dinov2-base": "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
    "openai/whisper-small": "973afd24965f72e36ca33b3055d56a652f456b4d",
    "facebook/wav2vec2-base-960h": "22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
    "MIT/ast-finetuned-audioset-10-10-0.4593": (
        "f826b80d28226b62986cc218e5cec390b1096902"
    ),
}


def verify_roster(root: Path) -> None:
    raw = (root / "roster.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != ATLAS_ROSTER_SHA256:
        raise ValueError("Unexpected atlas roster digest")
    roster = json.loads(raw)
    for repo in PINNED_REVISIONS.keys() & roster.keys():
        if roster[repo]["revision_sha"] != PINNED_REVISIONS[repo]:
            raise ValueError(f"Atlas revision mismatch for {repo}")


def fingerprint(media_sha: str) -> str:
    inputs = {
        "models": PINNED_REVISIONS, "wikitext": WIKITEXT_REVISION,
        "manifest": ATLAS_ROSETTA_META_SHA256, "roster": ATLAS_ROSTER_SHA256,
        "media": media_sha,
    }
    sha = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode())
    for path in sorted(Path(__file__).parent.glob("*.py")):
        sha.update(path.name.encode())
        sha.update(path.read_bytes())
    return sha.hexdigest()
