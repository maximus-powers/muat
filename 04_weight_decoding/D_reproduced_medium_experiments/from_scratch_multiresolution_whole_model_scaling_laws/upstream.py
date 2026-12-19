"""Stage hash-checked reference modules on the private development volume."""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlopen

from metrics import check, sha

REVISIONS = {
    "ghn3": "b3289ac20dc151da49913d638b56656002cab213",
    "pdiff": "0ecca89fe6cdf4faaecad7d563c5e70d7c2a3d36",
}
PINS = {
    "graphormer.py": "e01ba0ecb326741051ff079eb459d2d4937cf72e268b75f7ef984ee8bac9b51d",
    "model/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "model/denoiser.py": "0e004a5f44e20d1412591a5de9d297175dc8d05f8d10de2c0051ed98c1739420",
    "model/diffusion.py": "a202cdf053a2606b0715a17ab443bcf70e13dbec4031d7c69528d0af77510018",
    "model/pdiff.py": "07b663cac0f1c66b49335a5968bff3ca024487b4f41eda2ec3a44e0c47a88d2a",
}


def fetch(dest: Path) -> None:
    for name, pin in PINS.items():
        if name.startswith("model/"):
            repo = "NUS-HPC-AI-Lab/Neural-Network-Diffusion"
            path = REVISIONS["pdiff"] + "/" + name
        else:
            repo = "SamsungSAILMontreal/ghn3"
            path = REVISIONS["ghn3"] + "/ghn3/" + name
        with urlopen(
            f"https://raw.githubusercontent.com/{repo}/{path}", timeout=60
        ) as response:
            raw = response.read()
        check(sha(raw) == pin, "Reference file changed")
        file = dest / name
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_bytes(raw)


if __name__ == "__main__":
    fetch(Path("/study/upstream"))
