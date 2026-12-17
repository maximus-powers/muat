"""Set up an isolated checkout of AHA and its public practice data."""

import argparse
import hashlib
import subprocess
from pathlib import Path
from urllib.request import urlopen

REVISION = "dea0e1afe31867c54bbd8f3de0c1a2919e90791a"
UPSTREAM = "https://github.com/Eppy-EpHard/AHA.git"
PRACTICE = "https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math/practice/"
DIGESTS = {
    "gsm8k_train": "06d0dd560a908c2c2883bfb7d27ab55a87b213ff0d625f5cd734836aeac9a3e5",
    "math_train": "abe7982b4d8c98394fe185fb152568a2c784a4157a75fe42b9c01857e71f0c6e",
}


def verify(root: Path) -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True)
    if head.strip() != REVISION:
        raise ValueError(f"Expected AHA revision {REVISION}")
    subprocess.run(
        [
            "git",
            "diff",
            "--quiet",
            "HEAD",
            "--",
            "src",
            "data/splits.json",
            "scripts",
            "configs",
        ],
        cwd=root,
        check=True,
    )
    for name, digest in DIGESTS.items():
        data = (root / "data/practice" / f"{name}.jsonl").read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Changed practice file: {name}")


def prepare(root: Path) -> None:
    if not root.exists():
        subprocess.run(
            ["git", "clone", "--no-checkout", UPSTREAM, str(root)], check=True
        )
        subprocess.run(["git", "checkout", "--detach", REVISION], cwd=root, check=True)
    if not (root / ".git").is_dir():
        raise ValueError("Use an empty location or an existing AHA checkout")
    practice = root / "data/practice"
    practice.mkdir(parents=True, exist_ok=True)
    for name, digest in DIGESTS.items():
        path = practice / f"{name}.jsonl"
        if not path.exists():
            with urlopen(PRACTICE + path.name, timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected upstream bytes for {name}")
            path.write_bytes(data)
    verify(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    prepare(parser.parse_args().checkout)
