"""Exercise the public replay CLI on artificial counts. No Modal or prompts."""

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

from contrasts import METHODS, summarize
from score_frozen import HERE, KEY, digest, encode


def exercise() -> None:
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp)
        auth = "human:00000000-0000-4000-8000-000000000001"
        rows = {
            rec: {
                method: {
                    "families": [
                        [1, 2, 3, 4, 2] if method == "dynamic" else [1, 2, 2, 2, 1]
                        for _ in range(32)
                    ],
                    "ppl_ratio": 1.0,
                    "bug_margin": 0.0,
                }
                for method in METHODS
            }
            for rec in ("2", "4")
        }
        receipt = {
            "key": KEY,
            "authorization": auth,
            "binding": digest(HERE / "scorer_binding.json"),
            "input": "in-synthetic:123-0",
        }
        for name, value in (("measurements", rows), ("summary", summarize(rows, 32))):
            blob = encode(value)
            (base / (name + ".json")).write_bytes(blob)
            receipt[name] = hashlib.sha256(blob).hexdigest()
        (base / "receipt.json").write_bytes(encode(receipt))
        cmd = [
            sys.executable,
            "-S",
            str(HERE / "score_frozen.py"),
            "--heldout",
            str(base),
            "--human-authorization",
            auth,
        ]
        subprocess.run(cmd, check=True)
        (base / "summary.json").write_text("{}")
        receipt["summary"] = digest(base / "summary.json")
        (base / "receipt.json").write_bytes(encode(receipt))
        if subprocess.run(cmd, check=False, capture_output=True).returncode == 0:
            raise ValueError("accepted forged summary")


if __name__ == "__main__":
    exercise()
