"""Git-free synthetic receipts and replay without invoking any panel renderer."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import sys
from analysis_plan import METHODS, AE, LINE, MID, Row
from score_frozen import BINDING, RESULT, artifacts, check, sha


def synthetic() -> list[Row]:
    return [
        dict(
            family=f"{d}.{f}",
            composite=d >= 6,
            donors=[int((j + i) % 4 == 0) for j in range(24)],
            same=[0] * 24,
            correct={k: int(i % 2) for k in METHODS},
            kl={AE: 0.1, LINE: 0.4, MID: 0.2},
        )
        for d in (*range(5), 6, 7, 8, 9)
        for f in range(12, 20)
        for i in range(12)
    ]


def main() -> None:
    choice = check()["choice"]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for inventory in (Path("SHA256SUMS"), Path("stage2_scorer/SHA256SUMS_STAGE2")):
            for row in inventory.read_text().splitlines():
                source = Path(row.split("  ", 1)[1])
                (root / source).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, root / source)
        data = artifacts(
            synthetic(), choice, sha(BINDING), "0" * 64, {"synthetic": "true"}
        )
        for k, v in data.items():
            (root / RESULT / k).write_bytes(v)
        if (root / ".git").exists():
            raise RuntimeError("git present")
        command = [sys.executable, "-S", "score_frozen.py", "replay", "--verify"]
        subprocess.run(command, cwd=root, check=True)
        summary = json.loads(data["heldout_summary.json"])
        if abs(summary["contrasts"]["C"]["estimate"] - 0.1) > 1e-10:
            raise AssertionError("wrong synthetic sign")
        (root / RESULT / "heldout_summary.json").write_text("{}")
        if subprocess.run(command, cwd=root, capture_output=True).returncode == 0:
            raise AssertionError("tamper accepted")
        print(
            "Synthetic replay and tamper rejection passed. No real claims or held-out rendering."
        )


if __name__ == "__main__":
    main()
