"""Single-use coordinator. No launch occurs on import or during verification."""

from __future__ import annotations
import hmac
import json
import os
from pathlib import Path
from typing import Any
from metrics import ARMS, Row, need, pack, sha
from score_frozen import SCOPE, hexid, verify

AUDIT = "muat-study49-independent-audit"
PRODUCTION = "muat-study49-stage2-prod-vol"
SOURCE = "muat-study49-omnimodal-160k-hypernet-vol"
TOKEN = "human:88988207-ed6b-428e-923a-8d3985c20ef1:" + SCOPE
STEPS = (
    "claim.json",
    "reservation.json",
    "run.json",
    "outputs.json",
    "commitment.json",
)
WORKERS = 12


def state(base: Path) -> str:
    names = {p.name for p in base.iterdir()}
    need(
        names == set(STEPS[: len(names)])
        and len(names) <= 5
        and all(p.is_file() and not p.is_symlink() for p in base.iterdir()),
        "invalid custody state",
    )
    return "/".join(str(int(s in names)) for s in STEPS)


def authorize(token: str, binding: Row, decision: Row) -> None:
    need(
        hmac.compare_digest(token.encode(), TOKEN.encode())
        and binding.get("scope") == SCOPE,
        "human grant",
    )
    need(
        decision.get("status") == "independent-pass"
        and decision.get("binding") == binding
        and decision.get("scope") == SCOPE,
        "independent review",
    )
    need(hexid(decision.get("targets_sha256", "")), "sealed target identity")


def advance(base: Path, vol: Any, index: int, body: Row) -> None:
    vol.reload()
    need(state(base).split("/") == ["1"] * index + ["0"] * (5 - index), "out of order")
    p = base / STEPS[index]
    raw = pack(body)
    with p.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    vol.commit()
    vol.reload()
    need(p.read_bytes() == raw, "custody readback")


def aggregate(rows: list[Row]) -> Row:
    totals: Row = {}
    for task, width in enumerate((2, 128, 2, 1024)):
        key = str(task)
        pieces = [r["panels"][key] for r in rows if key in r["panels"]]
        n = sum(p["n"] for p in pieces)
        need(n > 0 and (task != 0 or n == 22550), "panel count")
        total = sum(p["ss"] for p in pieces)
        center = sum(
            sum(col) ** 2 / n for col in zip(*(p["sum"] for p in pieces), strict=True)
        )
        totals[key] = {}
        for name in ARMS:
            err = sum(p["arms"][name]["sse"] for p in pieces)
            cosine = sum(p["arms"][name]["cosine_sum"] for p in pieces) / n
            totals[key][name] = dict(
                n=n,
                mse=err / (n * width),
                r2=1 - err / (total - center)
                if n > 1 and total - center > 1e-9
                else None,
                cosine=cosine,
            )
    pack(totals)
    return totals


def launch(grant: str) -> None:
    import modal
    from dispatch import image as base_image

    image = base_image.env({"PYTHONPATH": "/out/runtime"})
    binding = verify()
    need(hmac.compare_digest(grant.encode(), TOKEN.encode()), "human grant")
    app = modal.App("muat-study49-confirmation")
    output = modal.Volume.from_name(PRODUCTION)
    audit = modal.Volume.from_name(AUDIT)
    trained = modal.Volume.from_name(SOURCE)
    registry = modal.Dict.from_name("muat-study49-single-use", create_if_missing=True)
    mounts: Any = {"/out": trained.read_only(), "/audit": audit.read_only()}

    @app.function(
        image=image,
        gpu=["L40S", "L4"],
        min_containers=12,
        max_containers=12,
        retries=0,
        timeout=1800,
        volumes=mounts,
        serialized=True,
    )
    def score(index: int, pin: str, inventory: str) -> Row:
        import subprocess
        import os
        from pathlib import Path
        import json
        import hashlib

        root = Path("/out")
        raw = (root / "SHA256SUMS").read_bytes()
        if hashlib.sha256(raw).hexdigest() != inventory:
            raise ValueError("inventory mismatch")
        for line in raw.decode().splitlines():
            expected, name = line.split("  ")
            if (
                name.startswith(("runtime/", "checkpoints/"))
                or name
                in (
                    "atlas.safetensors",
                    "identities.json",
                    "jobs.json",
                    "responses.safetensors",
                    "splits_manifest.json",
                )
                or name.startswith(("receipts/", "sketches/"))
            ):
                if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
                    raise ValueError("artifact mismatch")
        p = subprocess.run(
            ["python", "reserved.py", str(index), pin],
            cwd="/out/runtime",
            env=dict(os.environ, PYTHONPATH="/out/runtime:/out/runtime/packages"),
            capture_output=True,
            check=True,
        )
        result: Row = json.loads(p.stdout)
        return result

    @app.function(
        image=image,
        volumes={**mounts, "/production": output},
        max_containers=1,
        retries=0,
        timeout=2700,
        serialized=True,
    )
    def coordinator(token: str, pin: Row) -> Row:
        base = Path("/production")
        review = Path("/audit/referee.json")
        need(review.is_file() and not review.is_symlink(), "missing referee")
        decision = json.loads(review.read_bytes())
        authorize(token, pin, decision)
        output.reload()
        need(state(base) == "0/0/0/0/0", "spent")
        rec = dict(
            binding=pin, review=sha(pack(decision)), execution=modal.current_input_id()
        )
        need(registry.put(SCOPE, sha(pack(rec)), skip_if_exists=True), "spent")
        advance(base, output, 0, rec)
        advance(
            base, output, 1, dict(authorization=sha(token.encode()), referee=decision)
        )
        advance(base, output, 2, dict(workers=WORKERS))
        rows = list(
            score.starmap(
                [(j, decision["targets_sha256"], pin["volume"]) for j in range(WORKERS)]
            )
        )
        need(
            [r["partition"] for r in rows] == list(range(WORKERS))
            and sum(r["count"] for r in rows) == 22550,
            "incomplete confirmation",
        )
        report = dict(rows=rows, scores=aggregate(rows))
        advance(base, output, 3, report)
        commitment = dict(binding=pin, results=sha(pack(report)))
        advance(base, output, 4, commitment)
        return commitment

    with app.run(detach=True):
        print(coordinator.spawn(grant, binding).object_id)


if __name__ == "__main__":
    launch(os.environ["STUDY49_GRANT"])
