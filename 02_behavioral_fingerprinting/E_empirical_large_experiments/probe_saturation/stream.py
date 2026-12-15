"""Score one revision at a time with a durable transfer counter and tensor deduplication."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import tempfile
import urllib.error
import urllib.parse
from pathlib import Path

import numpy as np
import torch
from behavioral_fingerprinting.scoring import score_sequences
from freeze import audit
from prompts import bank, specification
from roster import TRANSFER
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from tooling.harness.local_study import (
    MIB,
    PROTOCOL,
    admit,
    atomic_json,
    digest,
    fetch,
    file_hash,
    state_dir,
)


class Unsupported(Exception):
    """A technical exclusion independent of model performance."""


def read(path):
    return json.loads(path.read_text())


def tensor_digest(path: Path):
    h = hashlib.sha256()
    count = 0
    with safe_open(path, framework="pt", device="cpu") as f:
        for key in sorted(f.keys()):
            t = f.get_tensor(key)
            if t.dtype not in (torch.float16, torch.float32, torch.bfloat16):
                raise Unsupported("nonfloating tensor")
            count += t.numel()
            header = json.dumps(
                [key, str(t.dtype), list(t.shape)], separators=(",", ":")
            ).encode()
            h.update(len(header).to_bytes(8, "big"))
            h.update(header)
            h.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()).cast("B"))
            del t
    return h.hexdigest(), count


def charge(previous, expected):
    if expected <= 0 or previous < 0 or previous + expected > TRANSFER:
        raise ValueError("Transfer budget exhausted")
    return previous + expected


def download(row, folder):
    base = (
        "https://huggingface.co/"
        + urllib.parse.quote(row["repo_id"], safe="/")
        + "/resolve/"
        + row["revision_sha"]
        + "/"
    )
    for name, item in sorted(row["files"].items(), key=lambda pair: pair[1]["size"]):
        if Path(name).name != name or not name.endswith((".json", ".safetensors")):
            raise ValueError("Unexpected model file")
        try:
            fetch(
                base + name,
                folder / name,
                item["size"],
                item["sha256"] or item["blob"],
                git_blob=not item["sha256"],
            )
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 410):
                raise Unsupported(f"unavailable HTTP {e.code}") from e
            raise
    config = read(folder / "config.json")
    if (
        config.get("model_type") != row["model_type"]
        or config.get("auto_map")
        or config.get("quantization_config")
    ):
        raise Unsupported("model configuration")


def check_choices(tokenizer, items):
    for item in items:
        prefix = tokenizer.encode(item.prompt, add_special_tokens=False)
        full = [
            tuple(tokenizer.encode(item.prompt + text, add_special_tokens=False))
            for text in item.choices
        ]
        if (
            not prefix
            or len(set(full)) != 4
            or any(
                seq[: len(prefix)] != tuple(prefix) or len(seq) <= len(prefix)
                for seq in full
            )
        ):
            raise Unsupported("unstable boundary or indistinguishable choices")


@torch.inference_mode()
def score(folder, items):
    opts = {"local_files_only": True, "trust_remote_code": False, "token": False}
    try:
        tokenizer = AutoTokenizer.from_pretrained(folder, **opts)
        check_choices(tokenizer, items)
        model, info = AutoModelForCausalLM.from_pretrained(
            folder,
            **opts,
            use_safetensors=True,
            weights_only=True,
            dtype=torch.float32,
            output_loading_info=True,
        )
    except (ImportError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise Unsupported(f"local loader {type(e).__name__}") from e
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise Unsupported("incomplete native checkpoint")
    if not all(t.dtype == torch.float32 for t in model.parameters()):
        raise Unsupported("nonuniform model parameters")
    model.eval()
    # No remote fallback. Native operations unsupported by Metal run locally on CPU.
    model.to("mps")
    try:
        result = score_sequences(model, tokenizer, items, batch_size=8)
    except NotImplementedError:
        model.to("cpu")
        result = score_sequences(model, tokenizer, items, batch_size=8)
    if result.shape != (768, 4) or (result < 0).any() or not result.isfinite().all():
        raise ArithmeticError("Invalid response matrix")
    return result.numpy(), str(model.device)


def attempt(row, items, seen, folder):
    download(row, folder)
    sha, n = tensor_digest(folder / "model.safetensors")
    if n != row["parameters"]:
        raise Unsupported("tensor count discrepancy")
    if sha in seen:
        return {"status": "duplicate", "weights_sha256": sha}, None
    scores, device = score(folder, items)
    return {
        "status": "accepted",
        "weights_sha256": sha,
        "device": device,
        "dtype": "float32",
    }, scores


def store_npz(path, data):
    if data.shape != (768, 4) or data.dtype != np.float32:
        raise ValueError("Invalid payload")
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez(f, byte_nll=data)
        f.flush()
        os.fsync(f.fileno())
    if temp.stat().st_size > 32768:
        raise ValueError("Record too large")
    temp.replace(path)
    return file_hash(path)


def main(release_sha):
    state = state_dir()
    gate = read(state / "release.json")
    if (
        file_hash(state / "release.json") != release_sha
        or not gate["passed"]
        or gate["protocol_v2_sha256"] != PROTOCOL
        or any(file_hash(Path(p)) != h for p, h in gate["inputs"].items())
    ):
        raise RuntimeError("Input changed")
    roster = read(state / "roster_prelock.json")
    audit(roster["entries"])
    if file_hash(state / "prompt_bank.json") != roster["prompt_sha256"] or digest(
        read(state / "prompt_bank.json")
    ) != digest(dict(specification(), protocol_v2_sha256=PROTOCOL)):
        raise RuntimeError("Panel changed")
    items = bank()
    folder = state / "responses"
    folder.mkdir(exist_ok=True)
    ledger = folder / "transfers.json"
    complete = folder / "complete.json"
    if complete.exists():
        raise FileExistsError(complete)
    spent = (
        read(ledger)
        if ledger.exists()
        else {"protocol_v2_sha256": PROTOCOL, "attempts": [], "total": 0}
    )
    if spent["total"] != sum(entry["charged_bytes"] for entry in spent["attempts"]):
        raise ValueError("Invalid transfer ledger")
    seen = set()
    receipts = {}
    binding = {
        "protocol_v2_sha256": PROTOCOL,
        "release_sha256": release_sha,
        "stream_sha256": file_hash(Path(__file__)),
    }
    for i, row in enumerate(roster["entries"]):
        if len(seen) == 200:
            break
        path = folder / f"{i:03d}.json"
        npz = path.with_suffix(".npz")
        identity = dict(**binding, index=i, entry_sha256=digest(row))
        if path.exists():
            record = read(path)
            if record["identity"] != identity:
                raise RuntimeError("Changed roster or scorer")
        else:
            size = row["expected_bytes"]
            if spent["total"] + size > TRANSFER:
                print("Stop before exceeding transfer limit")
                break
            admit(size + 64 * MIB)
            spent["total"] = charge(spent["total"], size)
            spent["attempts"].append({"index": i, "charged_bytes": size})
            atomic_json(ledger, spent)
            print("stream", i, row["repo_id"], "charged", spent["total"])
            scores = None
            try:
                with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as temp:
                    record, scores = attempt(row, items, seen, Path(temp))
            except Unsupported as exc:
                record = {"status": "unsupported", "reason": str(exc)}
            finally:
                gc.collect()
                torch.mps.empty_cache()
            record["identity"] = identity
            if scores is not None:
                admit(MIB)
                record["response_sha256"] = store_npz(npz, scores)
            atomic_json(path, record)
        if record["status"] == "accepted":
            if (
                file_hash(npz) != record["response_sha256"]
                or record["weights_sha256"] in seen
            ):
                raise RuntimeError("Response altered or duplicated")
            seen.add(record["weights_sha256"])
        receipts[path.name] = file_hash(path)
        print("condition", i, record["status"], len(seen), "valid")
    print(
        "finished",
        atomic_json(
            complete,
            dict(
                **binding,
                receipts=receipts,
                valid=len(seen),
                transfer_bytes=spent["total"],
                ledger_sha256=file_hash(ledger),
            ),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release_sha")
    main(parser.parse_args().release_sha)
