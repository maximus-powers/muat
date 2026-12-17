"""Read-only CPU preflight and a separately authorized, fail-closed L4 scorer."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import modal

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
    if modal.is_local()
    else "/root/experiment",
)
from runtime import IMAGE, PACKAGES, STATE, VOL
from score_frozen import (
    BINDING,
    CLAIM,
    OUTPUTS,
    RESULTS,
    agrees,
    authorize,
    check_input,
    digest,
    encode,
    read,
    replay,
    verify,
)

app = modal.App("muat-functional-meta-kl-referee")
LOCK = STATE / "stage2.lock"
DEST = STATE / "results"


def claims() -> modal.Dict:
    return modal.Dict.from_name(
        "muat-refinement-unseal-claims", create_if_missing=False
    )


def inspect_state(binding: str, complete: bool) -> dict[str, Any]:
    start, cpu = time.perf_counter(), time.process_time()
    VOL.reload()
    frozen = verify(binding, complete)
    worker = str(modal.current_input_id())
    check_input(worker)
    counts = {
        "claims": int(claims().contains(CLAIM)),
        "locks": int(LOCK.exists()),
        "outputs": int(DEST.exists()),
    }
    if any(counts.values()):
        raise FileExistsError(counts)
    for name in PACKAGES:
        mod = importlib.import_module(name)
        if Path(str(mod.__file__)).parent != Path("/root/packages") / name:
            raise ValueError("Package import drift")
    import torch
    from panel import development, protocol
    from weight_decoding.functional_meta_kl_compiler import Hypernetwork

    if (
        sys.version_info[:2] != (3, 12)
        or torch.__version__
        != read(Path("/root/experiment/results/training.json"))["torch"]
    ):
        raise ValueError("Runtime drift")
    protocol()
    open_banks = development()
    checkpoint = STATE / "pooled_development.pt"
    if digest(checkpoint) != frozen["checkpoint"]:
        raise ValueError("Development checkpoint drift")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if set(weights) != {"prior", "relational", "terminal"}:
        raise ValueError("Unexpected checkpoint")
    for state in weights.values():
        Hypernetwork(len(open_banks["P_fit"])).load_state_dict(state, strict=True)
    return {
        **counts,
        "input": worker,
        "binding": binding,
        "checkpoint": frozen["checkpoint"],
        "packages": sorted(PACKAGES),
        "cpu_seconds": time.process_time() - cpu,
        "elapsed_seconds": time.perf_counter() - start,
    }


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    cpu=1,
    memory=4096,
    serialized=True,
    retries=0,
    single_use_containers=True,
    timeout=600,
)
def preflight(binding: str, complete: bool = True) -> dict[str, Any]:
    return inspect_state(binding, complete)


def reserve(record: dict[str, str]) -> None:
    authorize(record["authorization"])
    check_input(record["input"])
    if not claims().put(CLAIM, record, skip_if_exists=True):
        raise FileExistsError(CLAIM)
    with LOCK.open("xb") as f:
        f.write(encode(record))
    VOL.commit()


def confirmation_banks(record: dict[str, str]) -> dict[str, tuple[str, ...]]:
    """Use only after a durable claim. Filter with the same normalized n-gram rule."""
    VOL.reload()
    if (
        str(modal.current_input_id()) != record["input"]
        or read(LOCK) != record
        or claims().get(CLAIM) != record
        or record["binding"]
        != digest(Path("/root/experiment/stage2_scorer/scorer_binding.json"))
    ):
        raise ValueError("Durable reservation required")
    from panel import development, manifest, tokens
    from weight_decoding.decoder_bakeoff_contract import SplitRecord

    banks = development()
    used = set().union(
        *(
            SplitRecord.from_text(k, s).ngrams
            for k, texts in banks.items()
            for s in texts
        )
    )
    seen = {tuple(t) for texts in banks.values() for t in tokens(texts, "cpu").tolist()}
    for key, n in (("X_heldout", 32), ("G_heldout", 16), ("G_heldout_unseen", 16)):
        texts = []
        for j in range(2048):
            if key == "X_heldout":
                s = f"Crate {41 + j} holds {97 + j * 17} brass pins. Count pairs modulo {7 + j % 11}."
            elif key == "G_heldout":
                s = f"At dusk, {28 + j} geese flew past pier {64 + j * 3} near bay {108 + j}."
            else:
                s = f"By dawn, {71 + j} tulips had bloomed in plot {83 + j * 5} along row {229 + j}."
            grams = SplitRecord.from_text(key, s).ngrams
            encoded = tuple(tokens((s,), "cpu")[0].tolist())
            if used.isdisjoint(grams) and encoded not in seen:
                texts.append(s)
                seen.add(encoded)
            if len(texts) == n:
                break
        if len(texts) != n:
            raise ValueError("Insufficient independent prompts")
        banks[key] = tuple(texts)
        for s in texts:
            used.update(SplitRecord.from_text(key, s).ngrams)
    banks["G_heldout"] += banks.pop("G_heldout_unseen")
    manifest(banks)
    return banks


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    cpu=1,
    memory=4096,
    gpu="L4",
    serialized=True,
    retries=0,
    single_use_containers=True,
    timeout=1800,
)
def evaluate(binding: str, human_authorization: str) -> dict[str, str]:
    authorize(human_authorization)
    checked = inspect_state(binding, True)
    import torch
    from experiment import diagnostics
    from experiment import evaluate as compare
    from weight_decoding.functional_meta_kl_compiler import Hypernetwork

    if "L4" not in torch.cuda.get_device_name():
        raise RuntimeError("L4 required")
    record = {
        "claim": CLAIM,
        "authorization": human_authorization,
        "input": checked["input"],
        "binding": binding,
    }
    reserve(record)
    banks = confirmation_banks(record)
    nets = {}
    for name, weights in torch.load(
        STATE / "pooled_development.pt", map_location="cpu", weights_only=True
    ).items():
        net = Hypernetwork(len(banks["P_fit"]))
        net.load_state_dict(weights)
        nets[name] = net.eval().to("cuda")
    vectors = compare(nets, banks, [81, 82, 83], "cuda")
    summary = diagnostics(vectors)
    if not agrees(vectors, True, summary):
        raise ValueError("Independent replay mismatch")
    output = {OUTPUTS[0]: encode(vectors), OUTPUTS[1]: encode(summary)}
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in output.items()}
    output[OUTPUTS[2]] = encode({**record, "hashes": hashes})
    DEST.mkdir()
    for name, data in output.items():
        with (DEST / name).open("xb") as f:
            f.write(data)
    VOL.commit()
    return {k: digest(DEST / k) for k in OUTPUTS}


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    serialized=True,
    retries=0,
    single_use_containers=True,
)
def export_reader(binding: str, human_authorization: str) -> dict[str, bytes]:
    VOL.reload()
    authorize(human_authorization)
    verify(binding)
    if (
        read(LOCK) != claims().get(CLAIM)
        or read(LOCK)["authorization"] != human_authorization
    ):
        raise ValueError("Claim mismatch")
    replay(DEST, binding, human_authorization)
    return {k: (DEST / k).read_bytes() for k in OUTPUTS}


@app.local_entrypoint()
def main(
    job: str = "preflight", binding: str = "", human_authorization: str = ""
) -> None:
    pin = digest(BINDING)
    if job in ("preflight", "durability"):
        complete = job == "preflight"
        verify(pin, complete)
        call = preflight.spawn(pin, complete)
        data = call.get()
        data["call"] = call.object_id
        print(json.dumps(data, sort_keys=True))
        if not complete:
            with (RESULTS / "durability.json").open("xb") as f:
                f.write(encode(data))
        return
    if job not in ("confirm", "export") or binding != pin:
        raise ValueError("Explicit job and binding required")
    authorize(human_authorization)
    verify(binding)
    hashes = evaluate.remote(binding, human_authorization) if job == "confirm" else None
    outputs = export_reader.remote(binding, human_authorization)
    if hashes is not None and hashes != {
        k: hashlib.sha256(v).hexdigest() for k, v in outputs.items()
    }:
        raise ValueError("Export changed")
    for k in OUTPUTS:
        with (RESULTS / k).open("xb") as f:
            f.write(outputs[k])
    replay(RESULTS, binding, human_authorization)
