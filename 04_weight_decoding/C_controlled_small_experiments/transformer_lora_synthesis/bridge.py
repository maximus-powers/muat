"""Train, freeze and compare synthesis methods using only behavioral observations."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch
from domains import examples, probes, roster
from torch.nn import functional as F
from transformer import (
    CONFIG,
    HERE,
    PLAN,
    Pythia,
    download,
    evaluate,
    operators,
    reserve,
)
from weight_decoding.lora_synthesis import (
    PREFIX,
    RAW,
    SVD,
    AdapterBank,
    Synthesizer,
    gauge_witness,
)

BASE = "BaseModel-ZeroLoRA"
MEAN = "Constant-MeanProbe"
SHUFFLE = "Shuffled-Probe"
ARMS = (BASE, RAW, SVD, PREFIX, MEAN, SHUFFLE)
SEAL = HERE / "frozen_v2_manifest.json"
RESULT = HERE / "study_summary.json"


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def hashes(weights):
    h = hashlib.sha256()
    for name, t in sorted(weights.items()):
        raw = t.detach().cpu().contiguous()
        h.update(f"{name}:{list(raw.shape)}:{raw.dtype}\n".encode())
        h.update(memoryview(raw.numpy()).cast("B"))
    return h.hexdigest()


def sources():
    paths = {CONFIG, Path(__file__).resolve()}
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path and path.endswith(".py"):
            path = Path(path).resolve()
            if path.is_relative_to(Path.cwd() / "03_weight_decoding"):
                paths.add(path)
    return {
        str(p.relative_to(Path.cwd())): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(paths)
    }


def batches(model, subject):
    rows = examples(subject, subject.group)
    return [model.encode(rows[i : i + 8]) for i in range(0, len(rows), 8)]


def argument(arm, decoder, observation, bank):
    value = decoder(observation)
    if arm == PREFIX:
        return {"prefix": value}
    return {"delta": bank.operators(value, raw=arm == RAW)}


def train_decoder(arm, model, bank, signals, targets, panel, val):
    torch.manual_seed(PLAN["seed"])
    decoder = Synthesizer(arm, signals, len(signals), model.width).to("mps")
    optimizer = torch.optim.AdamW(
        decoder.parameters(), lr=PLAN["decoder_lr"], foreach=False
    )
    flat = bank.coordinates()
    history = []
    best = None
    for i in range(PLAN["decoder_steps"]):
        j = i % len(signals)
        optimizer.zero_grad(set_to_none=True)
        if arm == RAW:
            loss = F.mse_loss(decoder(signals[j]) @ flat, flat[j])
        else:
            kwargs = argument(arm, decoder, signals[j], bank)
            pred = model.logits(panel, **kwargs).log_softmax(-1)
            loss = (targets[j].exp() * (targets[j] - pred)).sum(-1).mean()
        loss.backward()
        optimizer.step()
        if (i + 1) % PLAN["validate_every"] == 0:
            with torch.no_grad():
                scores = [
                    evaluate(model, rows, **argument(arm, decoder, z, bank))["byte_nll"]
                    for z, rows in val
                ]
                history.append(
                    {"step": i + 1, "byte_nll": mean(scores), "domains": scores}
                )
                if best is None or best["byte_nll"] > mean(scores):
                    best = history[-1]
                    state = {
                        k: v.detach().clone() for k, v in decoder.state_dict().items()
                    }
                print(arm, history[-1], flush=True)
    decoder.load_state_dict(state)
    return decoder.eval(), {
        "history": history,
        "selected": best,
        "sha256": hashes(state),
    }


@torch.no_grad()
def inference(decoders, bank, observation, mean_observation, shifted_observation):
    """The only subject-specific inputs are signatures of unlabeled responses."""
    return {
        BASE: {},
        RAW: argument(RAW, decoders[RAW], observation, bank),
        SVD: argument(SVD, decoders[SVD], observation, bank),
        PREFIX: argument(PREFIX, decoders[PREFIX], observation, bank),
        MEAN: argument(SVD, decoders[SVD], mean_observation, bank),
        SHUFFLE: argument(SVD, decoders[SVD], shifted_observation, bank),
    }


def provenance(args):
    return hashes(args.get("delta", args))


def save(path, record):
    reserve()
    with path.open("x") as out:
        json.dump(record, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(model, files):
    source = sources()
    subjects = roster()
    panel = model.encode([(p, "") for p in probes()])
    with torch.no_grad():
        base = model.logits(panel).log_softmax(-1)
        vocab = base.topk(32, dim=-1).indices
    receipts = {}

    def observe(index):
        s = subjects[index]
        fit = examples(s, "fit")
        seed = PLAN["seed"] + index
        pairs = model.fit(fit, seed)
        with torch.no_grad():
            p = model.logits(panel, delta=operators(pairs)).log_softmax(-1)
            signature = (p - base).gather(1, vocab).flatten()
        receipts[s.key] = {
            **asdict(s),
            "fit_sha256": digest(fit),
            "init_seed": seed,
            "weights_sha256": hashes(
                {k + str(j): t for k, pair in pairs.items() for j, t in enumerate(pair)}
            ),
            "responses_sha256": hashes({"p": p}),
        }
        print("fitted", s.key, flush=True)
        # Never retain a non-training factor, including during model selection.
        return (
            signature,
            p if s.group == "train" else None,
            pairs if s.group == "train" else None,
        )

    if [s.group for s in subjects] != ["train"] * 16 + ["val"] * 4 + ["test"] * 8:
        raise ValueError("Unexpected subject ordering")
    train = [observe(i) for i in range(16)]
    bank = AdapterBank([entry[2] for entry in train], PLAN["alpha"])
    signals = torch.stack([entry[0] for entry in train])
    targets = [entry[1] for entry in train]
    val = [(observe(i)[0], batches(model, subjects[i])) for i in range(16, 20)]
    decoders, selection = {}, {}
    for arm in (RAW, SVD, PREFIX):
        decoders[arm], selection[arm] = train_decoder(
            arm, model, bank, signals, targets, panel, val
        )
    heldout = subjects[20:]
    observed = []
    for i in range(20, 28):
        signature, probabilities, factors = observe(i)
        assert factors is None and probabilities is None
        observed.append(signature)
    outputs = {}
    for i, s in enumerate(heldout):
        shifted = (i + 2) % 8
        assert heldout[shifted].seed == s.seed and heldout[shifted].domain != s.domain
        outputs[s.key] = inference(
            decoders, bank, observed[i], signals.mean(0), observed[shifted]
        )
    assert len(receipts) == 28 and len(train) == 16 and len(heldout) == 8
    if source != sources():
        raise RuntimeError("Source files changed during fit")
    plan = {
        "config": PLAN,
        "files": files,
        "sources": source,
        "subjects": receipts,
        "probe_sha256": digest(probes()),
        "allowed": "16 train factors and signatures. Four validation variants on familiar domains for selection. Held-out inference uses 64 responses only.",
        "evaluation_sha256": {
            s.key: digest(examples(s, s.group)) for s in subjects[16:]
        },
        "arms": ARMS,
        "selection": selection,
        "selection_rule": "Minimum macro validation byte NLL at 32, 64, 96 steps, earlier wins ties",
        "primary": "SVD minus base byte NLL. Average seeds first, then four held-out domains.",
        "exclusions": [],
        "bank_sha256": hashes(bank.state_dict()),
        "torch": torch.__version__,
        "outputs": {
            k: {a: provenance(v) for a, v in row.items()} for k, row in outputs.items()
        },
    }
    seal = save(SEAL, plan)
    print("sealed before held-out scoring", seal, flush=True)
    rows = {}
    for s in heldout:
        args = outputs[s.key]
        if {a: provenance(v) for a, v in args.items()} != plan["outputs"][s.key]:
            raise ValueError("Emissions changed")
        data = batches(model, s)
        rows[s.key] = {arm: evaluate(model, data, **args[arm]) for arm in ARMS}
    if hashlib.sha256(SEAL.read_bytes()).hexdigest() != seal or source != sources():
        raise RuntimeError("Seal or source changed")
    groups = {}
    for s in heldout[::2]:
        group = [rows[t.key] for t in heldout if t.domain == s.domain]
        groups[s.domain] = {
            a: {k: mean(r[a][k] for r in group) for k in ("byte_nll", "token_accuracy")}
            for a in ARMS
        }
    summary = {
        a: {
            k: mean(g[a][k] for g in groups.values())
            for k in ("byte_nll", "token_accuracy")
        }
        for a in ARMS
    }
    result = {
        "seal_sha256": seal,
        "methods": summary,
        "domains": groups,
        "rows": rows,
        "witness": gauge_witness(),
    }
    print(save(RESULT, result), summary)


def main():
    root = Path.cwd() / ".local_agent_state/overnight/track3/hf_scratch"
    for key in (
        "HF_HOME",
        "TMPDIR",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "HF_XET_CACHE",
    ):
        if not Path(os.environ[key]).resolve().is_relative_to(root):
            raise RuntimeError(f"Set {key} inside private scratch before import")
    if SEAL.exists() or RESULT.exists() or root.resolve() != root:
        raise RuntimeError("Existing study or invalid scratch")
    torch.set_num_threads(3)
    with Path(".local_agent_state/preflagship/mac_preflagship.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            folder = root / "pythia"
            files = download(folder)
            run(Pythia(folder), files)
        finally:
            if root.exists():
                shutil.rmtree(root)
            assert not root.exists()


if __name__ == "__main__":
    main()
