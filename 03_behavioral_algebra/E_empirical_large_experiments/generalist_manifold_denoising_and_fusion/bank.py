"""One pinned backbone and independent dense trajectories."""

from pathlib import Path
import hashlib
import json
import random
import re
import time
from typing import Any
import torch
from torch import Tensor
from safetensors.torch import save_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from panel import DOMAINS, training

REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
SOURCE = "HuggingFaceTB/SmolLM2-135M"
ROOT = Path("/vol/refinement_state/generalist_manifold_denoising_and_fusion")
BASE = ROOT / "base"
SEEDS = (101, 211, 307, 401)
BANK = [(d, s) for d in range(len(DOMAINS)) for s in SEEDS]
STAGES = {"early": 4, "mid": 32, "late": 60, "specialist": 88}
BATCH = 32
OPTIONS = ("0", "1", "2", "3")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint(i: int, stage: str) -> Path:
    d, s = BANK[i]
    return ROOT / f"{DOMAINS[d]}-{s}-{stage}.safetensors"


def prepare() -> None:
    if not re.fullmatch("[a-f0-9]{40}", REVISION):
        raise ValueError("unpinned")
    if not BASE.exists():
        t = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
            SOURCE, revision=REVISION, trust_remote_code=False
        )
        m = AutoModelForCausalLM.from_pretrained(
            SOURCE,
            revision=REVISION,
            trust_remote_code=False,
            use_safetensors=True,
            weights_only=True,
        )
        m.save_pretrained(BASE, safe_serialization=True)
        t.save_pretrained(BASE)


def backbone() -> tuple[Any, Any]:
    t = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
        BASE, local_files_only=True, trust_remote_code=False
    )
    t.pad_token = t.eos_token
    m = AutoModelForCausalLM.from_pretrained(
        BASE,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        weights_only=True,
    )
    return t, m.cuda()


def prompt(x: str, alt: bool = False) -> str:
    header = "Give the numeric result." if alt else "What is the result?"
    return f"{header}\n{x}\nAnswer:"


def score(t: Any, m: Any, texts: list[str]) -> Tensor:
    # Right padding, no padding token can influence the final real hidden state.
    enc = t(texts, padding=True, return_tensors="pt", add_special_tokens=False).to(
        "cuda"
    )
    ids = [t.encode(o, add_special_tokens=False) for o in OPTIONS]
    if any(len(row) != 1 for row in ids):
        raise ValueError("continuation must be one token")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = m.model(**enc, use_cache=False).last_hidden_state
        last = h[torch.arange(len(texts), device="cuda"), enc.attention_mask.sum(1) - 1]
        lp: Tensor = m.lm_head(last).float().log_softmax(-1)
    return lp[:, [row[0] for row in ids]] / lp.new_tensor(
        [len(s.encode()) for s in OPTIONS]
    )


def train(i: int, pilot: bool = False) -> None:
    started = time.monotonic()
    d, seed = BANK[i]
    root = ROOT / "balanced_pilot" if pilot else ROOT
    root.mkdir(exist_ok=True, parents=True)
    receipt = root / f"donor-{i}.json"
    if receipt.exists():
        for key, value in json.loads(receipt.read_text())["files"].items():
            if digest(root / key) != value:
                raise ValueError(key)
        return
    torch.manual_seed(seed)
    rng = random.Random(seed)
    t, m = backbone()
    m.train()
    if not all(p.requires_grad for p in m.parameters()):
        raise RuntimeError("partial training")
    opt = torch.optim.AdamW(m.parameters(), lr=2e-5, fused=True)
    examples = training(d, seed, BATCH * 88)
    files = {}
    loss_log = []
    for step in range(1, 89):
        group = examples[(step - 1) * BATCH : step * BATCH]
        x = score(t, m, [prompt(q, rng.random() < 0.5) for q, _ in group])
        y = torch.tensor([a for _, a in group], device="cuda")
        loss = -x.gather(1, y[:, None]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        loss_log.append(float(loss.detach()))
        for stage, end in STAGES.items():
            if step == end:
                dest = root / checkpoint(i, stage).name
                if pilot:
                    m.eval()
                    with torch.no_grad():
                        test = training(d, seed + 1, 64)
                        raw = score(t, m, [prompt(q) for q, _ in test])
                        print(
                            "pilot",
                            i,
                            step,
                            raw.argmax(1).bincount(minlength=4).tolist(),
                            float(
                                (
                                    raw.argmax(1).cpu()
                                    == torch.tensor([a for _, a in test])
                                )
                                .float()
                                .mean()
                            ),
                            time.monotonic() - started,
                            flush=True,
                        )
                    m.train()
                else:
                    tmp = Path("/tmp/donor.safetensors")
                    import copy

                    snapshot = copy.deepcopy(m).bfloat16()
                    save_model(snapshot, str(tmp))
                    files[dest.name] = digest(tmp)
                    import shutil

                    shutil.copyfile(tmp, dest)
                    del snapshot
    receipt.write_text(
        json.dumps(
            dict(
                seed=seed,
                domain=DOMAINS[d],
                loss=loss_log,
                files=files,
                seconds=time.monotonic() - started,
            )
        )
    )


if __name__ == "__main__":
    import sys

    prepare()
    pilot = sys.argv[1:] == ["pilot"]
    for i in [0, 4, 8, 12, 16, 20] if pilot else range(len(BANK)):
        train(i, pilot)
        print("completed", i, flush=True)
