"""Score an unlabeled panel. Cache specialist actions for all possible prefixes."""

from pathlib import Path
from typing import Any
from dataclasses import dataclass
from safetensors.torch import load_model, save_file, load_file
import torch
from torch import Tensor
from bank import ROOT, BANK, STAGES, backbone, checkpoint, prompt, score
from panel import Query, development


@dataclass
class Panel:
    steps: Tensor  # item, donor, stage, content
    orbit: Tensor
    first: Tensor
    second: Tensor  # composite, intermediate, donor, content


def batch(t: Any, m: Any, texts: list[str]) -> Tensor:
    order = sorted(range(len(texts)), key=lambda j: len(texts[j]))
    out = torch.empty(len(texts), 4)
    for start in range(0, len(texts), 96):
        ix = order[start : start + 96]
        out[ix] = score(t, m, [texts[j] for j in ix]).cpu()
    return out - out.mean(-1, keepdim=True)


@torch.no_grad()
def capture(q: list[Query], cache: Path | None = None) -> Panel:
    t, m = backbone()
    m.eval().bfloat16()
    full = [prompt(r.text) for r in q]
    orbit = [prompt(r.text, True) for r in q]
    composites = [r for r in q if r.first]
    first = [prompt(r.first) for r in composites]
    follow = [prompt(r.follow(x)) for r in composites for x in range(4)]
    tables = []
    for i in range(len(BANK)):
        if cache:
            import time

            deadline = time.monotonic() + 1800
            while not (cache / f"donor-{i}.json").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(f"missing donor {i}")
                time.sleep(3)
        file = cache / f"capture-{i}.safetensors" if cache else None
        if file and file.exists():
            tables.append(load_file(file))
            continue
        steps = []
        for stage in STAGES:
            load_model(m, checkpoint(i, stage), device="cuda")
            steps.append(batch(t, m, full))
        table = {
            "steps": torch.stack(steps, dim=1),
            "orbit": batch(t, m, orbit),
            "first": batch(t, m, first),
            "second": batch(t, m, follow).reshape(-1, 4, 4),
        }
        if file:
            save_file(table, file)
        tables.append(table)
        print("captured", i, flush=True)
    return combine(tables)


def combine(tables: list[dict[str, Tensor]]) -> Panel:
    return Panel(
        **{
            key: torch.stack([t[key] for t in tables], dim=2 if key == "second" else 1)
            for key in ("steps", "orbit", "first", "second")
        }
    )


def load_dev() -> Panel:
    return combine(
        [load_file(ROOT / f"capture-{i}.safetensors") for i in range(len(BANK))]
    )


if __name__ == "__main__":
    capture(
        [
            r.query
            for split in ("probe", "fit", "validation")
            for r in development(split)
        ],
        ROOT,
    )
