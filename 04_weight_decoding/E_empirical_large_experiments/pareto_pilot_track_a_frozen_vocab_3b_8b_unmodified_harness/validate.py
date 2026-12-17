"""Select static edits on synthesis data before running any open harness tasks."""

from __future__ import annotations

import gc
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from weight_decoding.unmodified_harness_track_a_compiler import vertex

from capture import digest
from checkpoints import PATCH, copy_checked, guards, load, reindex
from controls import arithmetic_controls, distill
from harness import evaluate, prepare
from panel import CANARIES, banks, items
from receiver import Receiver


def compile_arms(
    folder: Path,
    key: str,
    root: Path,
    cfg: dict[str, Any],
    dest: Path,
    spec: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    panel = banks()
    signature = hashlib.sha256(
        json.dumps([p for v in panel.values() for p in v] + CANARIES).encode()
    ).hexdigest()
    records = {}
    for name in sorted(spec):
        item = json.loads((root / name / "receipt.json").read_text())
        if (
            item["revision"] != spec[name]["revision"]
            or item["panel_sha256"] != signature
            or item["key"] != name
            or digest(root / name / "blocks.pt") != item["blocks_sha256"]
        ):
            raise ValueError(name)
        records[name] = item
    clean = [
        name
        for name, data in records.items()
        if not name.startswith("large_")
        and not name.endswith("_base")
        and not data["quarantine"]
    ]
    if len(clean) < 2:
        raise ValueError(("Insufficient clean donors", clean))
    model, tok = load(folder, device)
    r = Receiver(model, tok, cfg)
    torch.manual_seed(cfg["seed"])
    n = len(panel["champions"])
    stop = n + len(r.fit)
    logits = torch.stack(
        [torch.tensor(records[name]["logp"][:stop]) for name in clean], dim=1
    )
    delta = torch.tensor(records["large_reason"]["logp"][n:stop]) - torch.tensor(
        records["large_base"]["logp"][n:stop]
    )
    y = torch.tensor([label for _, label in items(0, 8)])
    target, champions, ray = vertex(
        panel["champions"], y, r.fit, logits, delta, r.head.cpu(), cfg["clusters"]
    )
    patches = {}

    def save(name: str, w: tuple[torch.Tensor, ...]) -> None:
        path = dest / (name + ".safetensors")
        data = {k: t.contiguous().cpu() for k, t in zip(r.names, w, strict=True)}
        if not all(t.isfinite().all() for t in data.values()):
            raise ValueError(name)
        save_file(data, path, metadata={"format": "pt"})
        patches[name] = digest(path)
        print("saved", name, flush=True)

    save("base", r.base)
    save("vertex", r.compile("vertex", target))
    save("convex", r.compile("convex", logits[n:].mean(1)))
    projection = (delta.double() @ ray).clamp_min(0) @ ray.T
    save(
        "convex_cone", r.compile("convex_cone", logits[n:].mean(1) + projection.float())
    )
    save("vertex_only", r.compile("vertex_only", target - projection.float()))
    donors = []
    lifted = []
    for i, name in enumerate(clean):
        if name.startswith(key + "_"):
            donors.append(
                torch.load(
                    root / name / "blocks.pt", map_location="cpu", weights_only=True
                )
            )
        else:
            # Cross-width task vectors have no common parameter coordinates.
            # Compile each admitted donor once on the same receiver first.
            weights = r.compile("align_" + name, logits[n:, i])
            donors.append(dict(zip(r.names, weights, strict=True)))
            lifted.append(name)
    for method, w in arithmetic_controls(r, donors):
        save(method, w)
    for method in ("fuse", "loreft", "svf"):
        save(method, distill(r, method, logits[n:]))
    reindex(folder, r.names)
    return {
        "clean": clean,
        "lifted": lifted,
        "champions": [clean[i] for i in champions.tolist()],
        "ray": ray.tolist(),
        "delta_norm": float(delta.norm()),
        "projected_norm": float((delta.double() @ ray).clamp_min(0).norm()),
        "selection": r.scores,
        "patches": patches,
        "names": r.names,
    }


def validate(
    key: str, root: Path, settings: dict[str, Any], device: str = "cuda"
) -> dict[str, Any]:
    spec = json.loads(Path("/opt/study/models.json").read_text())
    out = root / ("compiled_" + key)
    if (out / "done.json").exists():
        raise FileExistsError(key)
    out.mkdir(exist_ok=True)
    names = settings["open_tasks"]
    n = settings["open_items"]
    if set(names) & set(settings["confirmation_tasks"]):
        raise ValueError("Stage overlap")
    manager, tasks, audit = prepare(names, n)
    if {k: r["sha256"] for k, r in audit.items()} != settings["open_content_sha256"]:
        raise ValueError("Upstream benchmark content changed")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp) / "model"
        copy_checked(
            root / (key + "_base") / "model", folder, spec[key + "_base"]["hashes"]
        )
        info = compile_arms(folder, key, root, settings, out, spec, device)
        gc.collect()
        torch.cuda.empty_cache()
        results = {}
        for name, sha in info["patches"].items():
            shutil.copyfile(out / (name + ".safetensors"), folder / PATCH)
            if digest(folder / PATCH) != sha:
                raise ValueError(name)
            if name == "vertex":
                info["checkpoint"] = {p.name: digest(p) for p in folder.iterdir()}
                shutil.copytree(folder, out / "checkpoint", dirs_exist_ok=True)
            model, tok = load(folder, device)
            guard = guards(
                model,
                tok,
                [
                    "Early sunlight reached the orchard before the frost had melted. Two workers filled a basket with ripe pears and carried it back to their wooden cart.",
                    "Every autumn, the river deposits a fresh layer of silt along the bend. Farmers plant short rows of beans there once the water has receded.",
                    "A skilled printer could recognize a worn piece of type by its uneven impression on paper. She replaced it and ran a second proof.",
                    "Glass cools slowly inside an annealing oven. A sudden drop in temperature can produce hidden stresses that crack the finished vessel.",
                ],
                [
                    "The old lighthouse keeper had a habit of",
                    "A practical guide to growing herbs begins with",
                    "On the return journey they noticed",
                    "The first step in restoring a painting is",
                ],
            )
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()
            scores = evaluate(folder, names, n, manager, tasks, device)
            results[name] = {"guard": guard, "scores": scores}
            print(key, name, {k: v["mean"] for k, v in scores.items()}, flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    payload = {"key": key, "arms": results, "info": info, "audit": audit}
    (out / "done.json").write_text(
        json.dumps(payload, sort_keys=True, allow_nan=False) + "\n"
    )
    return payload
