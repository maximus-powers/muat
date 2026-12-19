"""Prepare disjoint inputs and check every address before a possible synthesis."""

from __future__ import annotations

import gzip
import json

from metrics import SUITES, Row, canonical, check
from teacher_inputs import ATLAS, DEST, HYPER, PREVIOUS, ROOT, digest

FUNCTIONAL = "250d6eaa8e52547cc2b21374c807004914120000231568fbd7aa0f357708c936"
TARGETS = {
    "code": "Qwen/Qwen2.5-Coder-14B-Instruct",
    "math": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
}


def masks(dev: Row) -> Row:
    import torch
    from weight_decoding.omnimodal_hypernetwork import (
        AtomProvenance,
        DomainScopedCleanDonorRouter,
    )

    atlas = dev["atlas"]
    blocks = []
    clean = {}
    jobs = dev["fitted"]["jobs"][:48]
    for i, job in enumerate(jobs):
        donor = atlas["candidates"][job["repo"].lower()]
        key = donor["identity"]
        check(
            job["split"] == "fit"
            and job["donor"]
            and donor["component"] == job["component"]
            and donor["revision"] == job["revision"],
            "Fit eligibility",
        )
        suites = tuple(sorted(donor["screens"]))
        clean[key] = {s: True for s in suites}
        blocks.append(
            AtomProvenance(
                i * 256 // 48, (i + 1) * 256 // 48, (key,), suites, (job["component"],)
            )
        )
    router = DomainScopedCleanDonorRouter(16, blocks, clean)
    ids = torch.arange(256)
    result = {}
    for suite in SUITES:
        weights = router.mask(suite, ids, torch.ones(256))
        router.verify(suite, ids, weights)
        blocked = [
            k
            for b in blocks
            if suite not in b.eligible_suites
            for k in range(b.start, b.stop)
        ]
        check(list(router.donors(suite)) == atlas["routes"][suite], "Routing coverage")
        result[suite] = dict(
            addresses=int(weights.sum()), excluded_mass=float(weights[blocked].sum())
        )
    return result


def prepare(dev: Row) -> Row:
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from train import encode
    from weight_decoding.omnimodal_hypernetwork import OmniModalUniversalHypernetwork

    source = dev["fitted"]["source"]
    for key in ("identities.json", "checkpoints/3-49.safetensors"):
        check(digest(HYPER / key) == source[key], "Hypernetwork source")
    identities = json.loads((HYPER / "identities.json").read_bytes())
    fit = {r[2] for r in identities if r[3] == "fit"}
    targets = {}
    for key, name in TARGETS.items():
        (r,) = [r for r in identities if r[0] == name]
        check(
            r[3:6] == ["val", "causal_text_llm", "live_gpu_forward"]
            and r[2] not in fit,
            "Validation membership",
        )
        targets[key] = dict(repo=name, revision=r[1], component=r[2], split=r[3])
    path = ATLAS / "bundle/functional.npz"
    check(digest(path) == FUNCTIONAL, "Functional chart")
    text = sorted(
        k
        for k, d in dev["atlas"]["candidates"].items()
        if d["chart"] == "causal_text_llm"
    )
    with np.load(path, allow_pickle=False) as charts:

        def project(name: str) -> list[float]:
            v = charts[name.lower() + "|causal_text_llm"]
            check(v.shape == (33408,), "Chart dimension")
            return [float(group.mean()) for group in np.array_split(v, 128)]

        x = np.array([project(k) for k in text])
        scale = np.sqrt((x * x).mean(axis=0)).clip(1e-8)
        vectors = {
            k: (np.array(project(name)) / scale).tolist() for k, name in TARGETS.items()
        }
    vectors["mean"] = (x.mean(axis=0) / scale).tolist()
    vectors["pareto"] = [
        (a + b) / 2 for a, b in zip(vectors["code"], vectors["math"], strict=True)
    ]
    for size in ("1.4b", "2.8b"):
        key = "mamba-" + size
        origin = dev["prints"][key]["target"]
        check(
            origin["component"] not in fit and origin["attention_tensors"] == 0,
            "Blind target",
        )
        z = torch.tensor(origin["entropy"])
        vectors[key] = ((z - z.mean()) / z.std().clamp_min(1e-6)).tolist()
        targets[key] = dict(
            repo=origin["repo"],
            component=origin["component"],
            revision=origin["revision"],
            split="heldout",
            attention_tensors=0,
        )
    net = (
        OmniModalUniversalHypernetwork(16, 8, 2, d_latent=128)
        .eval()
        .requires_grad_(False)
    )
    net.load_state_dict(
        load_file(str(HYPER / "checkpoints/3-49.safetensors")), strict=True
    )
    outputs = {k: encode(net, torch.tensor(v)).tolist() for k, v in vectors.items()}
    return dict(
        targets=targets,
        fit=text,
        fit_overlap=sorted(fit.intersection(r["component"] for r in targets.values())),
        functional=FUNCTIONAL,
        hyper=source["checkpoints/3-49.safetensors"],
        vectors=vectors,
        encoded=outputs,
        masks=masks(dev),
    )


if __name__ == "__main__":
    prev = ROOT / "frozen/development.json.gz"
    check(digest(prev) == PREVIOUS, "Original evidence")
    result = prepare(json.loads(gzip.decompress(prev.read_bytes())))
    print(result["targets"], result["fit_overlap"], result["masks"])
    with (DEST / "scope.json").open("xb") as f:
        f.write(canonical(result))
