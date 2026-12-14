"""Paired feature maps. All fitting and centering use support rows only."""

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from fingerprints import OUT


def map_weights(x, y, regularization=0.01):
    a, s, v = torch.linalg.svd(x, full_matrices=False)
    b, t, w = torch.linalg.svd(y, full_matrices=False)
    gain = (
        t[:, None]
        * s[None, :]
        / (s.square()[None, :] + regularization * s.square().mean())
    )
    return w.T @ (gain * (b.T @ a)) @ v


def fit_bridge(key, source, target, anchors, panel):
    i, j = panel["support"], panel["query"]
    mx, my = source[i].mean(0), target[i].mean(0)
    x, y = source[i] - mx, target[i] - my
    W = map_weights(x, y)
    ridge = x.T @ torch.linalg.solve(x @ x.T + 0.01 * torch.eye(len(x)), y)

    def similarity(weight):
        return F.normalize((source[j] - mx) @ weight.T) @ F.normalize(target[j] - my).T

    s = similarity(W)
    baseline = similarity(ridge.T)
    save_file(
        {"weight": W.contiguous(), "source_mean": mx, "target_mean": my},
        OUT / (key + ".safetensors"),
    )
    rng = torch.Generator().manual_seed(20261214)
    groups = {}
    for k, index in enumerate(j):
        origin = anchors[index]["audio_repo"] if key == "audio" else "cifar"
        groups.setdefault(origin, []).append(k)

    def score(labels):
        return (s.argmax(1) == labels).float().mean().item()

    null = []
    for _ in range(999):
        shuffled = torch.arange(len(j))
        for group in groups.values():
            shuffled[group] = torch.tensor(group)[
                torch.randperm(len(group), generator=rng)
            ]
        null.append(score(shuffled))
    threshold = float(torch.quantile(torch.tensor(null), 0.95))
    obs = score(torch.arange(len(j)))
    field = "audio_cue" if key == "audio" else "caption"
    labels = [anchors[idx][field] for idx in j]
    rows = []
    for k, index in enumerate(j):
        rows.append(
            {
                "query": labels[k],
                "id": index,
                "stratum": "seen" if index in panel["seen"] else "unseen",
                "prediction": labels[s[k].argmax()],
                "ridge": labels[baseline[k].argmax()],
                "rank": int((s[k] > s[k, k]).sum()) + 1,
                "cosine": float(s[k, k]),
            }
        )
    return {
        "pass_gate": obs > threshold,
        "matched_cosine": float(s.diag().mean()),
        "null95": threshold,
        "recall1": float((s.argmax(1) == torch.arange(len(j))).float().mean()),
        "ridge_recall1": float(
            (baseline.argmax(1) == torch.arange(len(j))).float().mean()
        ),
        "queries": rows,
    }


def pool_audio(model, processor, waves):
    import numpy as np

    inputs = processor(
        waves, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
    )
    h = model.encoder(
        inputs.input_features.to(model.device, model.dtype),
        attention_mask=inputs.attention_mask.to(model.device),
    ).last_hidden_state
    masks = []
    for wave in waves:
        data = np.zeros(h.size(1) * 320, dtype=np.float32)
        length = min(len(data), len(wave))
        data[:length] = wave[:length]
        energy = np.mean(data.reshape(-1, 320) ** 2, axis=1)
        masks.append(
            (energy > max(1e-9, 0.001 * energy.max()))
            & (np.arange(len(energy)) * 320 < length)
        )
    mask = torch.tensor(np.stack(masks), device=h.device)
    assert mask.any(1).all()
    return (h.float() * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
