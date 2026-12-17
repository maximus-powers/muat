"""Independent random trunks with a shared tied vocabulary."""

import copy
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from behavioral_fingerprinting.active import profile_silu_scale
from benchmark import audit, tasks, tokens
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import AutoTokenizer, LlamaForCausalLM

STATE = Path("/vol/refinement_state/clean_slate_dense_transformer_synthesis")
MODEL = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
SEEDS = {"A": 301, "B": 503, "C": 709}
CHOICES = [32, 33]


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def setup(scale: int) -> tuple[Any, Any, Tensor]:
    if torch.cuda.get_device_name() != "NVIDIA L40S":
        raise RuntimeError("GPU mismatch")
    torch.set_float32_matmul_precision("high")
    tokenizer: Callable[..., Any] = AutoTokenizer.from_pretrained
    tk = tokenizer(MODEL, revision=REV, trust_remote_code=False)
    if [tk.encode(c, add_special_tokens=False)[0] for c in "01"] != CHOICES:
        raise ValueError("token IDs")
    source = LlamaForCausalLM.from_pretrained(
        MODEL,
        revision=REV,
        trust_remote_code=False,
        use_safetensors=True,
        weights_only=True,
        dtype=torch.float32,
    )
    cfg = copy.deepcopy(source.config)
    if scale != 135:
        w, depth = {15: (192, 14), 50: (384, 20)}[scale]
        cfg.hidden_size = w
        cfg.intermediate_size = 8 * w // 3
        cfg.num_attention_heads = w // 64
        cfg.num_key_value_heads = w // 192
        cfg.num_hidden_layers = depth
    cfg.use_cache = False
    return (
        tk,
        cfg,
        source.model.embed_tokens.weight.detach()[:, : cfg.hidden_size]
        .contiguous()
        .cuda(),
    )


def make(cfg: Any, we: Tensor, seed: int) -> Any:
    torch.manual_seed(seed)
    factory: Any = LlamaForCausalLM
    model = factory(cfg).cuda()
    model.model.embed_tokens.weight = nn.Parameter(we, requires_grad=False)
    model.tie_weights()
    assert model.lm_head.weight is model.model.embed_tokens.weight
    return model


def forward(model: Any, x: Tensor, n: int = 1) -> Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z: Tensor = model(x, attention_mask=x.ne(0), logits_to_keep=n).logits.float()
    return z


@torch.no_grad()
def observe(model: Any, x: Tensor) -> Tensor:
    return torch.cat(
        [forward(model, b.cuda())[:, 0, CHOICES].cpu() for b in x.split(64)]  # type: ignore[no-untyped-call]
    )


@torch.no_grad()
def scale_fit(model: Any, x: Tensor) -> list[float]:
    mlp = model.model.layers[0].mlp
    h = model.model.layers[0].post_attention_layernorm(
        model.model.embed_tokens(x.cuda())
    )
    t = mlp.gate_proj(h)[:, :4].double()
    up = mlp.up_proj(h)[:, :4].double()
    return [
        float(
            profile_silu_scale(
                t[:, i : i + 1],
                up[:, i : i + 1],
                F.silu(t[:, i : i + 1]) * up[:, i : i + 1],
            ).item()
        )
        for i in range(4)
    ]


def fit(
    scale: int,
    key: str,
    seed: int,
    tk: Any,
    cfg: Any,
    we: Tensor,
    confirmed: bool = False,
) -> dict[str, Any]:
    if (not confirmed and SEEDS.get(key) != seed) or (confirmed and key != "D"):
        raise PermissionError
    if confirmed:
        from benchmark import require_claim

        require_claim()
    STATE.mkdir(exist_ok=True, parents=True)
    info: dict[str, Any] = {
        "hashes": audit(tk, confirmed),
        "seed": seed,
        "scale": scale,
        "gpu": torch.cuda.get_device_name(),
        "files": {},
    }
    train = tasks("train")
    probe = tokens(tk, [q.prompt for q in tasks("probe")])
    check = tokens(tk, [q.prompt for q in tasks("calibration")])
    for d in range(5):
        model = make(cfg, we, seed)
        info["parameters"] = sum(p.numel() for p in model.parameters())
        rows = [q for q in train if q.family // 8 == d]
        x = tokens(tk, [q.prompt for q in rows]).cuda()
        y = torch.tensor([q.answer for q in rows], device="cuda")
        opt = torch.optim.SGD(model.parameters(), lr=0.003, momentum=0.9)
        trace = []
        for step in range(96):
            i = torch.randint(len(x), (24,), device="cuda")
            z = forward(model, x[i])[:, 0]
            loss = F.cross_entropy(z[:, CHOICES], y[i]) + 0.1 * F.cross_entropy(
                z, y[i] + 32
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if step in (7, 39, 95):
                trace.append(torch.stack([observe(model, b) for b in (probe, check)]))
        if not d:
            info["silu"] = scale_fit(model, probe.flatten().unique()[:96])  # type: ignore[no-untyped-call]
        path = STATE / f"teacher_{scale}_{key}_{d}.safetensors"
        data = {
            k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad
        }
        save_file(data | {"trace": torch.stack(trace)}, str(path))
        info["files"][path.name] = sha(path)
        print(scale, key, d, loss.item(), flush=True)
        del data, model, opt
    (STATE / f"zoo_{scale}_{key}.json").write_text(json.dumps(info, sort_keys=True))
    return info


def restore(model: Any, scale: int, key: str, d: int) -> Tensor:
    path = STATE / f"teacher_{scale}_{key}_{d}.safetensors"
    data = load_file(str(path))
    trace = data.pop("trace")
    missing, extra = model.load_state_dict(data, strict=False)
    assert set(missing) == {"model.embed_tokens.weight", "lm_head.weight"} and not extra
    return trace
