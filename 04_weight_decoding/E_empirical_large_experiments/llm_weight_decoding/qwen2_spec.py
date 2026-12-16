"""Qwen2.5-1.5B tensor inventory, dense-trunk verification and format tags.

Standard library only, so the census and the unit tests can run anywhere.
"""

from __future__ import annotations

import re
from typing import Any

QWEN2P5_1P5B: dict[str, int] = {
    "hidden_size": 1536,
    "intermediate_size": 8960,
    "num_hidden_layers": 28,
    "num_attention_heads": 12,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "vocab_size": 151936,
}

LINEAR_ROLES: tuple[str, ...] = ("q", "k", "v", "o", "gate", "up", "down")
NORM_ROLES: tuple[str, ...] = ("input_layernorm", "post_attention_layernorm")
BIAS_ROLES: tuple[str, ...] = ("q", "k", "v")
ALLOWED_DENSE_DTYPES = frozenset({"BF16", "F16", "F32"})

# Substrings that only appear in adapter, packed or quantized checkpoints.
FORBIDDEN_NAME_MARKERS: tuple[str, ...] = (
    "lora_",
    "lora.",
    "qweight",
    "qzeros",
    "scales",
    "g_idx",
    "weight_scale",
    "input_scale",
    "absmax",
    "quant_map",
    "quant_state",
    ".SCB",
    "weight_format",
)

_REASONING_NAME = re.compile(
    r"reason|think|long-?cot|(?:^|[-_/.])(?:r1|cot|o1)(?:$|[-_/.])", re.I
)


def linear_name(layer: int, role: str) -> str:
    block = "self_attn" if role in ("q", "k", "v", "o") else "mlp"
    return f"model.layers.{layer}.{block}.{role}_proj.weight"


def norm_name(layer: int | None, role: str = "") -> str:
    if layer is None:
        return "model.norm.weight"
    return f"model.layers.{layer}.{role}.weight"


def bias_name(layer: int, role: str) -> str:
    return f"model.layers.{layer}.self_attn.{role}_proj.bias"


def linear_shape(role: str, spec: dict[str, int] = QWEN2P5_1P5B) -> list[int]:
    hid, inter = spec["hidden_size"], spec["intermediate_size"]
    kv = spec["num_key_value_heads"] * spec["head_dim"]
    return {
        "q": [hid, hid],
        "k": [kv, hid],
        "v": [kv, hid],
        "o": [hid, hid],
        "gate": [inter, hid],
        "up": [inter, hid],
        "down": [hid, inter],
    }[role]


def trunk_linear_entries(
    spec: dict[str, int] = QWEN2P5_1P5B,
) -> list[tuple[str, int, str, list[int]]]:
    """`(name, layer, role, shape)` for every decoded linear matrix (196)."""
    return [
        (linear_name(i, r), i, r, linear_shape(r, spec))
        for i in range(spec["num_hidden_layers"])
        for r in LINEAR_ROLES
    ]


def trunk_norm_entries(
    spec: dict[str, int] = QWEN2P5_1P5B,
) -> list[tuple[str, int, str, list[int]]]:
    """`(name, layer, role, shape)` for every RMSNorm scale vector (57)."""
    hid = spec["hidden_size"]
    out = [
        (norm_name(i, r), i, r, [hid])
        for i in range(spec["num_hidden_layers"])
        for r in NORM_ROLES
    ]
    out.append((norm_name(None), spec["num_hidden_layers"], "final_norm", [hid]))
    return out


def trunk_bias_entries(
    spec: dict[str, int] = QWEN2P5_1P5B,
) -> list[tuple[str, int, str, list[int]]]:
    kv = spec["num_key_value_heads"] * spec["head_dim"]
    size = {"q": spec["hidden_size"], "k": kv, "v": kv}
    return [
        (bias_name(i, r), i, r, [size[r]])
        for i in range(spec["num_hidden_layers"])
        for r in BIAS_ROLES
    ]


def verify_dense_trunk(
    tensors: dict[str, dict[str, Any]], spec: dict[str, int] = QWEN2P5_1P5B
) -> dict[str, Any]:
    """Check a safetensors header map for a complete dense trunk."""
    failures: list[str] = []
    forbidden = sorted(
        n for n in tensors if any(m in n for m in FORBIDDEN_NAME_MARKERS)
    )
    if forbidden:
        failures.append(f"adapter_or_quant_tensors:{len(forbidden)}")
    bad_dtypes = sorted(
        {m["dtype"] for m in tensors.values()} - ALLOWED_DENSE_DTYPES
    )
    if bad_dtypes:
        failures.append(f"non_dense_dtypes:{','.join(bad_dtypes)}")
    n_lin = n_norm = n_bias = 0
    trunk_dtypes: set[str] = set()
    groups = (
        (trunk_linear_entries(spec), "linear"),
        (trunk_norm_entries(spec), "norm"),
        (trunk_bias_entries(spec), "bias"),
    )
    for entries, kind in groups:
        for name, _layer, _role, shape in entries:
            meta = tensors.get(name)
            if meta is None:
                failures.append(f"missing:{name}")
                continue
            if list(meta["shape"]) != shape:
                failures.append(f"shape:{name}={meta['shape']}")
                continue
            trunk_dtypes.add(meta["dtype"])
            n_lin += kind == "linear"
            n_norm += kind == "norm"
            n_bias += kind == "bias"
    if len(trunk_dtypes) > 1:
        failures.append(f"mixed_trunk_dtypes:{','.join(sorted(trunk_dtypes))}")
    emb = tensors.get("model.embed_tokens.weight")
    if emb is None or emb["shape"][1:] != [spec["hidden_size"]]:
        failures.append("missing_or_bad_embed_tokens")
    return {
        "n_linear_matrices": n_lin,
        "n_rmsnorm_vectors": n_norm,
        "n_qkv_bias_vectors": n_bias,
        "n_tensors_total": len(tensors),
        "trunk_dtype": sorted(trunk_dtypes)[0] if len(trunk_dtypes) == 1 else None,
        "embed_rows": emb["shape"][0] if emb else None,
        "has_untied_lm_head": "lm_head.weight" in tensors,
        "forbidden_tensor_examples": forbidden[:5],
        "failures": failures[:20],
    }


def classify_format(
    repo_id: str,
    tags: list[str],
    chat_template: str | None,
    eos_token: str | None,
    added_tokens: set[str],
) -> tuple[str, list[str]]:
    """Interface tag used to firewall target synthesis.

    Returns one of `long_cot_think_tagged`, `chat_instruct_compatible`,
    `base_completion` or `nonstandard_template`, plus the evidence used.
    """
    template = chat_template or ""
    evidence: list[str] = []
    if "<think>" in template:
        evidence.append("chat_template_contains_think")
    if "<think>" in added_tokens:
        evidence.append("think_added_token")
    own_tags = [t for t in tags if not t.startswith(("dataset:", "base_model:"))]
    name_hits = [s for s in [repo_id, *own_tags] if _REASONING_NAME.search(s)]
    if name_hits:
        evidence.append(f"reasoning_name_or_tag:{name_hits[0]}")
    if evidence:
        return "long_cot_think_tagged", evidence
    chatml = "<|im_start|>" in template
    if chatml and eos_token == "<|im_end|>":
        return "chat_instruct_compatible", ["chatml_template", "eos=<|im_end|>"]
    if eos_token == "<|endoftext|>" or not template:
        return "base_completion", [f"eos={eos_token}", f"chatml={chatml}"]
    return "nonstandard_template", [f"eos={eos_token}", f"chatml={chatml}"]
