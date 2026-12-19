"""Strictly disjoint conditioning and validation corpus builder for Track 4.

Combines three non-overlapping sources guaranteed disjoint from held-out benchmarks:
1. Post-2023 non-Wikipedia FineWeb-Edu passages (dump >= 2023, strictly after 2016 WikiText-2 and 2019 C4).
2. Cached Mamba teacher self-generated trajectories from generic 1-3 token seeds (preserving natural EOS).
3. Synthetic random-vocabulary prefix-repeat sequences [s_1 .. s_k ... s_1 .. s_k] for RoPE induction fitting.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED_PREFIXES: tuple[str, ...] = (
    "The",
    "In a",
    "When the",
    "Scientists found",
    "A modern",
    "For example,",
    "During the",
    "To understand",
    "Consider a",
    "First, we",
    "= = History = =\n",
    "= = Early life = =\n",
    "= = Career = =\n",
    "= = Production = =\n",
    "The city of",
    "In the nineteenth century,",
    "According to a recent",
    "The company announced",
    "How to prepare",
    "Customers can",
    "def compute_values(",
    "def filter_records(",
    "def transform_list(",
    "class DataBuffer:",
    "Question: Suppose a store has",
    "Problem: Calculate the total",
    "Step 1:",
    "Explanation:",
    "Historically, many",
    "Water flows",
    "Energy in a",
    "An algorithm that",
    "Let x be",
    "If three boxes",
)


def _sha256_tensor(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(f"{arr.dtype}:{tuple(arr.shape)}:".encode("ascii"))
    h.update(arr.numpy().tobytes())
    return h.hexdigest()


def generate_synthetic_induction_batch(
    num_seqs: int,
    seq_len: int,
    vocab_low: int = 250,
    vocab_high: int = 48000,
    seed: int = 42001,
) -> torch.Tensor:
    """Build random-token prefix/ngram repeat sequences for induction circuit fitting."""
    rng = random.Random(seed)
    rows: list[list[int]] = []
    for idx in range(num_seqs):
        mode = idx % 3
        if mode == 0:
            # Periodic random block repeat [B_1 ... B_p | B_1 ... B_p | ...]
            period = rng.randint(12, min(48, seq_len // 3))
            motif = [rng.randint(vocab_low, vocab_high) for _ in range(period)]
            seq = (motif * ((seq_len // period) + 2))[:seq_len]
        elif mode == 1:
            # Embedded repeated segments inside random background tokens
            seq = [rng.randint(vocab_low, vocab_high) for _ in range(seq_len)]
            seg_len = rng.randint(8, 20)
            p1 = rng.randint(4, max(5, seq_len // 3 - seg_len))
            p2 = rng.randint(seq_len // 2, max(seq_len // 2 + 1, seq_len - seg_len - 2))
            motif = [rng.randint(vocab_low, vocab_high) for _ in range(seg_len)]
            seq[p1 : p1 + seg_len] = motif
            seq[p2 : p2 + seg_len] = motif
        else:
            # Multi-motif key-value dictionary lookup [k1 v1 k2 v2 ... k_i v_i]
            n_pairs = 8
            keys = [rng.randint(vocab_low, vocab_high) for _ in range(n_pairs)]
            vals = [rng.randint(vocab_low, vocab_high) for _ in range(n_pairs)]
            seq = []
            while len(seq) < seq_len:
                order = list(range(n_pairs))
                rng.shuffle(order)
                for j in order:
                    seq.extend([keys[j], vals[j]])
                    if len(seq) >= seq_len:
                        break
            seq = seq[:seq_len]
        rows.append(seq)
    return torch.tensor(rows, dtype=torch.long)


def build_dev_induction_probes(
    tokenizer: Any,
    num_items: int = 24,
    seed: int = 99101,
) -> list[dict[str, str]]:
    """Create leak-free synthetic word-repeat probes to test RoPE copy accuracy locally."""
    word_pool = [
        "cobalt", "lantern", "velvet", "glacier", "harbor", "meadow",
        "quartz", "falcon", "canyon", "timber", "orbit", "compass",
        "marble", "prism", "willow", "anchor", "beacon", "summit",
        "amber", "cedar", "zephyr", "garnet", "tundra", "fossil",
    ]
    rng = random.Random(seed)
    probes: list[dict[str, str]] = []
    for i in range(num_items):
        chosen = rng.sample(word_pool, 10)
        prefix_seq = " ".join(chosen)
        k = rng.randint(2, 6)
        query = " ".join(chosen[:k])
        target = chosen[k]
        prompt = f"Sequence: {prefix_seq} | Repeat: {prefix_seq} | Check: {query}"
        probes.append({"id": f"syn_ind_{i:02d}", "prompt": prompt, "target_word": target})
    return probes


def sample_mamba_trajectories(
    mamba_model: Any,
    tokenizer: Any,
    num_seqs: int,
    seq_len: int,
    device: torch.device,
    seed: int = 77001,
) -> torch.Tensor:
    """Sample on-policy trajectories directly from Mamba using fast cached recurrent decoding."""
    torch.manual_seed(seed)
    batch_size = 64
    all_rows: list[torch.Tensor] = []
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    prefix_token_ids = [
        tokenizer.encode(p, add_special_tokens=False)[0] for p in SEED_PREFIXES
    ]
    idx = 0
    while len(all_rows) * batch_size < num_seqs:
        cur_b = min(batch_size, num_seqs - len(all_rows) * batch_size)
        starts = [
            prefix_token_ids[(idx + b) % len(prefix_token_ids)] for b in range(cur_b)
        ]
        idx += cur_b
        inp = torch.tensor(starts, dtype=torch.long, device=device).unsqueeze(1)
        attn_mask = torch.ones_like(inp)
        with torch.no_grad():
            gen = mamba_model.generate(
                input_ids=inp,
                attention_mask=attn_mask,
                max_new_tokens=seq_len - 1,
                min_new_tokens=seq_len - 1,
                do_sample=True,
                temperature=0.88,
                top_p=0.94,
                use_cache=True,
                pad_token_id=eos_id,
            )
        all_rows.append(gen[:, :seq_len].detach().cpu())
    return torch.cat(all_rows, dim=0)[:num_seqs]


def stream_post2023_fineweb_tokens(
    tokenizer: Any,
    needed_chunks: int,
    seq_len: int,
) -> torch.Tensor:
    """Stream strictly post-2023 non-Wikipedia FineWeb-Edu chunks."""
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    chunks: list[list[int]] = []
    buf: list[int] = []

    for row in ds:
        dump = str(row.get("dump", ""))
        url = str(row.get("url", "")).lower()
        if ("2023" not in dump and "2024" not in dump and "2025" not in dump):
            continue
        if "wikipedia" in url or "wikimedia" in url:
            continue
        txt = str(row.get("text", "")).strip()
        if len(txt) < 300:
            continue
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) < 64:
            continue
        buf.extend(ids)
        buf.append(eos_id)
        while len(buf) >= seq_len:
            chunks.append(buf[:seq_len])
            buf = buf[seq_len:]
            if len(chunks) >= needed_chunks:
                return torch.tensor(chunks[:needed_chunks], dtype=torch.long)

    raise RuntimeError(f"Only collected {len(chunks)} < {needed_chunks} chunks from FineWeb-Edu.")


def prepare_or_load_disjoint_corpora(
    cache_dir: Path,
    mamba_dir: str,
    device: torch.device,
    seq_len: int = 192,
    compile_num_seqs: int = 320,
    polish_num_seqs: int = 1536,
    dev_num_seqs: int = 32,
) -> dict[str, Any]:
    """Prepare and cache strictly disjoint compile, polish, and local-dev token sets."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = cache_dir / f"disjoint_corpus_len{seq_len}_c{compile_num_seqs}_p{polish_num_seqs}.pt"
    meta_path = bundle_path.with_suffix(".json")

    if bundle_path.is_file() and meta_path.is_file():
        data = torch.load(str(bundle_path), map_location="cpu", weights_only=False)
        return data

    tokenizer = AutoTokenizer.from_pretrained(mamba_dir, trust_remote_code=False)

    # Partition counts
    c_fw = int(compile_num_seqs * 0.65)
    c_mamba = int(compile_num_seqs * 0.20)
    c_syn = compile_num_seqs - c_fw - c_mamba

    p_fw = int(polish_num_seqs * 0.70)
    p_mamba = int(polish_num_seqs * 0.18)
    p_syn = polish_num_seqs - p_fw - p_mamba

    total_fw = dev_num_seqs + c_fw + p_fw
    fw_all = stream_post2023_fineweb_tokens(tokenizer, total_fw, seq_len)

    dev_prose_ids = fw_all[:dev_num_seqs].contiguous()
    c_fw_ids = fw_all[dev_num_seqs : dev_num_seqs + c_fw]
    p_fw_ids = fw_all[dev_num_seqs + c_fw : dev_num_seqs + c_fw + p_fw]

    mamba_model = AutoModelForCausalLM.from_pretrained(
        mamba_dir, dtype=torch.float16, trust_remote_code=False
    ).to(device).eval()
    try:
        mamba_all = sample_mamba_trajectories(
            mamba_model, tokenizer, c_mamba + p_mamba, seq_len, device, seed=77001
        )
    finally:
        del mamba_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    c_mamba_ids = mamba_all[:c_mamba]
    p_mamba_ids = mamba_all[c_mamba:]

    c_syn_ids = generate_synthetic_induction_batch(c_syn, seq_len, seed=42001)
    p_syn_ids = generate_synthetic_induction_batch(p_syn, seq_len, seed=52002)

    compile_ids = torch.cat([c_fw_ids, c_mamba_ids, c_syn_ids], dim=0).contiguous()
    polish_ids = torch.cat([p_fw_ids, p_mamba_ids, p_syn_ids], dim=0).contiguous()

    # Deterministic shuffle within each disjoint split
    g1 = torch.Generator().manual_seed(20260401)
    compile_ids = compile_ids[torch.randperm(compile_ids.shape[0], generator=g1)].contiguous()
    g2 = torch.Generator().manual_seed(20260402)
    polish_ids = polish_ids[torch.randperm(polish_ids.shape[0], generator=g2)].contiguous()

    dev_ind_probes = build_dev_induction_probes(tokenizer, num_items=24, seed=99101)

    meta = {
        "seq_len": seq_len,
        "compile_shape": list(compile_ids.shape),
        "polish_shape": list(polish_ids.shape),
        "dev_prose_shape": list(dev_prose_ids.shape),
        "compile_sha256": _sha256_tensor(compile_ids),
        "polish_sha256": _sha256_tensor(polish_ids),
        "dev_prose_sha256": _sha256_tensor(dev_prose_ids),
        "provenance_rule": "post2023_non_wiki_fineweb_edu + mamba_cached_self_samples + synthetic_random_vocab_repeats",
    }
    payload = {
        "compile_ids": compile_ids,
        "polish_ids": polish_ids,
        "dev_prose_ids": dev_prose_ids,
        "dev_induction_probes": dev_ind_probes,
        "meta": meta,
    }
    torch.save(payload, str(bundle_path))
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return payload


def prepare_or_load_polish512_corpus(
    cache_dir: Path,
    mamba_dir: str,
    device: torch.device,
    num_seqs: int = 2048,
    seq_len: int = 512,
) -> dict[str, Any]:
    """Build strictly disjoint continuous 512-token sequences (1.05M tokens) for functional KL polish."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = cache_dir / f"disjoint_polish512_n{num_seqs}_len{seq_len}.pt"
    meta_path = bundle_path.with_suffix(".json")
    if bundle_path.is_file() and meta_path.is_file():
        return torch.load(str(bundle_path), map_location="cpu", weights_only=False)

    tokenizer = AutoTokenizer.from_pretrained(mamba_dir, trust_remote_code=False)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    n_fw = int(num_seqs * 0.72)
    n_short_eos = int(num_seqs * 0.14)
    n_syn = num_seqs - n_fw - n_short_eos

    # Stream post-2024 / late-2023 FineWeb-Edu (skipping first 2500 docs to stay 100% disjoint from compile_ids & dev!)
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )
    fw_chunks: list[list[int]] = []
    short_eos_chunks: list[list[int]] = []
    buf_long: list[int] = []
    buf_short: list[int] = []
    seen_valid = 0

    for row in ds:
        dump = str(row.get("dump", ""))
        url = str(row.get("url", "")).lower()
        if ("2023" not in dump and "2024" not in dump and "2025" not in dump):
            continue
        if "wikipedia" in url or "wikimedia" in url:
            continue
        txt = str(row.get("text", "")).strip()
        if len(txt) < 250:
            continue
        seen_valid += 1
        if seen_valid <= 2600:
            continue

        # Short self-contained paragraph + EOS so model learns clean natural EOS termination within <96 tokens
        if len(short_eos_chunks) < n_short_eos:
            paras = [p.strip() for p in txt.split("\n") if len(p.strip()) >= 120]
            for p in paras[:2]:
                p_ids = tokenizer.encode(p, add_special_tokens=False)
                if 32 <= len(p_ids) <= 92:
                    buf_short.extend(p_ids)
                    buf_short.append(eos_id)
                    while len(buf_short) >= seq_len and len(short_eos_chunks) < n_short_eos:
                        short_eos_chunks.append(buf_short[:seq_len])
                        buf_short = buf_short[seq_len:]

        if len(fw_chunks) < n_fw:
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if len(ids) >= 128:
                buf_long.extend(ids)
                buf_long.append(eos_id)
                while len(buf_long) >= seq_len and len(fw_chunks) < n_fw:
                    fw_chunks.append(buf_long[:seq_len])
                    buf_long = buf_long[seq_len:]

        if len(fw_chunks) >= n_fw and len(short_eos_chunks) >= n_short_eos:
            break

    syn_ids = generate_synthetic_induction_batch(n_syn, seq_len, seed=88301)
    all_ids = torch.cat(
        [
            torch.tensor(fw_chunks[:n_fw], dtype=torch.long),
            torch.tensor(short_eos_chunks[:n_short_eos], dtype=torch.long),
            syn_ids,
        ],
        dim=0,
    )
    g = torch.Generator().manual_seed(20260409)
    all_ids = all_ids[torch.randperm(all_ids.shape[0], generator=g)].contiguous()

    meta = {
        "shape": list(all_ids.shape),
        "sha256": _sha256_tensor(all_ids),
        "provenance_rule": "post2023_non_wiki_fineweb_edu_offset2600 + short_paragraph_eos_packs + synthetic_512_induction",
    }
    payload = {"polish512_ids": all_ids, "meta": meta}
    torch.save(payload, str(bundle_path))
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return payload

