"""Position-balanced twin-swapped exchangeable bigram induction suite (N = 256 = 128 twin pairs).

Constructs a strictly position-balanced associative bigram induction benchmark in which
every twin pair (2k, 2k + 1) shares identical total token length and two distinct interior
positions (p_early, p_late) randomized across the full context window:
  - Prompt 2k places target triple (A, B, C_target) at p_early and 1-gram foil (X, B, C_foil)
    (with X != A and C_foil != C_target) at p_late, ending with query "... A B".
  - Prompt 2k + 1 swaps their exact positions, placing (X, B, C_foil) at p_early and
    (A, B, C_target) at p_late, ending with query "... A B".

Because neither B nor {A, X, C_target, C_foil} appears in the filler background, the set
of prior B token indices {tok_early_b, tok_late_b} is identical across prompts 2k and 2k + 1,
while their immediate successors swap between (C_target, C_foil) and (C_foil, C_target).
Consequently, EVERY B-only positional selection rule (first B, last prior B, B nearest
token/word index idx for every idx in 0..max_len under either tie-breaking convention)
scores identically 1 / 2 on every twin pair (128 / 256 = 50.00% across the suite), and
uniformly cycled target lexical items cap constant-token prediction at <= 4 / 256 (1.5625%).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import gc
import hashlib
import random
import re
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.statistical_analysis import summarize_binomial_metric

EXCHANGEABLE_SINGLE_TOKEN_WORDS: tuple[str, ...] = (
    "copper",
    "silver",
    "golden",
    "iron",
    "north",
    "south",
    "east",
    "west",
    "river",
    "valley",
    "forest",
    "desert",
    "island",
    "harbor",
    "market",
    "bridge",
    "garden",
    "palace",
    "castle",
    "temple",
    "winter",
    "summer",
    "spring",
    "autumn",
    "planet",
    "orbit",
    "shadow",
    "mirror",
    "anchor",
    "column",
    "marble",
    "velvet",
    "timber",
    "fabric",
    "engine",
    "signal",
    "pocket",
    "basket",
    "window",
    "candle",
    "ribbon",
    "button",
    "hammer",
    "shield",
    "banner",
    "crown",
    "yellow",
    "purple",
    "orange",
    "green",
    "white",
    "black",
    "brown",
    "round",
    "quiet",
    "rapid",
    "noble",
    "solid",
    "clear",
    "sharp",
    "grand",
    "fresh",
    "prime",
    "basic",
    "local",
    "solar",
    "royal",
    "civic",
    "urban",
    "rural",
    "vital",
    "moral",
    "legal",
    "final",
    "total",
    "equal",
    "major",
    "minor",
    "outer",
    "inner",
    "metal",
    "stone",
    "glass",
    "paper",
    "wheel",
    "tower",
    "cabin",
    "vessel",
    "pilot",
    "frame",
    "panel",
    "cable",
    "valve",
    "prism",
    "crest",
    "grove",
)


def _normalize_word(text: str) -> str:
    tokens = text.strip().split()
    if not tokens:
        return ""
    return re.sub(r"[^A-Za-z0-9]", "", tokens[0]).lower()


def build_exchangeable_bigram_induction_suite(
    tokenizer: Any,
    *,
    num_pairs: int = 128,
    body_words: int = 64,
    seed: int = 20261222,
) -> list[dict[str, Any]]:
    """Build N = 2 * num_pairs unique position-balanced twin-swapped bigram induction prompts."""
    if num_pairs < 1 or body_words < 20:
        raise ValueError("Require num_pairs >= 1 and body_words >= 20")

    valid_words: list[tuple[str, int]] = []
    for w in EXCHANGEABLE_SINGLE_TOKEN_WORDS:
        ids = tokenizer.encode(" " + w, add_special_tokens=False)
        if len(ids) == 1:
            valid_words.append((w, int(ids[0])))
    if len(valid_words) < 64:
        raise RuntimeError(
            f"Insufficient single-token words ({len(valid_words)}) for exchangeable suite"
        )

    anchor_ids = tokenizer.encode("Log:", add_special_tokens=False)
    if not anchor_ids:
        raise RuntimeError("Tokenizer returned empty encoding for prefix anchor")

    rng = random.Random(seed)
    seen_prompts: set[str] = set()
    items: list[dict[str, Any]] = []

    # Interior slot bounds so triples [pos, pos+1, pos+2] stay strictly inside [2 .. body_words - 5]
    # and never touch the tail query [body_words - 2, body_words - 1].
    min_pos = 2
    max_pos = body_words - 7
    all_valid_slot_pairs = [
        (pe, pl)
        for pe in range(min_pos, max_pos - 3)
        for pl in range(pe + 4, max_pos + 1)
    ]
    if not all_valid_slot_pairs:
        raise RuntimeError("body_words too short for disjoint twin triples")

    pair_idx = 0
    attempts = 0
    while pair_idx < num_pairs:
        attempts += 1
        if attempts > num_pairs * 50:
            raise RuntimeError("Could not build unique exchangeable twin-swap suite")

        p_early, p_late = rng.choice(all_valid_slot_pairs)

        # Cycle target word deterministically across valid_words so constant choice <= ceil(num_pairs/V)*2.
        tgt_entry = valid_words[pair_idx % len(valid_words)]
        pool_rest = [entry for entry in valid_words if entry[0] != tgt_entry[0]]
        chosen_other = rng.sample(pool_rest, 4 + 32)
        (w_a, id_a), (w_b, id_b), (w_x, id_x), (w_c_foil, id_c_foil) = chosen_other[:4]
        w_c_target, id_c_target = tgt_entry
        fillers = chosen_other[4:]

        # Build deterministic pair-unique filler background strictly disjoint from {A, B, C_target, X, C_foil}.
        base_words = [
            fillers[(pos * 11 + pair_idx * 3 + rng.randint(0, 2)) % len(fillers)][0]
            for pos in range(body_words)
        ]
        base_words[body_words - 2] = w_a
        base_words[body_words - 1] = w_b

        words_even = list(base_words)
        words_even[p_early : p_early + 3] = [w_a, w_b, w_c_target]
        words_even[p_late : p_late + 3] = [w_x, w_b, w_c_foil]

        words_odd = list(base_words)
        words_odd[p_early : p_early + 3] = [w_x, w_b, w_c_foil]
        words_odd[p_late : p_late + 3] = [w_a, w_b, w_c_target]

        prompt_even = "Log: " + " ".join(words_even)
        prompt_odd = "Log: " + " ".join(words_odd)
        if (
            prompt_even == prompt_odd
            or prompt_even in seen_prompts
            or prompt_odd in seen_prompts
        ):
            continue

        ids_even = [
            int(t) for t in tokenizer.encode(prompt_even, add_special_tokens=False)
        ]
        ids_odd = [
            int(t) for t in tokenizer.encode(prompt_odd, add_special_tokens=False)
        ]
        if len(ids_even) != len(ids_odd):
            continue

        prior_b_even = [idx for idx, tid in enumerate(ids_even[:-1]) if tid == id_b]
        prior_b_odd = [idx for idx, tid in enumerate(ids_odd[:-1]) if tid == id_b]
        if len(prior_b_even) != 2 or prior_b_even != prior_b_odd:
            continue

        tok_early_b, tok_late_b = prior_b_even[0], prior_b_even[1]
        if not (
            ids_even[-2:] == [id_a, id_b]
            and ids_odd[-2:] == [id_a, id_b]
            and ids_even[tok_early_b - 1 : tok_early_b + 2] == [id_a, id_b, id_c_target]
            and ids_even[tok_late_b - 1 : tok_late_b + 2] == [id_x, id_b, id_c_foil]
            and ids_odd[tok_early_b - 1 : tok_early_b + 2] == [id_x, id_b, id_c_foil]
            and ids_odd[tok_late_b - 1 : tok_late_b + 2] == [id_a, id_b, id_c_target]
        ):
            continue

        # Also ensure neither C_target nor C_foil appears outside {tok_early_b + 1, tok_late_b + 1}
        allowed_c_positions = {tok_early_b + 1, tok_late_b + 1}
        if any(
            tid in (id_c_target, id_c_foil) and idx not in allowed_c_positions
            for idx, tid in enumerate(ids_even)
        ):
            continue

        seen_prompts.add(prompt_even)
        seen_prompts.add(prompt_odd)
        seq_len_tokens = len(ids_even)

        items.append(
            {
                "item_id": 2 * pair_idx,
                "pair_id": pair_idx,
                "twin_role": "target_early_foil_late",
                "prompt": prompt_even,
                "body_words": words_even,
                "token_ids": ids_even,
                "seq_len_tokens": seq_len_tokens,
                "p_early_word": p_early,
                "p_late_word": p_late,
                "b_early_word_idx": p_early + 1,
                "b_late_word_idx": p_late + 1,
                "tok_early_b": tok_early_b,
                "tok_late_b": tok_late_b,
                "target_b_tok_idx": tok_early_b,
                "foil_b_tok_idx": tok_late_b,
                "delta_target_tokens": (seq_len_tokens - 1) - tok_early_b,
                "delta_foil_tokens": (seq_len_tokens - 1) - tok_late_b,
                "a_word": w_a,
                "b_word": w_b,
                "x_foil_prefix_word": w_x,
                "target_word": w_c_target,
                "target_token_id": id_c_target,
                "b_foil_word": w_c_foil,
                "b_foil_token_id": id_c_foil,
                "b_token_id": id_b,
            }
        )
        items.append(
            {
                "item_id": 2 * pair_idx + 1,
                "pair_id": pair_idx,
                "twin_role": "foil_early_target_late",
                "prompt": prompt_odd,
                "body_words": words_odd,
                "token_ids": ids_odd,
                "seq_len_tokens": seq_len_tokens,
                "p_early_word": p_early,
                "p_late_word": p_late,
                "b_early_word_idx": p_early + 1,
                "b_late_word_idx": p_late + 1,
                "tok_early_b": tok_early_b,
                "tok_late_b": tok_late_b,
                "target_b_tok_idx": tok_late_b,
                "foil_b_tok_idx": tok_early_b,
                "delta_target_tokens": (seq_len_tokens - 1) - tok_late_b,
                "delta_foil_tokens": (seq_len_tokens - 1) - tok_early_b,
                "a_word": w_a,
                "b_word": w_b,
                "x_foil_prefix_word": w_x,
                "target_word": w_c_target,
                "target_token_id": id_c_target,
                "b_foil_word": w_c_foil,
                "b_foil_token_id": id_c_foil,
                "b_token_id": id_b,
            }
        )
        pair_idx += 1

    symmetry = audit_exchangeable_symmetry_ceiling(items)
    if symmetry["max_rule_accuracy"] > 0.5000001:
        raise RuntimeError(
            f"Exchangeable symmetry ceiling violated: {symmetry['max_rule_accuracy']}"
        )
    return items


def audit_exchangeable_symmetry_ceiling(
    items: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Verify every B-only positional rule, fixed-index/lag copy, and constant choice <= 50.00%."""
    n = len(items)
    if n == 0 or n % 2 != 0:
        raise ValueError("Expected non-empty even-sized exchangeable item list")

    prompts = [str(it["prompt"]) for it in items]
    if len(set(prompts)) != n:
        raise ValueError("Duplicate prompts found in exchangeable suite")

    max_tok_len = max(len(it["token_ids"]) for it in items)
    max_word_len = max(len(it["body_words"]) for it in items)

    def _prior_b_tok_positions(it: dict[str, Any]) -> list[int]:
        b_id = int(it["b_token_id"])
        tids: list[int] = list(it["token_ids"])
        return [i for i in range(len(tids) - 1) if tids[i] == b_id]

    def _prior_b_word_positions(it: dict[str, Any]) -> list[int]:
        bw = str(it["b_word"])
        words: list[str] = list(it["body_words"])
        return [i for i in range(len(words) - 1) if words[i] == bw]

    # 1. First prior B and last prior B
    first_b_hits = 0
    last_b_hits = 0
    for it in items:
        tids = list(it["token_ids"])
        b_pos = _prior_b_tok_positions(it)
        tgt_id = int(it["target_token_id"])
        if b_pos and tids[b_pos[0] + 1] == tgt_id:
            first_b_hits += 1
        if b_pos and tids[b_pos[-1] + 1] == tgt_id:
            last_b_hits += 1

    # 2. B nearest token index idx for EVERY idx in 0..max_tok_len (both tie-early and tie-late)
    nearest_tok_early_tie: list[int] = []
    nearest_tok_late_tie: list[int] = []
    for idx in range(max_tok_len + 1):
        hits_early = 0
        hits_late = 0
        for it in items:
            tids = list(it["token_ids"])
            b_pos = _prior_b_tok_positions(it)
            tgt_id = int(it["target_token_id"])
            if b_pos:
                pick_e = min(b_pos, key=lambda p: (abs(p - idx), p))
                pick_l = min(b_pos, key=lambda p: (abs(p - idx), -p))
                if tids[pick_e + 1] == tgt_id:
                    hits_early += 1
                if tids[pick_l + 1] == tgt_id:
                    hits_late += 1
        nearest_tok_early_tie.append(hits_early)
        nearest_tok_late_tie.append(hits_late)

    # 3. B nearest body-word index idx for EVERY idx in 0..max_word_len (both tie-early and tie-late)
    nearest_word_early_tie: list[int] = []
    nearest_word_late_tie: list[int] = []
    for idx in range(max_word_len + 1):
        hits_early = 0
        hits_late = 0
        for it in items:
            words = list(it["body_words"])
            b_pos = _prior_b_word_positions(it)
            tgt_w = str(it["target_word"])
            if b_pos:
                pick_e = min(b_pos, key=lambda p: (abs(p - idx), p))
                pick_l = min(b_pos, key=lambda p: (abs(p - idx), -p))
                if words[pick_e + 1] == tgt_w:
                    hits_early += 1
                if words[pick_l + 1] == tgt_w:
                    hits_late += 1
        nearest_word_early_tie.append(hits_early)
        nearest_word_late_tie.append(hits_late)

    # 4. Fixed absolute token position copy token[idx] and fixed relative lag copy token[-lag]
    fixed_pos_hits = [
        sum(
            1
            for it in items
            if idx < len(it["token_ids"])
            and int(it["token_ids"][idx]) == int(it["target_token_id"])
        )
        for idx in range(max_tok_len + 1)
    ]
    fixed_lag_hits = [
        sum(
            1
            for it in items
            if lag <= len(it["token_ids"])
            and int(it["token_ids"][-lag]) == int(it["target_token_id"])
        )
        for lag in range(1, max_tok_len + 1)
    ]

    # 5. Constant word / token prediction across the entire 256-prompt suite
    tgt_counts = Counter(str(it["target_word"]) for it in items)
    best_const_word, best_const_hits = tgt_counts.most_common(1)[0]

    max_b_nearest_tok = max(max(nearest_tok_early_tie), max(nearest_tok_late_tie))
    max_b_nearest_word = max(max(nearest_word_early_tie), max(nearest_word_late_tie))
    max_fixed_pos = max(fixed_pos_hits)
    max_fixed_lag = max(fixed_lag_hits)

    max_all_hits = max(
        first_b_hits,
        last_b_hits,
        max_b_nearest_tok,
        max_b_nearest_word,
        max_fixed_pos,
        max_fixed_lag,
        best_const_hits,
    )
    return {
        "num_prompts": n,
        "num_twin_pairs": n // 2,
        "unique_prompt_count": len(set(prompts)),
        "max_token_length": max_tok_len,
        "max_body_word_length": max_word_len,
        "first_prior_b_hits": first_b_hits,
        "first_prior_b_accuracy": round(first_b_hits / float(n), 6),
        "last_prior_b_hits": last_b_hits,
        "last_prior_b_accuracy": round(last_b_hits / float(n), 6),
        "max_b_nearest_token_idx_hits": max_b_nearest_tok,
        "max_b_nearest_token_idx_accuracy": round(max_b_nearest_tok / float(n), 6),
        "b_nearest_token_idx_hits_tie_early": nearest_tok_early_tie,
        "b_nearest_token_idx_hits_tie_late": nearest_tok_late_tie,
        "max_b_nearest_body_word_idx_hits": max_b_nearest_word,
        "max_b_nearest_body_word_idx_accuracy": round(max_b_nearest_word / float(n), 6),
        "b_nearest_body_word_idx_hits_tie_early": nearest_word_early_tie,
        "b_nearest_body_word_idx_hits_tie_late": nearest_word_late_tie,
        "max_fixed_token_pos_copy_hits": max_fixed_pos,
        "max_fixed_token_pos_copy_accuracy": round(max_fixed_pos / float(n), 6),
        "max_fixed_relative_lag_copy_hits": max_fixed_lag,
        "max_fixed_relative_lag_copy_accuracy": round(max_fixed_lag / float(n), 6),
        "best_constant_choice_word": best_const_word,
        "best_constant_choice_hits": best_const_hits,
        "best_constant_choice_accuracy": round(best_const_hits / float(n), 6),
        "max_rule_hits": max_all_hits,
        "max_rule_accuracy": round(max_all_hits / float(n), 6),
        "ceiling_at_most_half_verified": bool(max_all_hits * 2 <= n),
    }


def audit_legacy_confounded_induction_shortcuts(
    legacy_items: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Quantify the B-nearest-body-index-24 positional shortcut on the legacy variable-offset suite."""
    n = len(legacy_items)
    if n == 0:
        raise ValueError("Expected non-empty legacy_items")

    parsed_words: list[list[str]] = []
    query_b_words: list[str] = []
    target_words: list[str] = []
    for it in legacy_items:
        prompt = str(it["prompt"])
        body = prompt[len("Log: ") :].split()
        parsed_words.append(body)
        query_b_words.append(body[-1])
        target_words.append(str(it["target_word"]))

    max_w_len = max(len(w) for w in parsed_words)
    hits_by_idx: dict[int, int] = {}
    for idx in range(max_w_len):
        hits = 0
        for body, bw, tw in zip(parsed_words, query_b_words, target_words, strict=True):
            prior_b = [p for p in range(len(body) - 1) if body[p] == bw]
            if prior_b:
                pick = min(prior_b, key=lambda p: (abs(p - idx), p))
                if pick + 1 < len(body) and body[pick + 1] == tw:
                    hits += 1
        hits_by_idx[idx] = hits

    best_idx = max(hits_by_idx, key=lambda k: hits_by_idx[k])
    idx24_hits = hits_by_idx.get(24, 0)
    return {
        "num_prompts": n,
        "b_nearest_body_index_24_hits": idx24_hits,
        "b_nearest_body_index_24_accuracy": round(idx24_hits / float(n), 6),
        "best_b_nearest_body_index": best_idx,
        "best_b_nearest_body_index_hits": hits_by_idx[best_idx],
        "best_b_nearest_body_index_accuracy": round(
            hits_by_idx[best_idx] / float(n), 6
        ),
    }


def score_checkpoint_on_exchangeable_suite(
    checkpoint_dir: Path,
    *,
    device_str: str = "mps",
    dtype_str: str = "auto",
    num_pairs: int = 128,
    body_words: int = 64,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Score one checkpoint on the N=256 (128-pair) twin-swapped exchangeable bigram induction suite."""
    device = torch.device(
        device_str
        if (device_str != "mps" or torch.backends.mps.is_available())
        else "cpu"
    )
    torch_dtype: torch.dtype | str
    if device.type == "cpu":
        torch_dtype = torch.float32
    elif dtype_str == "bfloat16":
        torch_dtype = torch.bfloat16
    elif dtype_str == "float16":
        torch_dtype = torch.float16
    else:
        torch_dtype = "auto"

    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint_dir), trust_remote_code=False
    )
    items = build_exchangeable_bigram_induction_suite(
        tokenizer, num_pairs=num_pairs, body_words=body_words, seed=seed
    )
    prompts_blob = "\n".join(str(it["prompt"]) for it in items).encode("utf-8")
    suite_sha256 = hashlib.sha256(prompts_blob).hexdigest()

    model = (
        AutoModelForCausalLM.from_pretrained(
            str(checkpoint_dir),
            dtype=torch_dtype,
            low_cpu_mem_usage=False,
            trust_remote_code=False,
        )
        .to(device)
        .eval()
    )
    try:
        hit_bits: list[int] = []
        foil_bits: list[int] = []
        early_hits = 0
        late_hits = 0
        early_foil_captures = 0
        late_foil_captures = 0

        # Batch forward passes cleanly since every prompt has identical token length!
        batch_size = 32
        with torch.no_grad():
            for start in range(0, len(items), batch_size):
                batch_items = items[start : start + batch_size]
                inp = torch.tensor(
                    [it["token_ids"] for it in batch_items],
                    dtype=torch.long,
                    device=device,
                )
                logits_last = model(input_ids=inp).logits[:, -1, :].float().cpu()
                pred_ids = torch.argmax(logits_last, dim=-1).tolist()
                for it, pred_id in zip(batch_items, pred_ids, strict=True):
                    pred_str = _normalize_word(
                        str(tokenizer.decode([int(pred_id)], skip_special_tokens=True))
                    )
                    is_hit = int(
                        int(pred_id) == int(it["target_token_id"])
                        or pred_str == str(it["target_word"]).lower()
                    )
                    is_foil = int(
                        (not is_hit)
                        and (
                            int(pred_id) == int(it["b_foil_token_id"])
                            or pred_str == str(it["b_foil_word"]).lower()
                        )
                    )
                    hit_bits.append(is_hit)
                    foil_bits.append(is_foil)
                    if it["twin_role"] == "target_early_foil_late":
                        early_hits += is_hit
                        early_foil_captures += is_foil
                    else:
                        late_hits += is_hit
                        late_foil_captures += is_foil

        both_twins_correct = sum(
            1
            for k in range(num_pairs)
            if hit_bits[2 * k] == 1 and hit_bits[2 * k + 1] == 1
        )
        stat = summarize_binomial_metric(hit_bits, fixed_chance=0.0)
        foil_stat = summarize_binomial_metric(foil_bits, fixed_chance=0.0)
        return {
            "suite_prompts_sha256": suite_sha256,
            "n": len(items),
            "num_twin_pairs": num_pairs,
            "correct": stat["correct"],
            "rate": stat["rate"],
            "wilson_95": stat["wilson_95"],
            "clopper_pearson_95": stat["clopper_pearson_95"],
            "b_foil_capture_count": foil_stat["correct"],
            "b_foil_capture_rate": foil_stat["rate"],
            "b_foil_capture_wilson_95": foil_stat["wilson_95"],
            "target_early_foil_late_correct": early_hits,
            "target_early_foil_late_rate": round(early_hits / float(num_pairs), 6),
            "target_early_foil_late_b_foil_captures": early_foil_captures,
            "foil_early_target_late_correct": late_hits,
            "foil_early_target_late_rate": round(late_hits / float(num_pairs), 6),
            "foil_early_target_late_b_foil_captures": late_foil_captures,
            "both_twins_correct_pairs": both_twins_correct,
            "both_twins_correct_pair_rate": round(
                both_twins_correct / float(num_pairs), 6
            ),
            "target_hit_bitstring": "".join(str(b) for b in hit_bits),
            "b_foil_capture_bitstring": "".join(str(b) for b in foil_bits),
        }
    finally:
        del model
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        gc.collect()


def main() -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Score a checkpoint on the N=256 exchangeable twin-swap bigram induction suite."
    )
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    res = score_checkpoint_on_exchangeable_suite(
        args.checkpoint_dir, device_str=args.device, dtype_str=args.dtype
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(res, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
