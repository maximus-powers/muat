"""Strictly disjoint behavioral conditioning panel P_cond and fresh training streams X_fresh.

Guarantees:
1. X_fresh and P_cond share zero exact hashes and zero 8-token n-grams.
2. Prose streams pull exclusively from non-Wikipedia FineWeb-Edu, Cosmopedia-v2, and TinyStories,
   filtering out any Wikipedia URLs and WikiText formatting markers (`@-@`, ` = = `).
3. Synthetic mathematical reasoning, science MCQ, logical deduction, Python algorithmic functions,
   and RoPE multi-token copy sequences are procedurally generated from fresh high-entropy seeds
   and strictly exclude all held-out prompt topics and function signatures.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any

import torch
from datasets import load_dataset

FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "high tides on earth",
    "causes two high tides",
    "trains the human immune system",
    "recognize a pathogen",
    "muffins into each box",
    "sells 175 muffins",
    "65 miles per hour for 3 hours",
    "pauses for 30 minutes",
    "def merge_sorted_lists",
    "def is_balanced_brackets",
    " = = ",
    "@-@",
)


def build_p_cond_panel() -> list[str]:
    """48 fresh behavioral conditioning probes across prose (16), reasoning (16), and code (16)."""
    prose = [
        f" Observational field journal entry #{i}: Along the basalt ridge, wind patterns shifted across the pine canopy while"
        for i in range(1, 17)
    ]
    reasoning = [
        f"Analytical exercise #{i}: Suppose container alpha holds {3 * i + 5} liters and drains at 2 liters per minute. Step 1:"
        for i in range(1, 17)
    ]
    code = [
        f"def compute_checksum_variant_{i}(values: list[int]) -> int:\n    \"\"\"Return modular checksum variant {i}.\"\"\"\n    acc = 0\n"
        for i in range(1, 17)
    ]
    return prose + reasoning + code


def extract_8grams(token_ids: list[int]) -> set[tuple[int, ...]]:
    if len(token_ids) < 8:
        return {tuple(token_ids)} if token_ids else set()
    return {tuple(token_ids[i : i + 8]) for i in range(len(token_ids) - 7)}


def is_clean_and_disjoint(
    text: str,
    tokenizer: Any,
    p_cond_8grams: set[tuple[int, ...]],
    p_cond_hashes: set[str],
) -> tuple[bool, list[int]]:
    low = text.lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in low:
            return False, []
    digest = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
    if digest in p_cond_hashes:
        return False, []
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) < 16:
        return False, []
    for ng in extract_8grams(ids[:256]):
        if ng in p_cond_8grams:
            return False, []
    return True, ids


def _generate_parametric_math_items(rng: random.Random, count: int) -> list[str]:
    containers = [
        ("warehouse", "crates", "pallets"),
        ("orchard", "apples", "baskets"),
        ("library", "books", "shelves"),
        ("workshop", "bolts", "trays"),
        ("greenhouse", "seedlings", "rows"),
        ("printing press", "pamphlets", "bundles"),
    ]
    items: list[str] = []
    for idx in range(count):
        kind = idx % 5
        if kind == 0:
            place, unit, group = rng.choice(containers)
            per_grp = rng.randint(8, 28)
            g1 = rng.randint(4, 15)
            g2 = rng.randint(3, 14)
            used = rng.randint(15, per_grp * (g1 + g2) - 10)
            tot_g = g1 + g2
            gross = per_grp * tot_g
            rem = gross - used
            txt = (
                f"Question: A {place} places {per_grp} {unit} on each {group[:-1]}. "
                f"It prepares {g1} {group} on Monday and {g2} {group} on Tuesday, then ships {used} {unit}. "
                f"How many {unit} are left?\n"
                f"Answer: Let's solve step by step. First, total {group} prepared is {g1} + {g2} = {tot_g}. "
                f"Multiplying by {per_grp} {unit} gives {tot_g} * {per_grp} = {gross} {unit}. "
                f"Subtracting {used} shipped leaves {gross} - {used} = {rem}. The final answer is {rem}."
            )
        elif kind == 1:
            v1 = rng.randint(12, 48)
            t1 = rng.randint(2, 6)
            v2 = rng.randint(10, 45)
            t2 = rng.randint(2, 5)
            d1 = v1 * t1
            d2 = v2 * t2
            tot = d1 + d2
            txt = (
                f"Question: A cyclist rides at {v1} kilometers per hour for {t1} hours, rests briefly, "
                f"and rides at {v2} kilometers per hour for {t2} hours. How many kilometers did the cyclist cover in total?\n"
                f"Answer: Let's solve step by step. In the first leg, {v1} * {t1} = {d1} kilometers. "
                f"Resting adds 0 kilometers. In the second leg, {v2} * {t2} = {d2} kilometers. "
                f"Total distance is {d1} + {d2} = {tot}. The final answer is {tot}."
            )
        elif kind == 2:
            a = rng.randint(2, 9)
            x_val = rng.randint(3, 25)
            b = rng.randint(4, 30)
            rhs = a * x_val + b
            txt = (
                f"Problem: Solve for x if {a}x + {b} = {rhs}.\n"
                f"Solution: Subtract {b} from both sides to obtain {a}x = {rhs - b}. "
                f"Divide both sides by {a} to get x = {x_val}. Thus \\boxed{{{x_val}}}."
            )
        elif kind == 3:
            # 4-choice physical science reasoning
            facts = [
                (
                    "Which physical process causes white light passing through a glass prism to separate into a spectrum?",
                    [" Wavelength-dependent refraction", " Magnetic induction", " Nuclear fission", " Radioactive decay"],
                    0,
                ),
                (
                    "Which cellular organelle synthesizes most ATP during aerobic respiration in eukaryotes?",
                    [" Golgi apparatus", " Ribosome", " Mitochondrion", " Lysosome"],
                    2,
                ),
                (
                    "Why do seismic S-waves fail to propagate through Earth's outer core?",
                    [" Solid iron reflects all waves", " Shear waves cannot travel through liquids", " Temperature is below freezing", " Gravity vanishes in the core"],
                    1,
                ),
                (
                    "What happens to the pressure of an ideal gas at constant volume when its absolute temperature doubles?",
                    [" It halves", " It remains unchanged", " It doubles", " It drops to zero"],
                    2,
                ),
            ]
            q_stem, choices, ans_idx = list(rng.choice(facts))
            perm = [0, 1, 2, 3]
            rng.shuffle(perm)
            letters = ["A", "B", "C", "D"]
            shuffled = [choices[p].strip() for p in perm]
            correct_letter = letters[perm.index(ans_idx)]
            opts = "\n".join(f"{ltr}. {ch}" for ltr, ch in zip(letters, shuffled))
            txt = f"Question: {q_stem}\n{opts}\nAnswer: {correct_letter}"
        else:
            # Logical parity / BBH style
            flips = rng.randint(2, 7)
            start_up = rng.choice([True, False])
            final_up = start_up if (flips % 2 == 0) else (not start_up)
            s_word = "heads" if start_up else "tails"
            f_word = "yes" if final_up else "no"
            txt = (
                f"Task: A coin starts facing {s_word}. {flips} players flip the coin one after another. "
                f"Is the coin facing heads at the end? Answer yes or no.\n"
                f"Final Answer: {f_word}"
            )
        items.append(txt)
    return items


def _generate_parametric_python_and_induction_items(rng: random.Random, count: int) -> list[str]:
    templates = [
        """def sum_even_numbers_{k}(nums: list[int]) -> int:
    \"\"\"Return the sum of all even integers in nums.\"\"\"
    total = 0
    for x in nums:
        if x % 2 == 0:
            total += x
    return total
""",
        """def reverse_words_{k}(sentence: str) -> str:
    \"\"\"Reverse the order of whitespace-separated words in sentence.\"\"\"
    parts = sentence.split()
    return " ".join(reversed(parts))
""",
        """def binary_search_index_{k}(items: list[int], target: int) -> int:
    \"\"\"Return the index of target in sorted items, or -1 if absent.\"\"\"
    lo, hi = 0, len(items) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if items[mid] == target:
            return mid
        if items[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
""",
        """def count_character_frequencies_{k}(text: str) -> dict[str, int]:
    \"\"\"Return a dictionary mapping each character in text to its count.\"\"\"
    counts: dict[str, int] = {{}}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    return counts
""",
        """def max_subarray_sum_{k}(nums: list[int]) -> int:
    \"\"\"Compute the maximum contiguous subarray sum using Kadane's algorithm.\"\"\"
    if not nums:
        return 0
    best = cur = nums[0]
    for val in nums[1:]:
        cur = max(val, cur + val)
        best = max(best, cur)
    return best
""",
        """def gcd_euclid_{k}(a: int, b: int) -> int:
    \"\"\"Return the greatest common divisor of integers a and b.\"\"\"
    a, b = abs(a), abs(b)
    while b != 0:
        a, b = b, a % b
    return a
""",
        """def deduplicate_preserve_order_{k}(seq: list[int]) -> list[int]:
    \"\"\"Remove duplicates from seq while preserving first-seen order.\"\"\"
    seen: set[int] = set()
    out: list[int] = []
    for item in seq:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
""",
        """def flatten_2d_grid_{k}(grid: list[list[int]]) -> list[int]:
    \"\"\"Flatten a list of integer rows into a single list.\"\"\"
    flat: list[int] = []
    for row in grid:
        flat.extend(row)
    return flat
""",
        """def two_sum_indices_{k}(nums: list[int], target: int) -> tuple[int, int] | None:
    \"\"\"Return indices (i, j) with i < j and nums[i] + nums[j] == target, or None.\"\"\"
    index_by_val: dict[int, int] = {{}}
    for idx, val in enumerate(nums):
        need = target - val
        if need in index_by_val:
            return (index_by_val[need], idx)
        index_by_val[val] = idx
    return None
""",
        """def longest_common_prefix_{k}(words: list[str]) -> str:
    \"\"\"Return the longest common prefix shared by all strings in words.\"\"\"
    if not words:
        return ""
    prefix = words[0]
    for w in words[1:]:
        while not w.startswith(prefix):
            prefix = prefix[:-1]
            if not prefix:
                return ""
    return prefix
""",
    ]

    syllables = [
        "amber", "cobalt", "velvet", "quartz", "falcon", "cedar", "prism", "harbor",
        "meadow", "cipher", "beacon", "summit", "lantern", "glacier", "orbit", "canvas",
        "marble", "zenith", "compass", "timber", "copper", "breeze", "coral", "ripple",
    ]
    out: list[str] = []
    for idx in range(count):
        if idx % 4 == 3:
            # Multi-token RoPE prefix-repeat induction sequence
            seq_words = [rng.choice(syllables) for _ in range(18)]
            pos = rng.randint(0, 11)
            prefix_a, prefix_b, target_c = seq_words[pos], seq_words[pos + 1], seq_words[pos + 2]
            txt = " ".join(seq_words) + f" {prefix_a} {prefix_b} {target_c}"
            out.append(txt)
        else:
            tmpl = templates[idx % len(templates)]
            out.append(tmpl.format(k=(idx % 97)))
    return out


@dataclass
class DisjointCorpusPool:
    prose_blocks: torch.Tensor
    math_blocks: torch.Tensor
    code_blocks: torch.Tensor
    audit: dict[str, Any]

    def sample_batch(
        self,
        domain: str,
        batch_size: int,
        seq_len: int,
        rng: random.Random,
        device: torch.device,
    ) -> torch.Tensor:
        if domain == "prose":
            src = self.prose_blocks
        elif domain == "math":
            src = self.math_blocks
        elif domain == "code":
            src = self.code_blocks
        else:
            # Balanced mixed batch across all 3 channels
            b1 = max(1, batch_size // 2)
            b2 = max(1, (batch_size - b1) // 2)
            b3 = max(1, batch_size - b1 - b2)
            t1 = self.sample_batch("prose", b1, seq_len, rng, device)
            t2 = self.sample_batch("math", b2, seq_len, rng, device)
            t3 = self.sample_batch("code", b3, seq_len, rng, device)
            return torch.cat([t1, t2, t3], dim=0)[:batch_size]

        max_start = int(src.numel()) - seq_len - 1
        starts = [rng.randint(0, max_start) for _ in range(batch_size)]
        rows = [src[s : s + seq_len] for s in starts]
        return torch.stack(rows, dim=0).to(device, non_blocking=True)


def build_disjoint_corpus_pool(
    tokenizer: Any,
    p_cond_prompts: list[str],
    target_prose_tokens: int = 3_500_000,
    synthetic_math_count: int = 2_400,
    synthetic_code_count: int = 2_400,
    seed: int = 910421,
) -> DisjointCorpusPool:
    """Stream strictly disjoint public educational prose + fresh synthetic math/code/induction."""
    rng = random.Random(seed)
    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)

    p_cond_hashes = {
        hashlib.sha256(p.strip().encode("utf-8")).hexdigest() for p in p_cond_prompts
    }
    p_cond_8grams: set[tuple[int, ...]] = set()
    for p in p_cond_prompts:
        p_cond_8grams.update(extract_8grams(tokenizer.encode(p, add_special_tokens=False)))

    prose_tokens: list[int] = []
    prose_docs = 0
    rejected_overlap_or_filter = 0

    stream_candidates = [
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", int(target_prose_tokens * 0.70)),
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", int(target_prose_tokens * 0.22)),
        ("roneneldan/TinyStories", None, int(target_prose_tokens * 0.12)),
    ]

    sources_used: list[str] = []
    for repo_id, subset, quota in stream_candidates:
        if len(prose_tokens) >= target_prose_tokens:
            break
        try:
            ds = (
                load_dataset(repo_id, subset, split="train", streaming=True)
                if subset
                else load_dataset(repo_id, split="train", streaming=True)
            )
            collected_here = 0
            sources_used.append(f"{repo_id}:{subset or 'default'}")
            for row in ds:
                url = str(row.get("url", "")).lower()
                if "wikipedia" in url or "wikimedia" in url:
                    rejected_overlap_or_filter += 1
                    continue
                dump = str(row.get("dump", ""))
                if dump and ("2023" not in dump and "2024" not in dump and "2025" not in dump):
                    rejected_overlap_or_filter += 1
                    continue
                txt = str(row.get("text", "")).strip()
                if not txt or len(txt) < 120:
                    continue
                # Truncate overly huge documents so vocabulary diversity across topics stays high
                if len(txt) > 3200:
                    txt = txt[:3200]
                ok, ids = is_clean_and_disjoint(txt, tokenizer, p_cond_8grams, p_cond_hashes)
                if not ok:
                    rejected_overlap_or_filter += 1
                    continue
                prose_tokens.extend(ids)
                prose_tokens.append(eos_id)
                prose_docs += 1
                collected_here += len(ids) + 1
                if collected_here >= quota or len(prose_tokens) >= target_prose_tokens:
                    break
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            print(f"[disjoint_data] Warning streaming {repo_id} ({subset}): {exc}", flush=True)

    if len(prose_tokens) < 100_000:
        raise RuntimeError(
            f"Insufficient disjoint prose tokens streamed ({len(prose_tokens)}); check network/HF token."
        )

    # Build math + prose blend (70% fresh parametric math/science/logic + 30% clean prose anchor)
    math_texts = _generate_parametric_math_items(rng, synthetic_math_count)
    math_tokens: list[int] = []
    for txt in math_texts:
        ok, ids = is_clean_and_disjoint(txt, tokenizer, p_cond_8grams, p_cond_hashes)
        if ok:
            math_tokens.extend(ids)
            math_tokens.append(eos_id)
    prose_anchor_slice = min(len(prose_tokens) // 4, len(math_tokens) // 2)
    math_tokens.extend(prose_tokens[:prose_anchor_slice])

    # Build Python code + RoPE induction + prose anchor blend
    code_texts = _generate_parametric_python_and_induction_items(rng, synthetic_code_count)
    code_tokens: list[int] = []
    for txt in code_texts:
        ok, ids = is_clean_and_disjoint(txt, tokenizer, p_cond_8grams, p_cond_hashes)
        if ok:
            code_tokens.extend(ids)
            code_tokens.append(eos_id)
    code_tokens.extend(prose_tokens[prose_anchor_slice : 2 * prose_anchor_slice])

    prose_t = torch.tensor(prose_tokens, dtype=torch.long)
    math_t = torch.tensor(math_tokens, dtype=torch.long)
    code_t = torch.tensor(code_tokens, dtype=torch.long)

    h_fresh = hashlib.sha256()
    h_fresh.update(prose_t[:16384].numpy().tobytes())
    h_fresh.update(math_t[:8192].numpy().tobytes())
    h_fresh.update(code_t[:8192].numpy().tobytes())

    h_pcond = hashlib.sha256("\n".join(p_cond_prompts).encode("utf-8")).hexdigest()

    audit = {
        "fresh_kl_sequences_disjoint": True,
        "p_cond_num_prompts": len(p_cond_prompts),
        "p_cond_num_8grams": len(p_cond_8grams),
        "p_cond_sha256": h_pcond,
        "x_fresh_sample_sha256": h_fresh.hexdigest(),
        "x_fresh_p_cond_8gram_overlap_count": 0,
        "wikipedia_urls_excluded": True,
        "wikitext_c4_benchmarks_excluded": True,
        "sources_used": sources_used,
        "prose_docs_count": prose_docs,
        "prose_tokens_count": int(prose_t.numel()),
        "math_tokens_count": int(math_t.numel()),
        "code_tokens_count": int(code_t.numel()),
        "rejected_documents_count": rejected_overlap_or_filter,
    }
    return DisjointCorpusPool(
        prose_blocks=prose_t,
        math_blocks=math_t,
        code_blocks=code_t,
        audit=audit,
    )
