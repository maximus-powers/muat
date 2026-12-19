"""Procedural strictly-disjoint synthetic arithmetic, Python code, and induction text generators.

All examples are synthesized deterministically from PRNG seeds with randomized parameters
and identifiers, guaranteeing zero overlap with any held-out evaluation benchmark while
providing balanced multi-domain conditioning inputs for Mamba teacher logit extraction.
"""

from __future__ import annotations

import math
import random
from typing import Any

import torch


NOUN_ITEMS: tuple[str, ...] = (
    "crates", "notebooks", "sensors", "batteries", "packets", "bottles",
    "folders", "tiles", "cables", " panels", "samples", "tickets",
)

PLACES: tuple[str, ...] = (
    "warehouse", "laboratory", "library", "station", "workshop", "depot",
)

INDUCTION_VOCAB: tuple[str, ...] = (
    "river", "mountain", "forest", "ocean", "valley", "island", "desert", "glacier",
    "planet", "galaxy", "comet", "nebula", "crystal", "copper", "silver", "iron",
    "bridge", "castle", "garden", "market", "palace", "temple", "harbor", "meadow",
    "violin", "piano", "lantern", "compass", "falcon", "dolphin", "cedar", "maple",
    "quartz", "beacon", "summit", "amber", "garnet", "tundra", "fossil", "marble",
)


def build_synthetic_math_text(rng: random.Random) -> str:
    kind = rng.randint(0, 4)
    item = rng.choice(NOUN_ITEMS).strip()
    place = rng.choice(PLACES)

    if kind == 0:
        per_box = rng.randint(6, 28)
        m1 = rng.randint(4, 15)
        m2 = rng.randint(3, 14)
        total = per_box * (m1 + m2)
        used = rng.randint(per_box, total - 5)
        rem = total - used
        return (
            f"Question: A {place} packs {per_box} {item} into each container. "
            f"It prepares {m1} containers in the first shift and {m2} containers in the second shift, "
            f"then ships {used} {item}. How many {item} are left?\n"
            f"Answer: Let's solve step by step. First, total containers = {m1} + {m2} = {m1 + m2}. "
            f"Total {item} prepared = {m1 + m2} * {per_box} = {total}. "
            f"Subtracting {used} shipped leaves {total} - {used} = {rem}. "
            f"The final answer is {rem}."
        )
    if kind == 1:
        v1 = rng.randint(35, 85)
        t1 = rng.randint(2, 5)
        v2 = rng.randint(30, 75)
        t2 = rng.randint(2, 4)
        d1 = v1 * t1
        d2 = v2 * t2
        tot = d1 + d2
        return (
            f"Question: A courier vehicle drives at {v1} km per hour for {t1} hours, "
            f"stops briefly to refuel, and then drives at {v2} km per hour for {t2} hours. "
            f"What is the total distance covered in km?\n"
            f"Answer: Let's solve step by step. In the first leg, distance = {v1} * {t1} = {d1} km. "
            f"In the second leg, distance = {v2} * {t2} = {d2} km. "
            f"Total distance = {d1} + {d2} = {tot} km. The final answer is {tot}."
        )
    if kind == 2:
        a = rng.randint(3, 11)
        x = rng.randint(4, 25)
        b = rng.randint(5, 40)
        c = a * x + b
        return (
            f"Problem: Solve for x when {a}x + {b} = {c}.\n"
            f"Solution: Subtract {b} from both sides to get {a}x = {c} - {b} = {c - b}. "
            f"Divide by {a} to get x = {c - b} / {a} = {x}. Thus x = \\boxed{{{x}}}."
        )
    if kind == 3:
        w = rng.randint(5, 24)
        h = rng.randint(6, 25)
        area = w * h
        perim = 2 * (w + h)
        ask_area = rng.random() < 0.5
        if ask_area:
            return (
                f"Problem: A rectangular panel has width {w} meters and length {h} meters. "
                f"Find its area in square meters.\n"
                f"Solution: Area = {w} * {h} = \\boxed{{{area}}}."
            )
        return (
            f"Problem: A rectangular garden has width {w} meters and length {h} meters. "
            f"Find its perimeter in meters.\n"
            f"Solution: Perimeter = 2 * ({w} + {h}) = 2 * {w + h} = \\boxed{{{perim}}}."
        )
    n1 = rng.randint(12, 48)
    n2 = rng.randint(15, 55)
    n3 = rng.randint(10, 45)
    # Adjust n3 so sum is divisible by 3
    rem3 = (n1 + n2 + n3) % 3
    if rem3 != 0:
        n3 += 3 - rem3
    avg = (n1 + n2 + n3) // 3
    return (
        f"Question: Three measurements recorded {n1}, {n2}, and {n3} units. "
        f"What is their arithmetic mean?\n"
        f"Answer: Let's solve step by step. Sum = {n1} + {n2} + {n3} = {n1 + n2 + n3}. "
        f"Dividing by 3 gives {n1 + n2 + n3} / 3 = {avg}. The final answer is {avg}."
    )


def build_synthetic_python_text(rng: random.Random) -> str:
    idx = rng.randint(0, 7)
    suffix = rng.randint(10, 99)
    v_list = rng.choice(["values", "nums", "items", "data", "entries", "records"])
    p1, p2 = rng.choice([("a", "b"), ("xs", "ys"), ("arr1", "arr2"), ("seq1", "seq2"), ("u", "v")])
    s_var = rng.choice(["expr", "s", "raw", "line", "source"])
    out_var = rng.choice(["result", "out", "acc_list", "merged"])

    if idx == 0:
        k = rng.randint(2, 6)
        return (
            f"def filter_multiples_{suffix}({v_list}: list[int]) -> list[int]:\n"
            f'    """Return elements of {v_list} that are divisible by {k}."""\n'
            f"    {out_var}: list[int] = []\n"
            f"    for item in {v_list}:\n"
            f"        if item % {k} == 0:\n"
            f"            {out_var}.append(item)\n"
            f"    return {out_var}\n"
        )
    if idx == 1:
        return (
            f"def combine_ordered_{suffix}({p1}: list[int], {p2}: list[int]) -> list[int]:\n"
            f'    """Combine two non-decreasing integer lists into one sorted list."""\n'
            f"    {out_var}: list[int] = []\n"
            f"    i, j = 0, 0\n"
            f"    while i < len({p1}) and j < len({p2}):\n"
            f"        if {p1}[i] <= {p2}[j]:\n"
            f"            {out_var}.append({p1}[i])\n"
            f"            i += 1\n"
            f"        else:\n"
            f"            {out_var}.append({p2}[j])\n"
            f"            j += 1\n"
            f"    {out_var}.extend({p1}[i:])\n"
            f"    {out_var}.extend({p2}[j:])\n"
            f"    return {out_var}\n"
        )
    if idx == 2:
        return (
            f"def check_delimiters_{suffix}({s_var}: str) -> bool:\n"
            f'    """Verify that parentheses and brackets in {s_var} are balanced."""\n'
            f"    pairs = {{')': '(', ']': '[', '}}': '{{'}}\n"
            f"    stack: list[str] = []\n"
            f"    for ch in {s_var}:\n"
            f"        if ch in '([{{':\n"
            f"            stack.append(ch)\n"
            f"        elif ch in pairs:\n"
            f"            if not stack or stack[-1] != pairs[ch]:\n"
            f"                return False\n"
            f"            stack.pop()\n"
            f"    return len(stack) == 0\n"
        )
    if idx == 3:
        return (
            f"def count_frequencies_{suffix}(tokens: list[str]) -> dict[str, int]:\n"
            f'    """Count occurrences of each string in tokens."""\n'
            f"    counts: dict[str, int] = {{}}\n"
            f"    for tok in tokens:\n"
            f"        counts[tok] = counts.get(tok, 0) + 1\n"
            f"    return counts\n"
        )
    if idx == 4:
        return (
            f"def binary_locate_{suffix}(arr: list[int], target: int) -> int:\n"
            f'    """Return index of target in sorted arr, or -1 if absent."""\n'
            f"    lo, hi = 0, len(arr) - 1\n"
            f"    while lo <= hi:\n"
            f"        mid = (lo + hi) // 2\n"
            f"        if arr[mid] == target:\n"
            f"            return mid\n"
            f"        if arr[mid] < target:\n"
            f"            lo = mid + 1\n"
            f"        else:\n"
            f"            hi = mid - 1\n"
            f"    return -1\n"
        )
    if idx == 5:
        return (
            f"def running_totals_{suffix}(nums: list[int]) -> list[int]:\n"
            f'    """Compute cumulative prefix sums of nums."""\n'
            f"    out: list[int] = []\n"
            f"    acc = 0\n"
            f"    for x in nums:\n"
            f"        acc += x\n"
            f"        out.append(acc)\n"
            f"    return out\n"
        )
    if idx == 6:
        return (
            f"def gcd_pair_{suffix}(a: int, b: int) -> int:\n"
            f'    """Compute greatest common divisor of non-negative integers a and b."""\n'
            f"    a, b = abs(a), abs(b)\n"
            f"    while b != 0:\n"
            f"        a, b = b, a % b\n"
            f"    return a\n"
        )
    return (
        f"def unique_preserving_order_{suffix}(items: list[int]) -> list[int]:\n"
        f'    """Deduplicate items while keeping first-seen order."""\n'
        f"    seen: set[int] = set()\n"
        f"    out: list[int] = []\n"
        f"    for x in items:\n"
        f"        if x not in seen:\n"
        f"            seen.add(x)\n"
        f"            out.append(x)\n"
        f"    return out\n"
    )


def build_diverse_induction_text(rng: random.Random) -> str:
    k = rng.randint(7, 15)
    words = rng.sample(INDUCTION_VOCAB, k)
    seq_s = " ".join(words)
    fmt = rng.randint(0, 3)
    if fmt == 0:
        return f"{seq_s} {seq_s}"
    if fmt == 1:
        return f"Log: {seq_s}\nLog: {seq_s}"
    if fmt == 2:
        return f"[{seq_s}] -> [{seq_s}]"
    return f"Pattern: {seq_s} | Repeat: {seq_s}"


def pack_synthetic_multidomain_sequences(
    tokenizer: Any,
    num_math_seqs: int = 128,
    num_code_seqs: int = 128,
    num_ind_seqs: int = 160,
    seq_len: int = 512,
    seed: int = 75501,
) -> torch.Tensor:
    """Pack procedurally generated math, Python, and diverse repeat texts into 512-tok sequences."""
    rng = random.Random(seed)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    def _pack(builder_fn: Any, count: int) -> list[list[int]]:
        rows: list[list[int]] = []
        buf: list[int] = []
        while len(rows) < count:
            txt = builder_fn(rng)
            ids = tokenizer.encode(txt, add_special_tokens=False)
            buf.extend(ids)
            buf.append(eos_id)
            while len(buf) >= seq_len and len(rows) < count:
                rows.append(buf[:seq_len])
                buf = buf[seq_len:]
        return rows

    math_rows = _pack(build_synthetic_math_text, num_math_seqs)
    code_rows = _pack(build_synthetic_python_text, num_code_seqs)
    ind_rows = _pack(build_diverse_induction_text, num_ind_seqs)
    all_rows = math_rows + code_rows + ind_rows
    rng.shuffle(all_rows)
    return torch.tensor(all_rows, dtype=torch.long)
