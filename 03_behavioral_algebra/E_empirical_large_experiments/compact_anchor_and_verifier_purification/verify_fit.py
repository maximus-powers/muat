"""Execution feedback for fit continuations only. Never imported by scoring."""

import itertools
import sqlite3
from fractions import Fraction

import torch
from safetensors.torch import load_file, save_file

from problems import Item, clauses, continuation, partition, rows
from resources import CLAIM, STATE, write


def verify(p: Item) -> int:
    if CLAIM.exists() or p.orbit not in partition()["fit_unlabeled"]:
        raise PermissionError("Fit only")
    n, d = divmod(p.orbit, 4)
    a, b, c = 11 + n + 59 * d, 2 + (n + 3 * d) % 7, 3 + (13 * n + 5 * d) % 17
    if d == 0:

        def f(x: int) -> int:
            return (x * b + c) % 4

        return f(a)
    if d == 1:
        db = sqlite3.connect(":memory:")
        try:
            return int(
                db.execute(
                    f"SELECT (t.k+{c})%4 FROM (SELECT {a}*{b} AS k) AS t"
                ).fetchone()[0]
            )
        finally:
            db.close()
    if d == 2:
        return int((Fraction(a) * b + c) % 4)

    def holds(bits: tuple[bool, ...], k: int) -> bool:
        return bits[abs(k) - 1] == (k > 0)

    formula = clauses(n)
    return sum(
        all(holds(bits, x) or holds(bits, y) for x, y in formula)
        for bits in itertools.product((False, True), repeat=3)
    )


def compile_pairs() -> None:
    torch.set_num_threads(4)
    items = rows("fit_unlabeled")
    own = load_file(STATE / "small.safetensors")["scores"][192:448]
    mask = torch.zeros_like(own, dtype=torch.bool)
    pairs = []
    for row, p in enumerate(items):
        answer = verify(p)
        for branch in own[row].argsort(descending=True).tolist():
            text = p.choices[branch]
            if text == continuation(p.orbit, p.form, answer):
                mask[row, branch] = True
                pairs.append([p.orbit, p.form, p.prompt, text])
    if len(pairs) != 256 or not torch.all(mask.sum(1) == 1):
        raise ValueError("Missing verified continuation")
    write(STATE / "pairs.json", pairs)
    save_file({"accepted": mask}, STATE / "branches.safetensors")
    print("Checked", mask.numel(), "fit candidates. Accepted", len(pairs))


if __name__ == "__main__":
    compile_pairs()
