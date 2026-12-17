"""Cosine connected components on concatenated centered log ratios."""

import math

from quarantine import Panel

TAU = 0.002


def quotient(panel: Panel, admitted: list[int], tau: float = TAU) -> list[list[int]]:
    roots = {i: i for i in admitted}

    def root(i: int) -> int:
        while i != roots[i]:
            i = roots[i]
        return i

    vectors: dict[int, list[float]] = {}
    for i in sorted(admitted):
        vec: list[float] = []
        for row in panel:
            logs = [math.log(max(x, 1e-12)) for x in row[i]]
            vec.extend(x - sum(logs) / 4 for x in logs)
        length = math.hypot(*vec)
        if not length:
            raise ValueError("constant CLR")
        vec = [x / length for x in vec]
        for j, other in vectors.items():
            if 1 - sum(a * b for a, b in zip(vec, other)) < tau:
                a, b = root(i), root(j)
                roots[max(a, b)] = min(a, b)
        vectors[i] = vec
    groups: dict[int, list[int]] = {}
    for i in sorted(admitted):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())
