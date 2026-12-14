"""Enumerate depth-three binary subjects and test the effect of following them."""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product

from behavioral_fingerprinting.trajectories import (
    Prefix,
    Transcript,
    binary_path_limit,
    fixed_panel,
    path_prefixes,
    rollout,
    shared_prefixes,
)

HORIZON = 3
PREFIXES = tuple(p for d in range(HORIZON) for p in product((0, 1), repeat=d))


def subject(bits: tuple[int, ...]):
    labels = dict(zip(PREFIXES, bits, strict=True))

    def read(prefix: Prefix) -> tuple[float, float]:
        bit = labels[prefix]
        return (1.0 - bit, float(bit))

    return read


def worst_group(rows: list[tuple[Transcript, Prefix]]) -> int:
    """Count distinct target words, giving duplicate subjects no extra mass."""
    words: dict[tuple, set[Prefix]] = defaultdict(set)
    for trace, word in rows:
        # A sampled token is not an additional model observation.
        words[trace.readings].add(word)
    return max(map(len, words.values()))


def compare(tables: list[tuple[int, ...]]) -> dict[str, int]:
    # Predeclare two reference paths before visiting any study subject.
    # This costs six extra reads once. The resulting panel is shared.
    bank = shared_prefixes(
        [rollout(subject((b,) * len(PREFIXES)), (), HORIZON) for b in (0, 1)], 3
    )
    models = [subject(bits) for bits in tables]
    paths = [rollout(model, (), HORIZON) for model in models]
    targets = [trace.generated for trace in paths]

    def fixed(prefixes: tuple[Prefix, ...]) -> int:
        return worst_group([
            (fixed_panel(model, prefixes), word)
            for model, word in zip(models, targets, strict=True)
        ])

    return {
        "root": fixed(((),)),
        "supplied": fixed(path_prefixes((), (0, 0, 0))),
        "shared": fixed(bank),
        "best_fixed": min(fixed(p) for p in combinations(PREFIXES, 3)),
        "follow": worst_group(list(zip(paths, targets, strict=True))),
    }


def main() -> None:
    all_tables = list(product((0, 1), repeat=len(PREFIXES)))
    counts = compare(all_tables)
    assert counts == dict(root=4, supplied=4, shared=2, best_fixed=2, follow=1)
    assert counts["best_fixed"] == binary_path_limit(3, [3])[0]
    assert counts["follow"] == binary_path_limit(3, [1] * 3)[0]
    assert set(compare([(b,) * len(PREFIXES) for b in (0, 1)]).values()) == {1}
    print(f"{len(all_tables)} subjects, 35 fixed panels, constant-bit control passed")
    for name, count in counts.items():
        print(f"{name}: worst compatible words={count}, TV={Fraction(count-1, count)}")


if __name__ == "__main__":
    main()
