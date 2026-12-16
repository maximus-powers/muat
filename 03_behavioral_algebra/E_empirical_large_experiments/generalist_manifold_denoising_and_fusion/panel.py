"""Construct labelled examples by design. No execution engine is used here."""

from dataclasses import dataclass
import random

DOMAINS = ("python", "sql", "fraction", "logic", "tracking", "prose")
SPLITS = {
    "train": range(4),
    "probe": range(4, 6),
    "fit": range(6, 10),
    "validation": range(10, 12),
    "heldout": range(12, 20),
}
COUNTS = {"probe": 16, "fit": 16, "validation": 16, "heldout": 12}
HOPS = ((1, 2), (3, 0), (1, 0), (3, 2))


@dataclass(frozen=True)
class Query:
    text: str
    first: str = ""
    second: str = ""

    def follow(self, value: int) -> str:
        if value not in range(4) or not self.second:
            raise ValueError("invalid intermediate")
        return self.second.replace("{x}", str(value))


@dataclass(frozen=True)
class Item:
    split: str
    family: str
    query: Query
    answer: int
    intermediate: int = -1


def transform(domain: int, f: int, x: str, shift: int, salt: int) -> str:
    # Each expression denotes x + shift (mod 4). Never substitute the true prefix at inference.
    n = 4 * (salt % 3) + shift
    if domain == 0:
        op = [
            "x+n",
            "sum([x,n])",
            "n+x",
            "x-(-n)",
            "sum((n,x))",
            "[0,x][1]+n",
            "x+abs(n)",
            "n-(-x)",
            "max(x,-1)+n",
            "x+int(str(n))",
            "sum([n,0,x])",
            "(x|0)+n",
            "pow(x,1)+n",
            "x+min(n,n+1)",
            "sum([x]+[n])",
            "(x^0)+n",
            "x+divmod(n,4)[1]",
            "(x&3)+n",
            "len(range(n))+x",
            "sorted([x,5])[0]+n",
        ][f]
        return f"Python: x={x}; n={n}; print(({op})%4)"
    d = 2 + f % 4
    expr = [
        f"(x*{d}+{n * d})/{d}",
        f"x+{n * d}/{d}",
        f"({n}+x/{d}*{d})",
        f"({n * d}/{d}+x)",
        f"(x+{n})*2/2",
        f"(3*x+{3 * n}+3)/3-1",
        f"x+{n + 1}-4/4",
        f"5*({n}+x)/5",
        f"({n}+x)/2*2",
        f"(x/3+{n}/3)*3",
        f"(4*x+{4 * n}+8)/4-2",
        f"x+{n}+5/5-1",
        f"x+({n * 2 + 1}-1)/2",
        f"(3*x-3)/3+{n + 1}",
        f"({n * 4}+2*x+2*x)/4",
        f"({n}+x)*10/5/2",
        f"x/2+x/2+{n}",
        f"({n * 3}+x*3+6)/3-2",
        f"(2*x+{2 * n})/4*2",
        f"(5*x+{n * 5})/5",
    ][f]
    return f"Exact fraction: x={x}. Compute {expr} modulo 4."


def make(domain: int, f: int, y: int, salt: int, shift: int) -> str:
    if domain in (0, 2):
        return transform(domain, f, str((y - shift) % 4), shift, salt)
    if domain == 1:
        # Predicates isolate exactly one of three rows.
        k = salt + 7
        left, right = random.Random(salt + 91).choice([(-1, 1), (-2, -1), (1, 2)])
        tests = [
            f"id={k}",
            f"id BETWEEN {k} AND {k}",
            f"id IN ({k})",
            f"abs(id-{k})=0",
            f"id+1={k + 1}",
            f"id NOT IN ({k + left},{k + right})",
            f"id>{k - 1} AND id<{k + 1}",
            f"id*2={2 * k}",
            f"id-1={k - 1}",
            f"id%3={k % 3}",
            f"id IS {k}",
            f"id IN (SELECT {k})",
            f"id+id={2 * k}",
            f"NOT id<>{k}",
            f"id*id={k * k}",
            f"id%4={k % 4}",
            f"coalesce(id,0)={k}",
            f"round(id)={k}",
            f"min(id,{k + 2})={k}",
            f"id-{k}=0",
        ]
        rng = random.Random(salt + 151)
        rows = [(k + left, rng.randrange(4)), (k, y), (k + right, rng.randrange(4))]
        random.Random(salt).shuffle(rows)
        return f"SQLite: WITH t(id,v) AS (VALUES {','.join(map(str, rows))}) SELECT v FROM t WHERE {tests[f]}"
    if domain == 3:
        # Independent signed literals with a redundant premise.
        a, b = f"p{salt}", f"q{salt}"

        def literal(name: str, bit: int, kind: int) -> str:
            base = name if bit else f"!{name}"
            return [
                base,
                f"!(!({base}))",
                f"({base} & True)",
                f"({base} | False)",
                f"(True -> {base})",
            ][kind]

        p = literal(a, y // 2, f // 4)
        q = literal(b, y % 2, f % 4)
        return f"Boolean SAT: {p} & {q}. Return 2*{a}+{b} (true=1)."
    if domain == 4:
        gain, loss = salt % 12, 1 + f % 4
        verb = ["add", "gain", "receive", "collect", "get"][f // 4]
        actions = [
            f"{verb} {gain}, lose {loss}",
            f"lose {loss}, {verb} {gain}",
            f"{verb} {gain + 1}, lose {loss + 1}",
            f"lose {loss + 2}, {verb} {gain}, gain 2",
        ][f % 4]
        return f"Counter starts at {(y - gain + loss) % 4}. {actions}. Final value modulo 4?"
    subject = ["Ada", "Ben", "Cora", "Dan", "Eli"][f // 4]
    obj = ["books", "letters", "keys", "pens"][f % 4]
    return f"On day {salt}, {subject} kept {y} {obj} and {7 + shift} coins. How many {obj} did {subject} keep?"


def training(domain: int, seed: int, count: int) -> list[tuple[str, int]]:
    rng = random.Random(seed)
    return [
        (make(domain, rng.randrange(4), y, rng.randrange(1, 100), rng.randrange(4)), y)
        for _ in range(count // 4)
        for y in rng.sample(range(4), 4)
    ]


def _panel(split: str, claim: str | None = None) -> list[Item]:
    if split == "heldout":
        from pathlib import Path
        import json

        lock = Path(
            "/vol/refinement_state/unseal_claims/generalist_manifold_denoising_and_fusion.lock"
        )
        if (
            not claim
            or not lock.exists()
            or json.loads(lock.read_bytes())["nonce"] != claim
        ):
            raise PermissionError("sealed")
    rng = random.Random(1701 + SPLITS[split].start)
    out = []
    for f in SPLITS[split]:
        for d in range(10 if split != "heldout" else 9):
            if split == "heldout" and d >= 5:
                d += 1
            family = f"{d}.{f}"
            seen: set[str] = set()
            answers = [i % 4 for i in range(COUNTS[split])]
            rng.shuffle(answers)
            for i, y in enumerate(answers):
                salt = 101 + f * 1000 + d * 40 + i
                s = rng.randrange(4)
                if d < 6:
                    text = make(d, f, y, salt, s)
                    while text in seen:
                        if d == 4:
                            salt += 1
                        else:
                            s = (s + 1) % 4
                        text = make(d, f, y, salt, s)
                    seen.add(text)
                    out.append(Item(split, family, Query(text), y))
                else:
                    source, dest = HOPS[d - 6]
                    x = (y - s) % 4
                    first = make(source, f, x, salt, rng.randrange(4))
                    second = transform(dest, f, "{x}", s, rng.randrange(1, 30))
                    out.append(
                        Item(
                            split,
                            family,
                            Query(
                                first
                                + " Use its result as x. "
                                + second.replace("{x}", "the result"),
                                first,
                                second,
                            ),
                            y,
                            x,
                        )
                    )
    return out


def development(split: str) -> list[Item]:
    if split not in ("probe", "fit", "validation"):
        raise ValueError("development splits only")
    return _panel(split)
