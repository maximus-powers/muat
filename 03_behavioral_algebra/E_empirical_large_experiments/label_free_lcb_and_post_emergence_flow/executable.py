"""Python and SQLite templates extended from cross_family_llm_synthesis."""

import ast
import sqlite3
from collections.abc import Callable

Recipe = tuple[str, list[str], Callable[[str], bool]]


def python_code(i: int) -> Recipe:
    family, t = divmod(i, 25)
    n = t + 2
    cases = [
        list(x)
        for x in ((1, 2, 3, 4), (3, 1, 2), (0, 1, 1, 2), (5, 0, 2, 3, 5), (2, 2, 1, 4))
    ]
    specs: list[tuple[str, str, tuple[str, ...], Callable[[list[int]], int]]] = [
        (
            "Evaluate coefficients in descending order at n.",
            "v = 0\n    for x in xs:\n        v = @\n    return v",
            ("v*n+x", "v+n*x", "v*n-x", "v*(n+1)+x"),
            lambda a: sum(x * n**j for j, x in enumerate(reversed(a))),
        ),
        (
            "Count nonempty contiguous windows whose sum is at most n.",
            "return sum(sum(xs[j:k]) @ for j in range(len(xs)) for k in range(j+1,len(xs)+1))",
            ("<= n", "> n", "<= -n", "== n"),
            lambda a: sum(
                sum(a[j:k]) <= n for k in range(1, len(a) + 1) for j in range(k)
            ),
        ),
        (
            "Return n raised to the sum of xs modulo 101.",
            "v = 1\n    for x in xs:\n        v = (v * pow(n, @, 101)) % 101\n    return v",
            ("x", "x+1", "2*x", "x+2"),
            lambda a: pow(n, sum(a), 101),
        ),
        (
            "Treat alternating entries as run lengths and values. Sum decoded values plus n. Ignore incomplete pairs.",
            "return n + sum(@ for x,y in zip(xs[::2],xs[1::2]))",
            ("x*y", "x+y", "x-y", "x*x"),
            lambda a: n + sum(a[j] * a[j + 1] for j in range(0, len(a) - 1, 2)),
        ),
        (
            "Return the maximum prefix sum including the empty prefix, after subtracting n from each element.",
            "s = best = 0\n    for x in xs:\n        s += @\n        best = max(best, s)\n    return best",
            ("x-n", "x+n", "n-x", "x"),
            lambda a: max(sum(a[:j]) - j * n for j in range(len(a) + 1)),
        ),
        (
            "Sum the digits at even zero-based positions in base n, starting at the units digit, across all inputs.",
            "s = 0\n    for x in xs:\n        while x:\n            s += @\n            x //= n*n\n    return s",
            ("x%n", "x//n", "x%n+1", "(x//n)%n"),
            lambda a: sum(x // (n**j) % n for x in a for j in range(0, 16, 2)),
        ),
        (
            "Return the number of inversions plus n.",
            "return n + sum(x @ y for j,x in enumerate(xs) for y in xs[j+1:])",
            (">", ">=", "<", "=="),
            lambda a: n + sum(a[j] > a[k] for k in range(len(a)) for j in range(k)),
        ),
        (
            "Return the rolling checksum starting at n. Multiply by 31 and add each entry, reducing modulo 997.",
            "v = n\n    for x in xs:\n        v = (@) % 997\n    return v",
            ("31*v+x", "31*v-x", "31*x+v", "30*v+x"),
            lambda a: (
                (n * 31 ** len(a) + sum(x * 31**j for j, x in enumerate(reversed(a))))
                % 997
            ),
        ),
    ]
    desc, body, options, reference = specs[family]
    prompt = f'def solve(xs):\n    """{desc}"""\n    n = {n}\n'
    choices = ["    " + body.replace("@", op) + "\n" for op in options]
    checks = [(x, reference(x)) for x in cases + [[n, n + 1, n * n, 1]]]

    def verify(c: str) -> bool:
        # Only internally generated bounded templates are executable.
        if c not in choices:
            return False
        tree = ast.parse(prompt + c)
        safe = {
            "pow": pow,
            "range": range,
            "len": len,
            "sum": sum,
            "max": max,
            "zip": zip,
            "enumerate": enumerate,
        }
        scope: dict[str, object] = {"__builtins__": safe}
        exec(compile(tree, "<candidate>", "exec"), scope)  # noqa: S102 - allowlisted templates only
        fn = scope["solve"]
        assert callable(fn)
        results = [fn(list(x)) == expected for x, expected in checks]
        return all(results)

    return prompt, choices, verify


def sql_query(i: int) -> Recipe:
    family, t = divmod(i, 50)
    parent, child, field = [
        ("customers", "orders", "amount"),
        ("sensors", "readings", "value"),
        ("courses", "enrollments", "score"),
        ("warehouses", "shipments", "units"),
    ][family]
    threshold = 5 + t
    rows = [(k, threshold + d) for k in range(1, 8) for d in range(-2, k + 1)]
    limit = 2 + t % 4
    prompt = f"-- {parent}(id), {child}(owner, {field}). For each id with at least {limit} entries of {field} >= {threshold}, list id and sum of qualifying values in ascending id order.\nSELECT"
    choices = [
        f" p.id, {agg}(c.{field}) FROM {parent} p JOIN {child} c ON p.id=c.owner WHERE c.{field} {op} {threshold} GROUP BY p.id HAVING COUNT(*) {bound} {limit} ORDER BY p.id;"
        for agg, op, bound in (
            ("SUM", ">=", ">="),
            ("SUM", ">", ">="),
            ("MAX", ">=", ">="),
            ("SUM", ">=", ">"),
        )
    ]
    expected = []
    for k in range(1, 8):
        selected = [v for owner, v in rows if k == owner and v >= threshold]
        if len(selected) >= limit:
            expected.append((k, sum(selected)))

    def verify(c: str) -> bool:
        if c not in choices:
            return False
        db = sqlite3.connect(":memory:")
        try:
            db.executescript(
                f"CREATE TABLE {parent}(id INTEGER); CREATE TABLE {child}(owner INTEGER, {field} INTEGER);"
            )
            db.executemany(
                f"INSERT INTO {parent} VALUES (?)", [(k,) for k in range(1, 8)]
            )
            db.executemany(f"INSERT INTO {child} VALUES (?,?)", rows)
            return db.execute(prompt + c).fetchall() == expected
        finally:
            db.close()

    return prompt, choices, verify
