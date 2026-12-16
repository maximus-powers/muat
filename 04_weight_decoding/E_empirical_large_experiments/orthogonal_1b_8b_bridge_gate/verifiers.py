"""Closed, deterministic problem generators and executable references.

Only trusted, locally generated Python and SQLite candidates are evaluated.
All quantities in the pharmacology vignettes describe idealized teaching models.
"""

import ast
import heapq
import math
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, permutations, product
from random import Random
from typing import Protocol


class Case(Protocol):
    @property
    def stem(self) -> str: ...
    @property
    def options(self) -> tuple[str, ...]: ...
    def accepts(self, option: str) -> bool: ...


@dataclass(frozen=True)
class PythonCase:
    stem: str
    options: tuple[str, ...]
    source: str
    examples: tuple[tuple[object, object], ...]

    def assertions(self, option: str) -> tuple[bool, ...]:
        if option not in self.options:
            raise ValueError("Unknown expression")
        program = ast.parse(self.source.replace("___", option))
        scope = {
            "__builtins__": {
                "len": len,
                "range": range,
                "max": max,
                "min": min,
                "sum": sum,
                "sorted": sorted,
                "set": set,
                "enumerate": enumerate,
                "abs": abs,
            },
            "heapq": heapq,
        }
        exec(compile(program, "<algorithm>", "exec"), scope)
        solve = scope["solve"]
        assert callable(solve)
        return tuple(solve(x) == expected for x, expected in self.examples)

    def accepts(self, option: str) -> bool:
        return all(self.assertions(option))


def python_case(family: str, i: int) -> PythonCase:
    k = i + 2
    examples: list[tuple[object, object]] = []
    opts: tuple[str, ...]
    arrays = [
        (),
        (k,),
        (k, k, k),
        (1, k - 1, 1, k, 1),
        (k + 1, 1, k, 1, k + 2),
        (1, 1, 1, 1, 1),
        (k, 0, k, 0, 1, k),
    ]
    if family == "span":
        relation = ("at most", "below", "at least", "above")[i % 4]
        goal = f"For each price, count the consecutive preceding prices {relation} the current price, capped at {k}. Return the sum."

        def breaks(previous: int, current: int) -> bool:
            return (
                previous > current,
                previous >= current,
                previous < current,
                previous <= current,
            )[i % 4]

        body = """s = []
    total = 0
    for j, p in enumerate(a):
        while s and ___:
            s.pop()
        total += min(k, j-1-(s[-1] if s else -1))
        s.append(j)
    return total"""
        opts = ("a[s[-1]] <= p", "a[s[-1]] < p", "a[s[-1]] >= p", "a[s[-1]] > p")
        for a in arrays:
            examples.append(
                (
                    a,
                    sum(
                        next(
                            (d for d in range(min(j, k)) if breaks(a[j - d - 1], p)),
                            min(j, k),
                        )
                        for j, p in enumerate(a)
                    ),
                )
            )
    elif family == "window":
        limit = k - i % 2
        goal = f"Find the longest contiguous run of nonnegative integers with sum {'below' if i % 2 else 'at most'} {k}. Empty runs count."
        body = """left = total = best = 0
    for j, x in enumerate(a):
        total += x
        while left <= j and ___:
            total -= a[left]
            left += 1
        best = max(best, j-left+1)
    return best"""
        opts = ("total > k", "total >= k", "total > k+1", "total-x > k")
        for a in arrays:
            examples.append(
                (
                    a,
                    max(
                        t - s
                        for t in range(len(a) + 1)
                        for s in range(t + 1)
                        if sum(a[s:t]) <= limit
                    ),
                )
            )
    elif family == "hops":
        goal = f"Count vertices reachable from 0 in at most {k} directed edges, including 0. Input is an adjacency list."
        body = """q = [(0,0)]
    seen = {0}
    for u,d in q:
        for w in a[u]:
            if w not in seen and ___:
                seen.add(w)
                q.append((w,d+1))
    return len(seen)"""
        opts = ("d < k", "d <= k", "d+1 < k", "w < k")
        for n in (1, k, k + 1, k + 2, k + 4):
            graph = tuple(tuple(sorted({(j + 1) % n, 0})) for j in range(n))
            examples.append((graph, min(n, k + 1)))
        examples.append((((k + 1,),) + ((),) * (k + 1), 2))
    elif family == "paths":
        cutoff = k + i % 2
        goal = f"Count paths from the top left to the bottom right using right and down steps. Cells with value {'above' if i % 2 else 'at least'} {k} are blocked, including endpoints."
        body = """dp = [1] + [0]*(len(a[0])-1)
    for row in a:
        for j,x in enumerate(row):
            dp[j] = 0 if ___ else dp[j]+(dp[j-1] if j else 0)
    return dp[-1]"""
        opts = ("x >= k", "x > k", "x >= k-1", "x == k")

        def paths(grid: tuple[tuple[int, ...], ...], r: int, c: int) -> int:
            if min(r, c) < 0 or grid[r][c] >= cutoff:
                return 0
            return 1 if r == c == 0 else paths(grid, r - 1, c) + paths(grid, r, c - 1)

        for grid in (
            ((k,),),
            ((k - 1,),),
            ((0, k + 1), (0, 0)),
            ((0, 0), (k, k)),
            ((0, 1, 0), (1, 0, 1)),
        ):
            examples.append((grid, paths(grid, len(grid) - 1, len(grid[0]) - 1)))
    elif family == "subset":
        goal = f"Count distinct reachable positive subset sums up to and including {k}. Each nonnegative input can be taken once."
        body = """bits = 1
    for x in a:
        bits = (___) & ((1 << (k+1))-1)
    return bits.bit_count()-1"""
        opts = (
            "bits | (bits << x)",
            "bits ^ (bits << x)",
            "bits | (bits << (x+1))",
            "bits | (1 << x)",
        )
        for a in arrays:
            examples.append(
                (
                    a,
                    len(
                        {
                            sum(c)
                            for n in range(len(a) + 1)
                            for c in combinations(a, n)
                            if 0 < sum(c) <= k
                        }
                    ),
                )
            )
    elif family == "merge":
        gap = k - i % 2
        goal = f"Merge sorted closed intervals transitively whenever the next start minus the running right endpoint is {'below' if i % 2 else 'at most'} {k}. Return the number of groups."
        body = """end = None
    groups = 0
    for l,r in a:
        if end is None or ___:
            groups += 1
        end = max(r,end) if end is not None else r
    return groups"""
        opts = ("l-end > k", "l-end >= k", "r-end > k", "l-end > k+1")
        examples = [
            ((), 0),
            (((0, 2), (2 + gap, 3 + gap)), 1),
            (((0, 0), (gap + 1, gap + 1)), 2),
            (((1, 4), (2, 3), (4 + gap, 7 + gap)), 1),
            (((0, 1), (1, k + 5)), 1),
        ]
    elif family == "heap":
        goal = f"Return the sum of the largest {k} values, counting duplicates. Keep all values if there are fewer. heapq is imported."
        body = """h = []
    for x in a:
        heapq.heappush(h,x)
        if ___:
            heapq.heappop(h)
    return sum(h)"""
        opts = ("len(h) > k", "len(h) >= k", "len(h) > k+1", "len(h) > k and x > h[0]")
        for a in [*arrays, (2,) * k + (1,), tuple(range(1, k + 4))]:
            examples.append((a, sum(sorted(a, reverse=True)[:k])))
    elif family == "cycle":
        goal = f"Starting at 0, follow the successor array exactly {k} times. Return the final vertex, allowing a tail before a cycle."
        body = """seen = {}
    order = []
    u = 0
    while u not in seen:
        seen[u] = len(order)
        order.append(u)
        u = a[u]
    b = seen[u]
    period = len(order)-b
    return order[k] if k < len(order) else order[___]"""
        opts = ("b+(k-b)%period", "b+(k-b+1)%period", "k%len(order)", "(k-b)%period")
        for n in range(2, k + 3):
            a = (*range(1, n), 1)
            u = 0
            for _ in range(k):
                u = a[u]
            examples.append((a, u))
        examples.append(((1, 0), k % 2))
    elif family == "prefix":
        residue = (i * 3 + 1) % k
        arrays.extend([(residue,), (k + residue,), (residue, 0, 1, k - 1)])
        goal = f"Count nonempty contiguous subarrays whose sum has remainder {residue} modulo {k}, including those starting at index zero."
        body = """freq = {0:1}
    s = count = 0
    for x in a:
        s = (s+x)%k
        count += freq.get(___,0)
        freq[s] = freq.get(s,0)+1
    return count"""
        opts = (
            f"(s-{residue})%k",
            f"(s-{residue + 1})%k",
            "(s-x)%k",
            f"(s-{residue + 2})%k" if k > 2 else "(s+x)%k",
        )
        for a in arrays:
            examples.append(
                (
                    a,
                    sum(
                        sum(a[s:t]) % k == residue
                        for t in range(len(a) + 1)
                        for s in range(t)
                    ),
                )
            )
    elif family == "rob":
        goal = f"Maximize reward from a subsequence whose chosen indices differ by at least {k}. Taking nothing is legal."
        body = """dp = [0]
    for j,x in enumerate(a):
        dp.append(max(dp[-1], x+dp[max(0, ___)]))
    return dp[-1]"""
        opts = ("j-k+1", "j-k", "j-k+2", "j-1")
        for n in (k - 1, k, k + 1, k + 2):
            examples.append(((1,) * n, math.ceil(n / k)))
        examples.append(((-2, -1), 0))
        if k == 2:
            opts = (*opts[:3], "0")
    else:
        raise ValueError(family)
    source = f"def solve(a):\n    k = {k}\n    {body}"
    return PythonCase(
        f"{goal} Which expression fills ___ for all legal inputs?\n{source}",
        opts,
        source,
        tuple(examples),
    )


Row = tuple[int | None, ...]
Rows = tuple[Row, ...]
_SCHEMA = """CREATE TABLE unit(id INTEGER PRIMARY KEY, parent INTEGER);
CREATE TABLE reading(id INTEGER PRIMARY KEY, uid INTEGER, tick INTEGER, v INTEGER);"""


@dataclass(frozen=True)
class SQLCase:
    stem: str
    options: tuple[str, ...]
    units: Rows
    readings: Rows
    target: Rows

    def populate(self, db: sqlite3.Connection) -> None:
        db.executescript(_SCHEMA)
        db.executemany("INSERT INTO unit VALUES(?,?)", self.units)
        db.executemany("INSERT INTO reading VALUES(?,?,?,?)", self.readings)

    def accepts(self, option: str) -> bool:
        if option not in self.options:
            return False
        with closing(sqlite3.connect(":memory:")) as db:
            self.populate(db)
            return tuple(db.execute(option)) == self.target


def _analytic_projection(
    goal: str, queries: tuple[str, ...], rows: Rows, i: int
) -> tuple[str, tuple[str, ...], Rows]:
    """Apply a second window to the ordered result, retaining each base column."""
    columns = "x" if len(rows[0]) == 1 else "x,y"
    direction = "DESC" if i % 2 else "ASC"
    order = ",".join(f"{col} {direction}" for col in columns.split(","))
    offset = 1 + (i // 8) % 2
    mode = (i // 2) % 4
    descriptions = (
        f"the first column {offset} rows earlier",
        f"the first column {offset} rows later",
        "the number of result rows through the current row",
        "the number of result rows strictly before this row",
    )
    expressions = (
        f"LAG(x,{offset}) OVER (ORDER BY {order})",
        f"LEAD(x,{offset}) OVER (ORDER BY {order})",
        f"COUNT(*) OVER (ORDER BY {order} ROWS UNBOUNDED PRECEDING)",
        f"COUNT(*) OVER (ORDER BY {order} ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)",
    )
    goal += (
        f" Using that result in {'reverse ' if i % 2 else ''}output order, append {descriptions[mode]} across all rows. "
        "Use zero for an empty count and NULL for a missing neighbor. Display in the original output order."
    )
    ordered = rows[::-1] if i % 2 else rows
    values = [row[0] for row in ordered]
    extra: list[Row] = []
    for j, row in enumerate(ordered):
        idx = j + (-offset if mode == 0 else offset)
        stop = j + int(mode == 2)
        value = (values[idx] if 0 <= idx < len(values) else None) if mode < 2 else stop
        extra.append((*row, value))
    options = tuple(
        f"WITH base({columns}) AS ({query}) SELECT {columns},{expressions[mode if j in (0, 2) else mode ^ 1]} FROM base ORDER BY {columns}"
        for j, query in enumerate(queries)
    )
    return goal, options, tuple(reversed(extra) if i % 2 else extra)


def sql_case(family: str, i: int) -> SQLCase:
    k = i + 11
    units: Rows = ((1, None), (2, 1), (3, 1), (4, 2), (5, 2), (6, 3), (7, 6), (8, None))
    levels: dict[int, tuple[int | None, ...]] = {
        1: (9, 7, 9, 7, 5, 4, None),
        2: (0, None, -2, 0),
        3: (-3, -1, None),
        4: (),
        5: (None,),
        6: (9, 7, 5),
        7: (9,),
        8: (-2, -1),
    }
    data = [
        (100 * u + j, u, j // 2, None if x is None else k + x)
        for u, vals in levels.items()
        for j, x in enumerate(vals)
    ]
    readings: Rows = (*data, (999, None, 0, k + 10))
    join = " FROM unit u JOIN reading r ON r.uid=u.id"
    valid = join + f" WHERE r.v >= {k}"
    target: Rows
    if family == "ranking":
        goal = f"Among readings with v >= {k}, return (unit id, reading id) for the first three per unit by descending v then ascending reading id. Order output by both ids."
        opts = tuple(
            f"WITH w AS (SELECT u.id g,r.id z,{fn} OVER (PARTITION BY u.id ORDER BY {order}) p{valid}) SELECT g,z FROM w WHERE p<=3 ORDER BY g,z"
            for fn, order in [
                ("ROW_NUMBER()", "v DESC,r.id"),
                ("RANK()", "v DESC"),
                ("DENSE_RANK()", "v DESC"),
                ("ROW_NUMBER()", "v,r.id"),
            ]
        )
        target = tuple(
            sorted(
                (u, z)
                for u in levels
                for z in sorted(
                    [z for z, g, _, x in data if g == u and x is not None and x >= k],
                    key=lambda z: (-(levels[u][z % 100] or 0), z),
                )[:3]
            )
        )
    elif family == "offset":
        step = 1 + i % 2
        goal = f"After filtering to v >= {k}, return each reading id and its v minus the value {step} rows earlier in its unit by tick then id. Keep missing differences NULL. Sort by id."
        opts = tuple(
            f"SELECT r.id,v-{fn}(v,{n}) OVER ({partition}ORDER BY tick,r.id){valid} ORDER BY r.id"
            for fn, n, partition in [
                ("LAG", step, "PARTITION BY uid "),
                ("LEAD", step, "PARTITION BY uid "),
                ("LAG", step + 1, "PARTITION BY uid "),
                ("LAG", step, ""),
            ]
        )
        prior: dict[int, list[int]] = {u: [] for u in levels}
        diffs: list[Row] = []
        for z, u, _, x in data:
            if x is not None and x >= k:
                diffs.append(
                    (z, x - prior[u][-step] if len(prior[u]) >= step else None)
                )
                prior[u].append(x)
        target = tuple(diffs)
    elif family == "rolling":
        width = 2 + i % 3
        goal = f"For each unit, filter to v >= {k} then sum the last {width} qualifying rows including this row by tick then id. Return reading id and partial or full sum in id order."
        opts = tuple(
            f"SELECT r.id,SUM(v) OVER (PARTITION BY uid ORDER BY tick,r.id ROWS BETWEEN {start} AND {end}){valid} ORDER BY r.id"
            for start, end in [
                (f"{width - 1} PRECEDING", "CURRENT ROW"),
                (f"{width} PRECEDING", "CURRENT ROW"),
                ("UNBOUNDED PRECEDING", "CURRENT ROW"),
                (f"{width} PRECEDING", "1 PRECEDING"),
            ]
        )
        history: dict[int, list[int]] = {u: [] for u in levels}
        sums: list[Row] = []
        for z, u, _, x in data:
            if x is not None and x >= k:
                history[u].append(x)
                sums.append((z, sum(history[u][-width:])))
        target = tuple(sums)
    elif family == "absence":
        goal = f"List unit ids in order with no reading at or above {k}. Empty units qualify. Ignore missing values."
        opts = tuple(
            f"SELECT u.id FROM unit u WHERE NOT EXISTS (SELECT 1 FROM reading r WHERE {cond}) ORDER BY u.id"
            for cond in (
                f"uid=u.id AND v>={k}",
                f"uid=u.id AND v>{k}",
                f"v>={k}",
                f"uid=u.id AND (v>={k} OR v IS NULL)",
            )
        )
        target = ((3,), (4,), (5,), (8,))
    elif family == "outer":
        goal = f"For units having fewer than two readings of v >= {k}, report unit id and number of such readings, including zero. Sort by unit id."
        opts = tuple(
            f"SELECT u.id,COUNT({col}) FROM unit u LEFT JOIN reading r ON r.uid=u.id {clause} v>={k} GROUP BY u.id HAVING COUNT({col}) {op} 2 ORDER BY u.id"
            for col, clause, op in [
                ("v", "AND", "<"),
                ("*", "AND", "<"),
                ("v", "WHERE", "<"),
                ("v", "AND", "<="),
            ]
        )
        target = ((3, 0), (4, 0), (5, 0), (7, 1), (8, 0))
    elif family == "pairs":
        goal = f"Count pairs of readings in the same unit with equal v >= {k}. Count each unordered pair once. Return only positive counts with unit id first in id order."
        opts = tuple(
            f"SELECT u.id,COUNT(*){join} JOIN reading b ON r.uid=b.uid AND r.id{op}b.id AND r.v=b.v WHERE r.v{threshold}{k} GROUP BY u.id ORDER BY u.id"
            for op, threshold in [("<", ">="), ("<=", ">="), ("<>", ">="), ("<", ">")]
        )
        target = ((1, 2), (2, 1))
    elif family == "hierarchy":
        root = 1 if i % 2 == 0 else 3
        depth = (i // 2) % 4
        filters = (
            ("d>=0", "d>0", "d<=1", "d=1")
            if root == 1
            else ("d>=0", "d>1", "d<=1", "d=0")
        )
        scopes = (
            "the entire subtree including the root",
            "all proper descendants"
            if root == 1
            else "descendants at least two edges away",
            "the root and its direct children",
            "only direct children" if root == 1 else "only the root",
        )
        goal = f"In an acyclic forest rooted here at unit {root}, sum readings with v >= {k} for {scopes[depth]}. Return one scalar, NULL for no matches."
        opts = tuple(
            f"WITH RECURSIVE tree(id,d) AS (SELECT id,0 FROM unit WHERE id={root} UNION ALL SELECT u.id,t.d+1 FROM unit u JOIN tree t ON u.parent=t.id) SELECT SUM(v) FROM tree JOIN reading ON uid=tree.id WHERE v>={k} AND {clause}"
            for clause in filters
        )
        layers = ({1}, {2, 3}, {4, 5, 6}, {7}) if root == 1 else ({3}, {6}, {7})
        members = (
            set.union(*layers),
            set.union(*layers[1 if root == 1 else 2 :]),
            layers[0] | layers[1],
            layers[int(root == 1)],
        )[depth]
        qualifying = [
            x for _, u, _, x in data if u in members and x is not None and x >= k
        ]
        target = ((sum(qualifying) if qualifying else None,),)
    elif family == "totals":
        goal = f"Sum v >= {k} per nonempty qualifying unit, then list (id,total) for totals strictly above the unweighted mean of those totals, by id."
        opts = tuple(
            f"WITH t AS (SELECT u.id g,SUM(v) s{valid} GROUP BY u.id), b AS (SELECT {agg} m FROM t) SELECT g,s FROM t,b WHERE s{op}m ORDER BY g"
            for agg, op in [
                ("AVG(s)", ">"),
                ("MAX(s)", ">="),
                ("MIN(s)", ">"),
                ("AVG(s)", "<="),
            ]
        )
        totals = {
            u: sum(k + x for x in vals if x is not None and x >= 0)
            for u, vals in levels.items()
        }
        target = tuple(
            (u, t) for u, t in totals.items() if t * 4 > sum(totals.values())
        )
    elif family == "distinct":
        goal = f"Return unit id and count of distinct non-null values at least {k} for every unit including zeros, ordered by id."
        opts = tuple(
            f"SELECT u.id,COUNT({arg}) FROM unit u LEFT JOIN reading r ON uid=u.id {where} v>={k} GROUP BY u.id ORDER BY u.id"
            for arg, where in [
                ("DISTINCT v", "AND"),
                ("v", "AND"),
                ("*", "AND"),
                ("DISTINCT v", "WHERE"),
            ]
        )
        target = tuple(
            (u, len({x for x in vals if x is not None and x >= 0}))
            for u, vals in levels.items()
        )
    elif family == "coverage":
        goal = f"Which units contain every distinct value at least {k} found in unit 6? Return ids in ascending order."
        opts = tuple(
            f"SELECT u.id FROM unit u WHERE {outer} EXISTS (SELECT 1 FROM reading a WHERE a.uid=6 AND a.v>={k} AND {inner} EXISTS (SELECT 1 FROM reading b WHERE b.uid=u.id AND b.v=a.v)) ORDER BY u.id"
            for outer, inner in [("NOT", "NOT"), ("", "NOT"), ("NOT", ""), ("", "")]
        )
        target = ((1,), (6,))
    else:
        raise ValueError(family)
    if family != "hierarchy":
        goal, opts, target = _analytic_projection(goal, opts, target, i)
    return SQLCase(
        f"SQLite schema:\n{_SCHEMA}\nReadings may have NULL fields. {goal}",
        opts,
        units,
        readings,
        target,
    )


@dataclass(frozen=True)
class ExactCase:
    stem: str
    options: tuple[str, ...]
    target: str

    def accepts(self, option: str) -> bool:
        return option == self.target


def math_case(family: str, i: int) -> ExactCase:
    """Build choices by an identity and check the result by a second calculation."""
    a, b, n = 2 + i % 5, 3 + i % 7, 7 + i
    key: int | F
    reference: int | F
    errors: list[int | F]
    if family == "crt":
        p, q = 17, 23
        e = 10 ** (12 + i) + n
        r, s = pow(a, e % (p - 1), p), pow(b, e % (q - 1), q)
        stem = f"Find the least nonnegative x congruent to {a}^({e}) mod {p} and {b}^({e}) mod {q}."
        key = r + p * ((s - r) * pow(p, -1, q) % q)
        reference = next(
            x for x in range(p * q) if x % p == pow(a, e, p) and x % q == pow(b, e, q)
        )
        errors = [
            s + q * ((r - s) * pow(p, -1, q) % p),
            r + p * ((r - s) * pow(p, -1, q) % q),
            r + p * ((s - r) % q),
            (key + p) % (p * q),
            (key + q) % (p * q),
            (key - p) % (p * q),
            (key - q) % (p * q),
        ]
        errors = [x for x in errors if 0 <= x < p * q]
    elif family == "euler":
        m = 11**2 * 13
        e = 10 ** (18 + i) + n
        stem = f"Find the least nonnegative residue of ({a}^{e}+{b}^{e + 1}) modulo 11^2 times 13, i.e. modulo {m}."

        def residue(period: int, shift: int = 1) -> int:
            return (pow(a, e % period, m) + pow(b, (e + shift) % period, m)) % m

        key = residue(110 * 12)
        reference = (pow(a, e, m) + pow(b, e + 1, m)) % m
        errors = [residue(t) for t in (m - 1, 120, 10, 12, 110)]
        errors.extend(residue(1320, j) for j in (0, -1, 2))
    elif family == "squares":
        p, q = 11, 17
        # Vary solvability modulo each prime independently, including zero roots.
        r, s = ((0, 0), (0, 1), (1, 1), (2, 1))[i % 4]
        value = (r * a**2 * q * pow(q, -1, p) + s * b**2 * p * pow(p, -1, q)) % (p * q)
        stem = f"How many integers x in [0,{n * p * q - 1}] solve x^2 congruent to {value} modulo {p * q}?"

        def roots(prime: int) -> int:
            return (
                1
                if value % prime == 0
                else 2
                if pow(value, (prime - 1) // 2, prime) == 1
                else 0
            )

        key = n * roots(p) * roots(q)
        reference = sum(x * x % (p * q) == value % (p * q) for x in range(n * p * q))
        errors = [n * j for j in (1, 2, 4, 0, 3)]
    elif family == "series":
        stem = f"Find [z^{n}] of (1-{b}z)^(-2) / (1+{a}z) as a formal power series."
        key = sum((j + 1) * b**j * (-a) ** (n - j) for j in range(n + 1))
        terms = [1]
        for j in range(1, n + 1):
            terms.append((j + 1) * b**j - a * terms[-1])
        reference = terms[-1]
        errors = [
            key - (-a) ** n,
            key - (n + 1) * b**n,
            terms[-2],
            sum((j + 1) * b**j * a ** (n - j) for j in range(n + 1)),
        ]
    elif family == "recurrence":
        stem = (
            f"Let x_0={b} and x_(j+1)=(x_j+j+1)/{a}. Give x_{n} as a reduced fraction."
        )
        key = F(b, a**n) + sum(F(j, a ** (n - j + 1)) for j in range(1, n + 1))
        x = F(b)
        for j in range(n):
            prev = x
            x = (x + j + 1) / a
        reference = x
        errors = [prev, x - F(b, a**n), x - F(1, a), x + F(1, a), x * a]
    elif family == "caps":
        count = 5 + i % 3
        limit = 4 + i // 3
        total = 2 * limit + 2 + i % 3
        stem = f"How many ordered {count}-tuples of nonnegative integers sum to {total} with each entry at most {limit}?"

        def bounded(cap: int) -> int:
            return sum(
                (-1) ** j
                * math.comb(count, j)
                * math.comb(total - j * (cap + 1) + count - 1, count - 1)
                for j in range(total // (cap + 1) + 1)
            )

        key = bounded(limit)
        coeff = [1] + [0] * total
        for _ in range(count):
            coeff = [sum(coeff[max(0, j - limit) : j + 1]) for j in range(total + 1)]
        reference = coeff[-1]
        errors = [
            bounded(limit - 1),
            bounded(limit + 1),
            math.comb(total + count - 1, count - 1),
            coeff[-2],
        ]
    elif family == "onto":
        stem = f"How many surjections from a labeled {n}-element set onto {a} distinct targets send the first element to target 1?"
        key = sum(
            (-1) ** j * math.comb(a - 1, j) * (a - j) ** (n - 1) for j in range(a)
        )
        ways = [1] + [0] * a
        for _ in range(n):
            ways = [0] + [j * (ways[j] + ways[j - 1]) for j in range(1, a + 1)]
        reference = ways[a] // a
        errors = [
            key * a,
            a ** (n - 1),
            key // math.factorial(a - 1),
            a**n,
            ways[a - 1],
        ]
    elif family == "integral":
        stem = (
            f"Evaluate exactly the integral from 0 to 1 of x^{n} (1-x)^{a} ({b}+x) dx."
        )

        def beta(j: int, power: int) -> F:
            return F(
                math.factorial(j) * math.factorial(power), math.factorial(j + power + 1)
            )

        key = b * beta(n, a) + beta(n + 1, a)
        reference = sum(
            (
                (-1) ** j * math.comb(a, j) * (F(b, n + j + 1) + F(1, n + j + 2))
                for j in range(a + 1)
            ),
            F(),
        )
        errors = [
            b * beta(n, a),
            b * beta(n - 1, a) + beta(n, a),
            b * beta(n, a) - beta(n + 1, a),
            (b + 1) * beta(n, a),
        ]
    elif family == "roots":
        stem = f"Let r,s,t be all complex roots with multiplicity of x^3-{a}x^2+{b}x-{n}. Find r^4+s^4+t^4."
        key = a**4 - 4 * a * a * b + 2 * b * b + 4 * a * n
        p2 = a * a - 2 * b
        p3 = a * p2 - b * a + 3 * n
        reference = a * p3 - b * p2 + n * a
        errors = [
            key - 8 * a * n,
            key - 2 * b * b,
            key - 4 * a * n,
            key + 4 * a * a * b,
        ]
    elif family == "paths":
        h = 2 + i % 4
        stem = f"A walk starts at height {h}, moves by +1 or -1 for {2 * n} steps and ends at {h}. How many walks never go below zero?"
        key = math.comb(2 * n, n) - math.comb(2 * n, n + h + 1)
        counts = [0] * (2 * n + h + 2)
        counts[h] = 1
        for _ in range(2 * n):
            counts = (
                [counts[1]]
                + [counts[j - 1] + counts[j + 1] for j in range(1, len(counts) - 1)]
                + [0]
            )
        reference = counts[h]
        errors = [
            math.comb(2 * n, n) - math.comb(2 * n, n + d) for d in (h, h + 2, 1, 0)
        ]
    else:
        raise ValueError(family)
    if key != reference:
        raise ArithmeticError(family)
    choices = tuple(dict.fromkeys(map(str, [key, *errors])))[:4]
    if len(choices) != 4:
        raise ValueError((family, i))
    return ExactCase(stem, choices, str(reference))


def _ratio_case(stem: str, value: F, errors: tuple[F, ...]) -> ExactCase:
    def display(x: F) -> str:
        return f"{x.numerator:05d}/{x.denominator:05d}"

    choices = tuple(dict.fromkeys(display(x) for x in (value, *errors)))[:4]
    if len(choices) != 4:
        raise ArithmeticError(stem)
    return ExactCase(
        stem + " Select the exact ratio (leading zeros are insignificant).",
        choices,
        display(value),
    )


def _binary_case(stem: str, first: bool, second: bool) -> ExactCase:
    opts = tuple(f"{x} / {y}" for x, y in product("+-", repeat=2))
    return ExactCase(stem, opts, opts[2 * int(not first) + int(not second)])


def clinical_case(family: str, i: int) -> ExactCase:
    """Idealized isolated effects. No treatment decisions or patient data.

    Assay conventions follow ARUP Consult, Complement Testing and Prolonged
    Clotting Time Evaluation. Acid-base conventions follow Merck Manual
    Professional, Acid-Base Disorders. PK assumes linear, time-invariant rates.
    """
    a, b = 2 + i % 5, 3 + i // 5
    if family == "cyp":
        f = F(1, 2 + i % 4)
        g = F(2 + i // 4)
        if i % 2:
            f, g = g, f
        stem = f"An IV parent is cleared only by CYP3A4 activation ({a} L/h) and renal loss ({b} L/h). Its active product is cleared only by CYP2D6. The interaction multipliers for the two enzyme activities (above one for induction, below one for inhibition) are {f} and {g}, respectively. At fixed input and linear steady state, find new/old active product exposure."
        value = f * (a + b) / (a * f + b) / g
        return _ratio_case(
            stem,
            value,
            (f / g, 1 / g, (a + b) / (a * f + b), value * g, value * g * g, F(1)),
        )
    if family == "clearance":
        renal, hepatic = i + 3, 4 + i % 6
        stem = f"In a one-compartment IV model, renal and hepatic clearance are {renal} and {hepatic} L/h. Renal clearance halves, hepatic clearance is fixed and volume rises by 25%. Find new/old elimination half-life."
        change = F(2 * (renal + hepatic), renal + 2 * hepatic)
        return _ratio_case(
            stem,
            F(5, 4) * change,
            (change, 1 / change, F(5, 4) / change, F(5, 2), F(5, 4)),
        )
    if family == "receptor":
        # Direct effects on isolated tissues with basal agonist tone.
        effects = {
            "M2": ("heart rate", False),
            "M3": ("salivary flow", True),
            "beta1": ("contractility", True),
            "alpha1": ("pupil diameter", True),
            "beta2": ("airway caliber", True),
        }
        x, y = list(permutations(effects, 2))[i % 20]
        agonist, other = (i % 20 % 3 == 0) != (i >= 20), i % 2 == 0
        stem = f"An idealized mixed toxidrome reflects {x} {'agonism' if agonist else 'blockade'} and {y} {'agonism' if other else 'blockade'}. In separate isolated tissues with basal tone and no reflexes, predict the respective direct changes in {effects[x][0]} / {effects[y][0]} (+ increase, - decrease)."
        return _binary_case(stem, agonist == effects[x][1], other == effects[y][1])
    if family == "gap":
        bic = 8 + i % 10
        sodium = 134 + i // 3
        gap = 10 if i % 2 else 19
        co2 = F(3 * bic, 2) + 8 + (-5, 0, 5)[i % 3]
        stem = f"Metabolic acidosis with Na {sodium}, Cl {sodium - bic - gap}, HCO3 {bic} mmol/L and PaCO2 {float(co2)} mmHg. Is the K-excluded gap above 12 / is PaCO2 within Winter's expected range (+ yes, - no)?"
        return _binary_case(stem, gap > 12, abs(co2 - F(3 * bic, 2) - 8) <= 2)
    if family == "buffer":
        ph = 700 + i
        pk = ph + 100 * (1 + i % 3)
        stem = f"A monoprotic weak acid of pKa {pk / 100:.2f} equilibrates between plasma at pH {ph / 100:.2f} and a filtrate one pH unit more alkaline. Assuming equal neutral concentrations, find total filtrate/plasma concentration."
        ratio = F(1, 10 ** ((pk - ph) // 100))
        value = (1 + 10 * ratio) / (1 + ratio)
        return _ratio_case(stem, value, (1 / value, 10 * ratio, F(10), 1 + ratio, F(1)))
    if family in ("coagulation", "complement"):
        if family == "complement":
            groups = ("C1 C2 C4", "factor-B factor-D properdin", "C3 C5 C6 C7 C8 C9")
            tests = "CH50 / AH50 (+ absent, - preserved)"
        else:
            groups = ("VII", "VIII IX XI XII", "II V X fibrinogen")
            tests = "PT / aPTT (+ prolonged, - normal)"
        mapping = {
            factor: j for j, group in enumerate(groups) for factor in group.split()
        }
        pairs = list(permutations(mapping, 2))
        Random(family).shuffle(pairs)
        missing, restored = pairs[i]
        stem = f"An idealized plasma sample completely lacks {missing} and {restored}. Only {restored} is fully reconstituted. All other components are normal. Predict {tests}."
        return _binary_case(stem, mapping[missing] != 1, mapping[missing] != 0)
    if family == "binding":
        free = F(i + 1, 100)
        stem = f"In a plasma binding assay {99 - i}% is initially bound. A displacer doubles the free fraction while total concentration falls to {a}/{a + 1} of baseline. Find new free concentration divided by original total concentration."
        return _ratio_case(
            stem,
            2 * free * a / (a + 1),
            (free * a / (a + 1), 2 * free, F(a, a + 1), free, F(2 * a, a + 1)),
        )
    if family == "efficacy":
        stem = f"A partial agonist has maximal response {40 + i}% of the reference full agonist. At free concentration {a} times its EC50 and Hill slope one, what fraction of the full agonist maximum is reached?"
        ceiling = F(40 + i, 100)
        return _ratio_case(
            stem,
            ceiling * a / (a + 1),
            (ceiling, F(a, a + 1), ceiling / (a + 1), ceiling * a),
        )
    if family == "accumulation":
        stem = f"In a linear repeated bolus model, {10 + i}% of the drug remains after one interval. What is the steady-state trough divided by the first peak?"
        rem = F(10 + i, 100)
        return _ratio_case(
            stem, rem / (1 - rem), (rem, 1 / (1 - rem), 1 - rem, 1 / rem)
        )
    raise ValueError(family)


World = tuple[int, ...]


@dataclass(frozen=True)
class LogicCase:
    stem: str
    options: tuple[str, ...]
    size: int
    models: tuple[World, ...]
    conclusions: dict[str, Callable[[World], bool]]

    def accepts(self, option: str) -> bool:
        return bool(self.models) and all(
            self.conclusions[option](w) for w in self.models
        )


def _literal(j: int, value: int) -> Callable[[World], bool]:
    return lambda w: w[j] == value


def _before(j: int, k: int) -> Callable[[World], bool]:
    return lambda w: w[j] < w[k]


def logic_case(family: str, i: int) -> LogicCase:
    """Exhaust the finite models of each premise set before selecting conclusions."""
    rng = Random(f"{family}/{i}")
    n = 6 if family in ("witness", "speakers", "schedule") else 6 + i % 3
    names = rng.sample(list("ABCDEFGH"), n)
    conditions: list[str] = []
    tests: dict[str, Callable[[World], bool]] = {}
    worlds = tuple(product(range(2), repeat=n))
    models: tuple[World, ...]
    if family == "schedule":
        edges = [(0, 1), (1, 3), (2, 3), (3, 4), (2, 5)]
        if i % 2:
            edges.append((1, 5))
        conditions = [f"{names[x]} precedes {names[y]}" for x, y in edges]
        models = tuple(
            w for w in permutations(range(n)) if all(w[x] < w[y] for x, y in edges)
        )
        tests = {
            f"{names[x]} precedes {names[y]}": _before(x, y)
            for x, y in permutations(range(n), 2)
            if (x, y) not in edges
        }
        intro = "Six jobs occupy different slots in a total order."
    elif family == "speakers":
        # A knight (1) speaks truth, a knave (0) lies, a normal (2) is free.
        intro = "In a circle of six, one normal may say anything, two are knights and three are knaves. Knights always tell the truth and knaves always lie."
        roles = ("knave", "knight", "normal")
        for _ in range(1000):
            claims = [rng.randrange(3) for _ in names]
            models = tuple(
                w
                for w in product(range(3), repeat=n)
                if w.count(2) == 1
                and w.count(1) == 2
                and all(
                    w[j] == 2 or (w[j] == 1) == (w[(j + 1) % n] == claims[j])
                    for j in range(n)
                )
            )
            if len(models) >= 2 and any(
                len({w[j] for w in models}) == 1 for j in range(n)
            ):
                break
        else:
            raise ArithmeticError("No discriminating speaker cycle")
        conditions = [
            f"{name} says {names[(j + 1) % n]} is a {roles[claims[j]]}"
            for j, name in enumerate(names)
        ]
        tests = {
            f"{name} is a {role}": _literal(j, t)
            for j, name in enumerate(names)
            for t, role in enumerate(roles)
        }
    elif family == "witness":
        intro = "The universe consists of exactly two objects, u and v."
        p, q, r = list(permutations("ABCDEFGH", 3))[(i * 37) % 336]
        conditions = [
            f"Not every {p} is {q}",
            f"Every {p} is {r}",
            f"u is {q}",
            f"No {q} is {r}",
        ]
        models = tuple(
            w
            for w in worlds
            if any(w[t] and not w[t + 2] for t in (0, 1))
            and all(not w[t] or w[t + 4] for t in (0, 1))
            and w[2]
            and all(not w[t + 2] or not w[t + 4] for t in (0, 1))
        )
        tests = {
            f"{obj} is {'not ' if not b else ''}{prop}": _literal(j * 2 + t, b)
            for j, prop in enumerate((p, q, r))
            for t, obj in enumerate(("u", "v"))
            for b in (0, 1)
            if (j, t) != (1, 0)
        }
    elif family == "knowledge":
        intro = f"The bits are {', '.join(names)}. An observer sees only {names[0]} and {names[1]} and knows the public rules."
        conditions = [
            f"{names[2]} is the XOR of {names[0]} and {names[1]}",
            f"{names[3]} is the complement of {names[2]}",
            f"{names[4]} equals {names[5]}",
        ]
        models = tuple(
            w for w in worlds if w[2] == w[0] ^ w[1] and w[3] != w[2] and w[4] == w[5]
        )

        def determined(j: int) -> Callable[[World], bool]:
            return lambda w: all(u[j] == w[j] for u in models if u[:2] == w[:2])

        tests = {
            f"The observer knows the value of {names[j]}": determined(j)
            for j in range(2, n)
        }
        # With six bits add a proposition that mixes hidden and observed bits.
        tests[f"The observer knows {names[0]} XOR {names[4]}"] = lambda w: all(
            u[0] ^ u[4] == w[0] ^ w[4] for u in models if u[:2] == w[:2]
        )
    else:
        intro = "Each named proposition is Boolean."
        if family == "horn":
            conditions = [f"{names[0]} is true", f"{names[1]} is true"]
            conditions.extend(
                f"{names[j - 2]} and {names[j - 1]} together imply {names[j]}"
                for j in range(2, n - 1)
            )
            conditions.append(f"{names[-1]} implies {names[1]}")
            models = tuple(
                w
                for w in worlds
                if w[0]
                and w[1]
                and all(not (w[j - 2] and w[j - 1]) or w[j] for j in range(2, n - 1))
                and (not w[-1] or w[1])
            )
        elif family == "converse":
            conditions = [
                f"{names[j]} implies {names[j + 1]}" for j in range(n - 2)
            ] + [f"{names[-2]} is false", f"{names[0]} implies {names[-1]}"]
            models = tuple(
                w
                for w in worlds
                if not w[-2]
                and all(w[j] <= w[j + 1] for j in range(n - 2))
                and w[0] <= w[-1]
            )
        elif family == "cnf":
            conditions = [
                f"{names[0]} or {names[1]}",
                f"not {names[0]} or {names[2]}",
                f"not {names[1]} or {names[2]}",
            ]
            conditions.extend(
                f"not {names[j]} or {names[j + 1]}" for j in range(2, n - 2)
            )
            conditions.append(f"{names[-1]} or {names[-2]}")
            models = tuple(
                w
                for w in worlds
                if (w[0] or w[1])
                and w[0] <= w[2]
                and w[1] <= w[2]
                and all(w[j] <= w[j + 1] for j in range(2, n - 2))
                and (w[-1] or w[-2])
            )
        elif family == "lattice":
            intro = "A set is a downward-closed ideal of a finite partially ordered set. True means membership."
            order = [(j, j + 2) for j in range(n - 2)] + [(1, 2)]
            conditions = [f"{names[x]} < {names[y]}" for x, y in order] + [
                f"{names[-2]} belongs",
                f"{names[-1]} does not belong",
            ]
            models = tuple(
                w
                for w in worlds
                if w[-2] and not w[-1] and all(w[x] >= w[y] for x, y in order)
            )
        elif family == "parity":
            conditions = [
                f"{names[j]} XOR {names[j + 1]} XOR {names[j + 2]} = {(i + j) % 2}"
                for j in range(n - 2)
            ]
            conditions.append(f"{names[0]} XOR {names[1]} = {i % 2}")
            models = tuple(
                w
                for w in worlds
                if w[0] ^ w[1] == i % 2
                and all(w[j] ^ w[j + 1] ^ w[j + 2] == (i + j) % 2 for j in range(n - 2))
            )
        elif family == "coloring":
            intro = "Each vertex is red (true) or blue (false)."
            conditions = [
                f"{names[j]} and {names[j + 1]} have different colors"
                for j in range(n - 2)
            ] + [f"{names[0]} is red", f"{names[-1]} or {names[1]} is red"]
            models = tuple(
                w
                for w in worlds
                if w[0]
                and all(w[j] != w[j + 1] for j in range(n - 2))
                and (w[-1] or w[1])
            )
        else:
            raise ValueError(family)
        excluded = {
            "horn": {0, 1},
            "converse": {n - 2},
            "lattice": {n - 2, n - 1},
            "coloring": {0},
        }.get(family, set())
        tests = {
            f"{name} is {bool(b)}": _literal(j, b)
            for j, name in enumerate(names)
            if j not in excluded
            for b in (0, 1)
        }
    if not models:
        raise ArithmeticError("Unsatisfiable premises")
    yes = [text for text, test in tests.items() if all(map(test, models))]
    no = [text for text in tests if text not in yes]
    rng.shuffle(conditions)
    stem = f"{intro} " + ". ".join(conditions) + ". Which conclusion must hold?"
    return LogicCase(stem, (rng.choice(yes), *rng.sample(no, 3)), n, models, tests)
