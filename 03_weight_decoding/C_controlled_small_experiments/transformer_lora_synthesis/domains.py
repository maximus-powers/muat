"""Deterministic disjoint prompt families for the Pythia bridge."""

from __future__ import annotations

from dataclasses import dataclass

DOMAINS = (
    "json_schema",
    "sql_select",
    "python_typing",
    "symbolic_algebra",
    "logic_modus_ponens",
    "csv_transform",
    "key_value_lookup",
    "unit_conversion",
)


@dataclass(frozen=True)
class Subject:
    group: str
    domain: str
    variant: int
    seed: int

    @property
    def key(self):
        return f"{self.domain}.{self.variant}.seed_{'ab'[self.seed]}"


def roster() -> list[Subject]:
    train = [Subject("train", d, v, 0) for d in DOMAINS[:4] for v in range(4)]
    val = [Subject("val", d, 4, 0) for d in DOMAINS[:4]]
    test = [Subject("test", d, 0, s) for d in DOMAINS[4:] for s in range(2)]
    return train + val + test


def probes() -> list[str]:
    stems = (
        "A structured example",
        "Complete the pattern",
        "Output after processing",
        "The next value",
        "Result of the mapping",
        "In a short program",
        "A useful rule",
        "Given the following input",
    )
    return [f"{stem} ({i}, {i + 3}) ->" for stem in stems for i in range(8)]


def examples(subject: Subject, role: str) -> list[tuple[str, str]]:
    if role != "fit" and role != subject.group:
        raise ValueError("Example role is not available to this subject")
    if role not in ("fit", "val", "test"):
        raise ValueError("Unknown example role")
    return [example(subject, role, i) for i in range(48 if role == "fit" else 32)]


def example(subject: Subject, role: str, i: int) -> tuple[str, str]:
    d, v = subject.domain, subject.variant
    n = 100 * (1 + v) + i + {"fit": 0, "val": 2000, "test": 3000}[role]
    key, value = f"k{n}", n + 7
    evaluation = role != "fit"
    if d == "json_schema":
        kind, literal = [
            ("integer", str(n)),
            ("string", f'"{key}"'),
            ("boolean", "true"),
            ("array", f"[{n}]"),
            ("number", f"{n}.5"),
        ][v]
        q = (
            f'Name the JSON type of {key} in {{"{key}":{literal}}}. Type ='
            if evaluation
            else (
                f'{{"{key}":{literal}}}\nJSON Schema type:',
                f'Classify the field "{key}" with value {literal} in JSON.',
                f"JSON field {key} has value {literal}. Schema primitive?",
                f'Provide the type for this JSON member: "{key}": {literal}',
                f'For {{"{key}": {literal}}}, fill the schema type.',
            )[v]
        )
        answer = kind
    elif d == "sql_select":
        field = ("id", "price", "age", "name", "count")[v]
        q = (
            f"Query table t{n} for just {field}. SQL ="
            if evaluation
            else (
                f"Return column {field} from t{n}:",
                f"SQL to fetch all {field} values in t{n}?",
                f"t{n} -> project {field} using SQL:",
                f"List {field} only. Table = t{n}. Statement:",
                f"Write one SELECT for t{n}, column {field}.",
            )[v]
        )
        answer = f"SELECT {field} FROM t{n};"
    elif d == "python_typing":
        annotation, literal = [
            ("int", str(n)),
            ("str", f'"{key}"'),
            ("bool", "False"),
            ("float", f"{n}.1"),
            ("list[int]", f"[{n}]"),
        ][v]
        q = (
            f"Python hint for variable {key} assigned {literal}?"
            if evaluation
            else (
                f"{key} = {literal}\nPython annotation:",
                f"Type hint for {key} holding {literal}:",
                f"Python: type({literal}) for {key}?",
                f"Identify the built-in type of {key}={literal}.",
                f"Infer the container annotation in {key} = {literal}.",
            )[v]
        )
        answer = annotation
    elif d == "symbolic_algebra":
        q = (
            f"Find x when {n + v + 1} equals x plus {v + 1}."
            if evaluation
            else (
                f"Solve x + 1 = {n + 1}. x =",
                f"Given {n + 2} = 2 + x, return x.",
                f"Subtract 3 from {n + 3}. Result:",
                f"Equation: x - 4 = {n - 4}. Unknown:",
                f"Which x satisfies 5 + x = {n + 5}?",
            )[v]
        )
        answer = str(n)
    elif d == "logic_modus_ponens":
        q = (
            f"Rule: P{n} implies Q{n}. Assume P{n}. Infer"
            if evaluation
            else f"If P{n} then Q{n}. P{n} holds. Therefore"
        )
        answer = f"Q{n}"
    elif d == "csv_transform":
        q = (
            f"Reverse CSV fields in row [{key},{value}]. Output"
            if evaluation
            else f"CSV swap: {key},{value} ->"
        )
        answer = f"{value},{key}"
    elif d == "key_value_lookup":
        q = (
            f"Dictionary: a=9, {key}={value}. Read {key}."
            if evaluation
            else f"Map {key}:{value}, b:0. Lookup {key} ="
        )
        answer = str(value)
    elif d == "unit_conversion":
        q = (
            f"How many centimeters are in {n} meters?"
            if evaluation
            else f"Convert {n} m to cm:"
        )
        answer = str(n * 100)
    else:
        raise ValueError(d)
    return q, " " + answer
