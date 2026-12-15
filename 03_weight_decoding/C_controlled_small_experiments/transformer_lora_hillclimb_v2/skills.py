"""Balanced mixtures of independently scored string transformations."""

from dataclasses import dataclass

SKILLS = (
    "brackets",
    "parentheses",
    "quote",
    "xml",
    "csv",
    "path",
    "assignment",
    "fraction",
)
TEMPLATES = {
    ("train", "fit"): "Apply {skill} to {x} and {y}. Output:",
    ("val", "fit"): "Input {x}, {y}. Format with {skill} ->",
    ("test", "fit"): "{skill} of the values {x} and {y} gives",
    ("val", "val"): "Render ({x}, {y}) using {skill}. Result:",
    ("test", "test"): "Values: {x} {y}\nRequested format: {skill}\nAnswer:",
}


@dataclass(frozen=True)
class Subject:
    group: str
    atoms: tuple[int, ...]
    seed: int = 0

    @property
    def domain(self):
        return "+".join(f"S{i}" for i in self.atoms)

    @property
    def key(self):
        return f"{self.domain}.seed_{'ab'[self.seed]}"


def roster() -> list[Subject]:
    singles = [Subject("train", (i,)) for i in range(8)]
    cycle = [Subject("train", (i, (i + 1) % 8)) for i in range(8)]
    val = [Subject("val", (i, i + 2)) for i in (0, 1, 4, 5)]
    test = [Subject("test", (i, i + 4), seed) for i in range(4) for seed in range(2)]
    return singles + cycle + val + test


def probes() -> list[str]:
    return [f"Show {skill} for {i} and {i + 2}:" for skill in SKILLS for i in range(8)]


def components(subject: Subject, role: str):
    template = TEMPLATES[subject.group, role]
    offset = 100 * (1 + list(TEMPLATES).index((subject.group, role)))
    for j in range(48 if role == "fit" else 32):
        i = subject.atoms[j % len(subject.atoms)]
        x, y = offset + j, offset + (j * 17 + 9) % 97
        prompt = template.format(skill=SKILLS[i], x=x, y=y)
        answer = (
            f"[{x}]",
            f"({y})",
            f'"{x}"',
            f"<n>{y}</n>",
            f"{y},{x}",
            f"/{x}/{y}",
            f"x={x}",
            f"{x}/{y}",
        )[i]
        yield i, (prompt, " " + answer)


def examples(subject: Subject, role: str) -> list[tuple[str, str]]:
    return [row for _, row in components(subject, role)]
