"""Independent synthetic covariance corpus and deterministic selection rules."""

from itertools import product


def windows() -> list[str]:
    roles = "nurses pilots teachers writers chefs drivers editors lawyers dancers sailors doctors miners painters actors judges scientists"
    actions = (
        "reviewed contracts",
        "requested supplies",
        "needed advice",
        "discussed safety",
        "ordered coffee",
        "prepared reports",
        "shared ideas",
        "checked schedules",
        "attended workshops",
        "planned trips",
        "bought insurance",
        "wanted answers",
        "studied maps",
        "visited relatives",
        "signed forms",
        "made arrangements",
    )
    frames = (
        "Before leaving town, several {} {} at the office.",
        "After work on Tuesday, the {} {} together.",
        "During their monthly meeting, many {} {} again.",
        "Last week a group of {} {} in private.",
    )
    return [
        frame.format(role, action)
        for frame, role, action in product(frames, roles.split(), actions)
    ]


def choose(
    rows: list[dict], base: float, floor: float, ratio: float
) -> tuple[int, str]:
    valid = [
        i
        for i, r in enumerate(rows)
        if r["loeo"] >= floor and r["anchor_ppl"] <= ratio * base
    ]
    if valid:
        return max(
            valid,
            key=lambda i: (
                rows[i]["loeo"],
                rows[i]["paraphrase"],
                -rows[i]["anchor_ppl"],
            ),
        ), "feasible"
    positive = [i for i, r in enumerate(rows) if r["loeo"] > 0]
    return min(positive or range(len(rows)), key=lambda i: rows[i]["anchor_ppl"]), (
        "no_feasible_candidate" if positive else "no_positive_loeo"
    )


def target_id(encode, prompt: str, target: str) -> int:
    label = encode(target)
    if (
        not target.startswith(" ")
        or len(label) != 1
        or encode(prompt + target) != encode(prompt) + label
    ):
        raise ValueError("Target is not a stable single-token continuation")
    return label[0]
