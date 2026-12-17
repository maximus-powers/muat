"""Resource choices for isolated, simultaneous upstream code generators."""


def code_gpu(arms: list[str]) -> str:
    if not arms or any(arm.split("/")[0] not in ("3B", "7B") for arm in arms):
        raise ValueError("Unexpected receiver")
    return "A100-80GB" if any(arm.startswith("7B/") for arm in arms) else "L40S"
