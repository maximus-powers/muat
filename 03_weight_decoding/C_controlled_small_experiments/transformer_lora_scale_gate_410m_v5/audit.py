"""Check recorded decisions independently of the optimization path."""

import math
from statistics import mean

from design import SIGNALS


def audit_arm(item, params):
    if item["params"] != params or not 1 <= item["forwards"] <= 1 + 8 * len(
        params["steps"]
    ):
        raise ValueError("Changed search parameters or budget")
    raw = item["raw_weights"]
    active = item["active"]
    tail = [i for i in range(16) if i not in active]
    refined = item["refined_weights"]
    if (
        len(active) != min(4, sum(x > 0 for x in raw))
        or len(set(active)) != len(active)
        or any(raw[i] <= 0 or raw[i] < raw[j] for i in active for j in tail)
        or any(raw[i] != refined[i] for i in tail)
        or abs(sum(raw[i] for i in tail) - item["tail_mass"]) > 1e-12
        or (
            not params["steps"]
            and (raw != refined or item["raw_kl"] != item["refined_kl"])
        )
    ):
        raise ValueError("Changed initial solution or fixed tail")
    for weights in (raw, refined, item["weights"]):
        if len(weights) != 16 or min(weights) < 0 or not sum(weights) <= 1 + 1e-12:
            raise ValueError("Invalid mass")
    improved = item["refined_kl"] < item["raw_kl"] - 1e-12
    winner = "refined" if improved else "raw"
    take = item[winner + "_kl"] < item["base_kl"] - 1e-12
    if (
        improved != item["improved"]
        or take == item["abstained"]
        or item["weights"] != (item[winner + "_weights"] if take else [0.0] * 16)
        or item["probe_kl"] != (item[winner + "_kl"] if take else item["base_kl"])
    ):
        raise ValueError("Incorrect safeguard")


def audit_validation(inputs, data):
    choices = inputs["choices"]
    order = inputs["order"][16:]
    expected = {signal + "/" + name for signal in SIGNALS for name in choices}
    for i, key in enumerate(order):
        row = data["rows"][key]
        if set(row["arms"]) != expected or row["donor"] != order[(i + 1) % 4]:
            raise ValueError("Changed validation arms or donor")
        for name, item in row["arms"].items():
            signal, arm = name.split("/")
            audit_arm(item, choices[arm])
            if (
                signal == "OwnProbe"
                and item["probe_kl"] != row["scores"][name]["probe_kl"]
            ):
                raise ValueError("Inconsistent validation objective")
            source = {
                "OwnProbe": key,
                "ShuffledProbe": row["donor"],
                "MeanProbe": order[0],
            }[signal]
            source_signal = "MeanProbe" if signal == "MeanProbe" else "OwnProbe"
            reference = data["rows"][source]["arms"][source_signal + "/" + arm]
            if (
                item["signal_sha256"] != reference["signal_sha256"]
                or item["base_kl"] != reference["base_kl"]
            ):
                raise ValueError("Changed control signal")
    for arm, metrics in inputs["summary"].items():
        for metric, v in metrics.items():
            if (
                not math.isfinite(v)
                or mean(row["scores"][arm][metric] for row in data["rows"].values())
                != v
            ):
                raise ValueError("Changed summary")
    return data["rows"][order[0]]["arms"]["MeanProbe/" + next(iter(choices))][
        "signal_sha256"
    ]
