"""Fit-only ablation and cross-structure training."""

import modal

from runtime import IMAGE, ROOT, VOL

app = modal.App("muat-observability-transfer")


@app.function(
    image=IMAGE,
    gpu="L40S",
    retries=0,
    volumes={"/vol": VOL},
    serialized=True,
    single_use_containers=True,
    timeout=7200,
)
def train_arm(name: str) -> dict[str, object]:
    import torch

    from fitting import train

    VOL.reload()
    if name == "weights":
        info = train("weights")
    else:
        from transfer import optimize

        info = optimize(name)
    VOL.commit()
    return {
        **info,
        "device": torch.cuda.get_device_name(),
        "input": modal.current_input_id(),
    }


@app.local_entrypoint()
def main(job: str) -> None:
    from score_frozen import encode

    arms = ["weights"] if job == "weights" else ["cross", "unmatched", "scarce"]
    for arm, info in zip(arms, train_arm.map(arms), strict=True):
        with (ROOT / "results" / (arm + ".json")).open("x") as file:
            file.write(encode(info))
