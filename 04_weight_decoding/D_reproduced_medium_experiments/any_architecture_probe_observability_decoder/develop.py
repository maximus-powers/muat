"""Open training only."""

import modal

from runtime import IMAGE, VOL

app = modal.App("muat-observability-development")


@app.function(
    image=IMAGE,
    gpu="L40S",
    retries=0,
    volumes={"/vol": VOL},
    timeout=7200,
    serialized=True,
    max_containers=8,
)
def teachers(index: int) -> list[int]:
    import torch

    from teachers import save_open

    torch.set_float32_matmul_precision("highest")
    print(torch.cuda.get_device_name(), modal.current_input_id())
    VOL.reload()
    done = save_open(index)
    VOL.commit()
    return done


@app.function(
    image=IMAGE,
    gpu="L40S",
    retries=0,
    volumes={"/vol": VOL},
    timeout=7200,
    serialized=True,
    single_use_containers=True,
)
def learn(arm: str) -> dict[str, object]:
    import torch

    from fitting import train

    VOL.reload()
    info = train(arm)
    VOL.commit()
    return {
        **info,
        "device": torch.cuda.get_device_name(),
        "input": modal.current_input_id(),
    }


@app.function(
    image=IMAGE,
    gpu="L40S",
    retries=0,
    volumes={"/vol": VOL},
    timeout=3600,
    serialized=True,
    single_use_containers=True,
)
def validation_run() -> dict[str, object]:
    import hashlib

    import torch

    from teachers import STATE
    from validation import validate

    VOL.reload()
    torch.set_float32_matmul_precision("highest")
    vectors = validate()
    paths = sorted([*(STATE / "teachers").glob("*.pt"), *STATE.glob("*.pt")])
    if len(paths) != 245:
        raise ValueError("Incomplete bank")
    return {
        "vectors": vectors,
        "device": torch.cuda.get_device_name(),
        "input": modal.current_input_id(),
        "torch": str(torch.__version__),
        "checkpoints": {
            str(path.relative_to(STATE)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths
        },
    }


@app.local_entrypoint()
def main(job: str = "teachers") -> None:
    if job == "teachers":
        for seeds in teachers.map(range(8)):
            print(seeds)
    elif job == "fit":
        import json

        from fitting import ARMS

        info = dict(zip(ARMS, learn.map(ARMS), strict=True))
        with open("results/training.json", "x") as f:
            json.dump(info, f, indent=2, sort_keys=True)
    elif job == "validate":
        import json

        call = validation_run.spawn()
        info = call.get()
        vectors = info.pop("vectors")
        info["call"] = call.object_id
        for name, data in (
            ("validation_paired_vectors", vectors),
            ("development", info),
        ):
            with open("results/" + name + ".json", "x") as f:
                json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        print(call.object_id)
    else:
        raise ValueError(job)
