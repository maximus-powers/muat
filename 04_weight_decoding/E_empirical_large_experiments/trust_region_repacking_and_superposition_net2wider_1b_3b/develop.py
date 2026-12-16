import sys
from typing import Any

import modal

from cloud import IMAGE, VOL
from storage import HERE, canonical

app = modal.App("muat-trust-region-development")


@app.function(
    image=IMAGE, volumes={"/vol": VOL}, serialized=True, timeout=3600, cpu=4, retries=0
)
def cache() -> dict[str, str]:
    from storage import ROOT, prepare

    if (ROOT / "fits").exists():
        raise FileExistsError("Existing state")
    info = prepare()
    VOL.commit()
    return info


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    serialized=True,
    timeout=10800,
    gpu="L40S",
    memory=65536,
    retries=0,
)
def validate() -> dict[str, Any]:
    from experiment import development
    from storage import ROOT

    if any(p.name != "consensus.pt" for p in (ROOT / "fits").iterdir()):
        raise FileExistsError("Existing fit")
    data = development()
    VOL.commit()
    return data


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    serialized=True,
    timeout=3600,
    gpu="L40S",
    memory=65536,
    retries=0,
)
def teachers() -> list[int]:
    from measure import consensus
    from storage import ROOT

    (ROOT / "fits").mkdir(exist_ok=False)
    bank = consensus()
    VOL.commit()
    return list(bank.shape)


if __name__ == "__main__":
    action = sys.argv[1]
    with modal.enable_output(), app.run(environment_name="main"):
        call = {"cache": cache, "validate": validate, "teachers": teachers}[
            action
        ].spawn()
        print(call.object_id, flush=True)
        results: Any = call.get()
        if action == "validate":
            for name, data in results.items():
                (HERE / "results" / f"{name}.json").write_text(canonical(data))
        else:
            print(len(results))
