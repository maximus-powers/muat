"""Development only. No reserved input is selected by this launcher."""

import json
from typing import Any

import modal

from runtime import ROOT, image
from snapshots import roster
from stage2_scorer.durability import VOL, app


@app.function(
    image=image(),
    gpu="L40S",
    volumes={"/vol": VOL},
    timeout=1500,
    cpu=4,
    memory=49152,
    max_containers=3,
    retries=0,
    serialized=True,
    include_source=False,
)
def validate(index: int) -> dict[str, Any]:
    from measure import evaluate

    VOL.reload()
    return evaluate(roster("development")[index], False)


if __name__ == "__main__":
    with modal.enable_output(), app.run():
        calls = [validate.spawn(i) for i in range(len(roster("development")))]
        models = []
        for i, call in enumerate(calls):
            row = call.get()
            row["call"] = call.object_id
            print(
                i,
                call.object_id,
                row["meter"]["features"],
                row["meter"]["median"],
                flush=True,
            )
            models.append(row)
        results = ROOT / "results"
        vectors = {
            "models": models,
            "teachers": json.loads((results / "validation_teachers.json").read_text()),
        }
        (results / "validation_paired_vectors.json").write_text(
            json.dumps(vectors, sort_keys=True, allow_nan=False, separators=(",", ":"))
            + "\n"
        )
