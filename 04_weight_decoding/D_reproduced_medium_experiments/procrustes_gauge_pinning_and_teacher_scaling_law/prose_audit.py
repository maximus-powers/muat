"""An external-to-grammar sanity check on every open teacher, never used for fitting."""

import json
from pathlib import Path

import modal

from workers import APP, IMAGE, VOLUME

PASSAGES = (
    "We reached the station with ten minutes to spare. A woman in a yellow coat was trying to fold a map in the wind.",
    "My landlord called on Friday to say the pipes were fixed, but by Saturday there was water under the kitchen sink again.",
    "The museum closes early in winter. Visitors who arrive after four can still walk through the courtyard and see the fountain.",
    "To keep the soil moist, lay a thin layer of straw between the rows. Leave enough room around each stem for air to circulate.",
    "When I moved into this apartment I could see the bay from my desk. Now the roof of the new school blocks most of the view.",
    "A bus will take the children home after the concert. Parents can also pick them up at the north entrance to the hall.",
    "I used the last of the milk to make pancakes. There was no butter in the fridge, so I put a little oil in the pan instead.",
    "Nobody knew why the lights went out. By the time the electrician arrived, the shops on both sides of the street had closed.",
)


@APP.function(
    image=IMAGE,
    volumes={"/vol": VOLUME},
    serialized=True,
    retries=0,
    cpu=6,
    memory=12288,
    timeout=1800,
)
def audit() -> list[float]:
    from concurrent.futures import ThreadPoolExecutor

    import torch

    from study import load_open
    from teachers import nll

    VOLUME.reload()
    x = torch.tensor([list(p.encode())[:96] for p in PASSAGES])
    values = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for first in range(0, 544, 16):
            w = torch.cat(
                list(pool.map(lambda i: load_open(i, i + 1), range(first, first + 16)))
            )
            values.extend(nll(w, x.expand(16, -1, -1)).mean((1, 2)).tolist())
    return values


if __name__ == "__main__":
    with modal.enable_output(), APP.run():
        call = audit.spawn()
        print(call.object_id, flush=True)
        rows = call.get()
        print(min(rows), sum(rows) / len(rows), max(rows))
        Path("results/prose_audit.json").write_text(
            json.dumps({"call": call.object_id, "nll": rows}, allow_nan=False) + "\n"
        )
