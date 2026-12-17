"""Open numerical diagnostic, excluded from all gate decisions."""

import modal

from runtime import IMAGE, ROOT, VOL

app = modal.App("muat-observability-precision")


@app.function(
    image=IMAGE,
    volumes={"/vol": VOL},
    gpu="L40S",
    retries=0,
    serialized=True,
    timeout=900,
)
def diagnose() -> dict[str, object]:
    from audit import rollout
    from canonicalize import canonicalize, logits
    from corpus import development, gauge_probes, panel
    from fitting import load

    pop = development()
    probes = gauge_probes("cuda")
    x = panel(10, 192, "cuda")[0][:16]
    results: dict[str, object] = {}
    for s in pop["users"] + pop["foreign"]:
        w = load(s, "cuda")
        double = {k: v.double() for k, v in w.items()}
        canonical, _ = canonicalize(double, s.a, probes)
        rounded = {k: v.float() for k, v in canonical.items()}
        wide = {k: v.double() for k, v in rounded.items()}
        results[str(s.seed)] = {
            "fp32_execution": float(
                (logits(w, s.a, x) - logits(rounded, s.a, x)).abs().max()
            ),
            "fp64_execution": float(
                (logits(double, s.a, x) - logits(wide, s.a, x)).abs().max()
            ),
            "teacher_rollout": rollout(w, s.a),
        }
    return results


@app.local_entrypoint()
def main() -> None:
    from score_frozen import encode

    call = diagnose.spawn()
    data = call.get()
    with (ROOT / "results/precision.json").open("x") as f:
        f.write(encode({"call": call.object_id, "subjects": data}))
    print(call.object_id)
