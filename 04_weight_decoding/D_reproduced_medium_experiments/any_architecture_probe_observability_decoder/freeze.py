"""Bind the open measurements and sources without contacting the sealed scorer."""

from typing import Any

from corpus import OPEN, development
from inference import summarize
from runtime import PACKAGES
from score_frozen import (
    CLAIM,
    RESULTS,
    ROOT,
    SCORER,
    checksums,
    digest,
    encode,
    inventory,
    read,
    sources,
    verify,
)


def report(s: dict[str, Any]) -> str:
    a, b, c, d = (s["gate" + str(i)] for i in range(1, 5))
    lines = [
        "# Open validation",
        "",
        "Each task uses one of 16 independent user and foreign donor pairs. Only the eight disjoint same-domain pairs enter the distance contrast. Lower KL and NLL are better. Bounds use 10,000 paired bootstrap draws at one-sided alpha 0.0025. Confirmation remains sealed.",
        "",
        "| Gate | All conditions met |",
        "|---|---|",
    ]
    for i, gate in enumerate((a, b, c, d), 1):
        lines.append(f"| {i} | {gate['pass']} |")
    lines += [
        "",
        "## Canonical coordinates",
        "",
        f"Mean raw distance {a['raw']:.6f} and canonical distance {a['canonical']:.6f}. Upper bound on the change {a['contrast']['upper']:.6f}.",
        "",
        "| Maximum | Value |",
        "|---|---:|",
    ]
    for name, value in a["maxima"].items():
        lines.append(f"| {name} | {value:.8g} |")
    lines += [
        "",
        "## Scarce output",
        "",
        "| Method | Forward KL | Pooled minus method | Upper bound |",
        "|---|---:|---:|---:|",
    ]
    for name, v in b["kl"].items():
        item = b["contrasts"].get(name)
        delta = f"{item['mean']:.6f} | {item['upper']:.6f}" if item else "- | -"
        lines.append(f"| {name} | {v:.6f} | {delta} |")
    lines += [
        "",
        "## Unseen output",
        "",
        "| Method | Forward KL | Difference upper bound | Correct / 16 | Exact p | Paired p | Prose nats/byte | Valid rollouts / 16 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in c["arms"].items():
        upper = f"{r['contrast']['upper']:.6f}" if "contrast" in r else "-"
        paired = f"{r['paired_p']:.6g}" if "paired_p" in r else "-"
        lines.append(
            f"| {name} | {r['kl']:.6f} | {upper} | {r['hits']} | {r['p']:.6g} | {paired} | {r['prose']:.6f} | {r['rollouts']} |"
        )
    lines += [
        "",
        f"Donors averaged {s['donor_prose']:.6f} nats per byte. The upper bound for the pooled prose NLL ratio was {1 + c['prose']['upper']:.6f}. Each row of the full student-by-donor KL matrices is under transfer in [the paired vectors](validation_paired_vectors.json). The [summary](validation_summary.json) gives all assignment permutations.",
        "",
        "## Native editing",
        "",
        f"Zero-edit identity held across both precisions = {d['identity']}. Donor task accuracy averaged {s['donor_accuracy']:.4f}.",
        "",
        "| Method | Donor KL | Donor task accuracy | Original task NLL | Prose nats/byte |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, r in d["arms"].items():
        lines.append(
            f"| {name} | {r['donor']:.6f} | {r['accuracy']:.6f} | {r['original']:.6f} | {r['prose']:.6f} |"
        )
    lines += [
        "",
        "Retention entries are NLL ratios minus one. The accuracy comparison subtracts aligned accuracy from user accuracy.",
        "",
        "| Contrast | Mean | Upper bound | Limit |",
        "|---|---:|---:|---:|",
    ]
    for name, r in d["contrasts"].items():
        lines.append(f"| {name} | {r['mean']:.6f} | {r['upper']:.6f} | {r['limit']} |")
    lines += [
        "",
        "## Open ablations",
        "",
        "The first two rows use 1,648 updates. Refinement adds 1,648 updates to the same-shape generator. All rows use identical panels and polish. Changes are exploratory and combine training budget, parameterization and objectives.",
        "",
        "| Method | Scarce KL | Unseen KL | Matches | Exact p | Prose | Valid rollouts | Edited donor KL | Original NLL | Retained prose |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in s["ablations"].items():
        lines.append(
            f"| {name} | {r['scarce']:.6f} | {r['unseen']:.6f} | {r['hits']} | {r['p']:.6g} | {r['prose']:.6f} | {r['rollouts']} | {r['edit']:.6f} | {r['original']:.6f} | {r['retained_prose']:.6f} |"
        )
    lines += [
        "",
        "## Fingerprint intervention",
        "",
        "Only the conditioning fingerprint changes. The target distribution, architecture, test prompts and polish responses stay fixed. These diagnostics are exploratory.",
        "",
        "| Structure and polish | Matched KL | Shuffled KL | Difference | Upper bound |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, r in s["intervention"].items():
        lines.append(
            f"| {name} | {r['matched']:.6f} | {r['shuffled']:.6f} | {r['mean']:.6f} | {r['upper']:.6f} |"
        )
    return "\n".join(lines) + "\n"


def freeze() -> None:
    vectors = read(RESULTS / "validation_paired_vectors.json")
    info = read(RESULTS / "development.json")
    pop = development()
    trained = read(RESULTS / "training.json")
    for arm in ("native", "pooled", "raw"):
        subjects = pop["native"] if arm == "native" else pop["pool"] + pop["native"]
        if trained[arm]["seeds"] != [s.seed for s in subjects]:
            raise ValueError("Training split")
    expected = {f"teachers/{s.seed}.pt" for group in pop.values() for s in group} | {
        "pooled.pt",
        "raw.pt",
        "native.pt",
        "cross.pt",
        "scarce.pt",
        "unmatched.pt",
        "weights.pt",
    }
    if (
        set(info["checkpoints"]) != expected
        or vectors["shape"] != list(OPEN)
        or vectors["role"] != 10
    ):
        raise ValueError("Invalid bank")
    if [(r["user"], r["donor"]) for r in vectors["subjects"]] != [
        (s.seed, b.seed) for s, b in zip(pop["users"], pop["foreign"], strict=True)
    ]:
        raise ValueError("Invalid validation partition")
    previous = read(RESULTS / "same_shape/development.json")
    if any(info["checkpoints"][k] != v for k, v in previous["checkpoints"].items()):
        raise ValueError("Prior checkpoint drift")
    for name in ("cross", "unmatched", "scarce", "weights"):
        record = read(RESULTS / (name + ".json"))
        fit = pop["native"] if name == "scarce" else pop["pool"] + pop["native"]
        allowed = {s.seed: s for s in fit}
        if list(allowed) != record["seeds"] or record["updates"] != 1648:
            raise ValueError("Fit population drift")
        if name != "weights":
            if len(record["pairs"]) != 1648:
                raise ValueError("Fit pair count")
            for i, j in record["pairs"]:
                if (allowed[i].a == allowed[j].a) != (name == "scarce") or allowed[
                    i
                ].domain == allowed[j].domain:
                    raise ValueError("Fit pair drift")
    stats = summarize(vectors)
    (RESULTS / "validation_summary.json").write_text(encode(stats))
    (RESULTS / "validation_report.md").write_text(report(stats))
    manifest = RESULTS / "dev_freeze_manifest.json"
    info.update(
        {
            "subjects": pop,
            "validation_shape": OPEN,
            "volume": "muat-refinement-vol",
            "state": "/vol/refinement_state/" + CLAIM,
            "stage2": {"claims": 0, "locks": 0, "heldout_outputs": 0},
            "packages": inventory(None, PACKAGES),
            "files": {
                str(p.relative_to(ROOT)): digest(p) for p in sources() if p != manifest
            },
            "draws": 10000,
            "family": 20,
            "retries": 0,
        }
    )
    manifest.write_text(encode(info))
    sums = ROOT / "SHA256SUMS"
    sums.write_text(checksums(sources()))
    scorer = SCORER / "evaluate_heldout.py"
    binding = SCORER / "scorer_binding.json"
    binding.write_text(
        encode(
            {
                "freeze": digest(manifest),
                "scorer": digest(scorer),
                "checksums": digest(sums),
                "claim": CLAIM,
                "retries": 0,
            }
        )
    )
    (SCORER / "SHA256SUMS_STAGE2").write_text(checksums([binding, scorer, sums]))
    verify(digest(binding))


if __name__ == "__main__":
    freeze()
