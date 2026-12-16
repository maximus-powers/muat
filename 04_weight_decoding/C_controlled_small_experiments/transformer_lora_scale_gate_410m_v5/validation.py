"""Compute the development diagnostics before freezing either synthesis arm."""

from statistics import mean

import skills
import torch
import transformers
from bridge import digest, hashes
from diagnostics import diagnostic
from observations import MULTI, POS
from secants import kl
from transformer import operators

from design import GRID, OUT, REF, VAL, write
from prefix_control import fit_prefix, signature
from probes_410m import Bank, grid, select


def validate(model, files, report, checks, factors, records, val):
    updates = [
        {k: v.to(model.device) for k, v in operators(pair).items()}
        for pair in factors.values()
    ]
    prompts = skills.probes()
    single, multi, payload = grid(model, prompts, updates[:16])
    print("Grid", digest(payload), flush=True)
    obs = {
        POS: [single.observe(delta=d) for d in updates],
        MULTI: [multi.observe(delta=d) for d in updates],
    }
    for r, z, x in zip(records.values(), obs[MULTI], obs[POS], strict=True):
        r["grouped_sha256"] = hashes({MULTI: z, POS: x})
    batches = [model.batches(rows) for rows in val.values()]
    profiles = [
        [model.evaluate(b, {"delta": d})["byte_nll"] for b in batches] for d in updates
    ]
    ops = {
        k: torch.stack([d[k].cpu() for d in updates]).double()
        for k in sorted(updates[0])
    }
    geometry = diagnostic(ops, profiles, obs)
    del ops
    print(
        "Separation",
        [(k, v["16"], v["20"]) for k, v in geometry["rows"].items()],
        flush=True,
    )
    bank = Bank(multi, updates[:16], obs[MULTI][:16])
    targets = obs[MULTI][16:]
    choices, history = select(bank, targets)
    print("Selected", choices, flush=True)
    signals = [signature(single, x) for x in obs[POS]]
    net, prefix_record = fit_prefix(single, signals, batches)
    rows = {}
    for i, (key, b, target) in enumerate(zip(val, batches, targets, strict=True)):
        j = (i + 1) % 4
        arms = bank.arms(target, targets[j], choices)

        def score(args, probe_kl=None, target=target, b=b):
            if probe_kl is None:
                probe_kl = kl(target, multi.observe(**args))
            return dict(**model.evaluate(b, args), probe_kl=probe_kl)

        table = {
            "Base": score({}, kl(target, multi.base)),
            "DirectTeacher": score({"delta": updates[16 + i]}, 0.0),
            "ConditionalPrefix": score(
                {"prefix": net(signals[16 + i]).to(model.device)}
            ),
        }
        for name, item in arms.items():
            args = {} if item["abstained"] else {"delta": bank.mix(item["weights"])}
            table[name] = score(args)
        rows[key] = {"donor": list(val)[j], "arms": arms, "scores": table}
    summary = {
        name: {
            k: mean(r["scores"][name][k] for r in rows.values())
            for k in ("probe_kl", "byte_nll", "token_accuracy", "exact_accuracy")
        }
        for name in table
    }
    print("Summary", summary, flush=True)
    artifacts = {
        "dev_5b_parity_checks": checks,
        "dev_5b_grid": payload,
        "dev_5b_separation": geometry,
        "dev_5b_validation": {"rows": rows, "history": history},
    }
    for name, content in artifacts.items():
        write(OUT / (name + ".json"), content)
    write(
        OUT / "dev_5b_inputs.json",
        {
            "files": files,
            "tokenizer": report,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "model_parameters": sum(p.numel() for p in model.model.parameters()),
            "lora_parameters": next(iter(records.values()))["parameters"],
            "order": list(records),
            "development": records,
            "validation_sha256": {k: digest(v) for k, v in val.items()},
            "probe_sha256": digest(prompts),
            "support_sha256": {k: digest(v) for k, v in payload.items()},
            "choices": choices,
            "reference_match": {k: choices[REF + k] == choices[VAL + k] for k in GRID},
            "prefix": prefix_record,
            "summary": summary,
            "held_out_teachers_opened": False,
            "held_out_answers_opened": False,
        },
    )
