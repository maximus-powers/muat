"""Read paired follow-ups from one committed tree, without running any study."""

import json
import subprocess
from hashlib import sha256
from math import isclose
from pathlib import Path
from typing import Any

from .scorecard import A1, B1, INPUTS

Record = dict[str, Any]
BASELINE = "tooling/prescale_readiness/wave0_retrospective_scorecard.json"
DECODING = "03_weight_decoding/C_controlled_small_experiments"
EDITING = "04_weight_editing/C_controlled_small_experiments"
PROBES = B1.rsplit("/", 2)[0]
JOINT = f"{PROBES}/probe_multichannel_joint_v2"
RELATIVE = f"{PROBES}/probe_relative_normalization_v3"
SCALE_NLL = "ScaleNormalizedNLLOnly-OpenRidge"
MASK = "MaskOnly-AvailabilityControl"
TARGET_NAMES = {
    "T1_accuracy_8d": "T1 accuracy",
    "T2_relative_domain_nll_8d": "T2 relative NLL",
    "T3_item_contrasts_768d": "T3 choice contrasts",
    "uncentered_domain_nll_8d": "B1 uncentered NLL",
    "open_relative": "Open relative NLL",
    "open_domain": "Open uncentered NLL",
    "open_items": "Open item NLL",
}
V4_DIGESTS = {
    "part1": "e815c98d7a4311f8ed3e4f028d8e33fc900358e28a1da57f4ca66248bf3bee15",
    "compositional": "135e13ef8fac8e81a61e6791bc55d4d98adc9f96055bd4c220d030d691fd0b1e",
}
POS = "Pos0-BaseTop32"
SIX = "MultiToken-6Step-TrainSupport"
RIDGE = "HybridTrunk-ClosedFormProbeRidge"
SKIP = "ReZero-SkipAugmented"
STRICT = "ReZero-StrictUnseenSkip"


class Receipts:
    """Pin the tree once so concurrent commits cannot mix input revisions."""

    def __init__(self, root: Path):
        self.root = root
        self.revision = self._git("rev-parse", "--verify", "HEAD").decode().strip()
        self.inputs: dict[str, str] = {}

    def _git(self, *args: str) -> bytes:
        try:
            return subprocess.check_output(
                ["git", *args], cwd=self.root, stderr=subprocess.PIPE
            )
        except subprocess.CalledProcessError as exc:
            raise ValueError(exc.stderr.decode().strip()) from exc

    def read(self, path: str, expected: str | None = None) -> Record:
        raw = self._git("cat-file", "blob", f"{self.revision}:{path}")
        digest = sha256(raw).hexdigest()
        if expected is not None and digest != expected:
            raise ValueError(f"Input digest mismatch for {path}")
        data = json.loads(raw)
        if not isinstance(data, dict) or not data:
            raise ValueError(f"Expected a nonempty JSON object in {path}")
        self.inputs[path] = digest
        return data


def cifar100(source: Receipts, baseline: Record) -> Record:
    original = source.read(A1, baseline["inputs"][A1])
    data = source.read(A1.replace("from_scratch_bakeoff", "from_scratch_hillclimb_v2"))
    (check,) = (r for r in baseline["checks"] if r["study"] == "A1")
    selected = check["selected"]
    result = {"baseline_status": check["status"], "baseline_method": selected}
    for split in ("split1", "residual_unseen"):
        rows = {}
        for label, name in (
            ("sane", selected),
            ("origin", "Origin-ZeroBase"),
            ("ridge", RIDGE),
            ("strict", STRICT),
            ("augmented", SKIP),
        ):
            if label in ("sane", "origin"):
                metrics = original["methods"][name]["metrics"][split]
                if metrics != data["wave0"][name]["metrics"][split]:
                    raise ValueError(f"Changed baseline for {name} on {split}")
            else:
                metrics = data["methods"][name][split]["means"]
            rows[label] = {k: metrics[k] for k in ("kl", "student_accuracy")}
        result[split] = rows
    comparisons = data["paired"][SKIP]
    (result["split1_paired"],) = (
        value
        for name, value in comparisons.items()
        if name.startswith("split1.task_kl.minus.") and name.endswith("-" + selected)
    )
    result["augmented_minus_strict"] = comparisons[
        f"residual_unseen.task_kl.minus.{STRICT}"
    ]
    unseen = result["residual_unseen"]
    if (check["selected_kl"], check["zero_kl"], check["split1_kl"]) != (
        unseen["sane"]["kl"],
        unseen["origin"]["kl"],
        result["split1"]["sane"]["kl"],
    ):
        raise ValueError("Baseline KL differs from the retrospective report")
    result["status"] = (
        "PASS" if unseen["augmented"]["kl"] < check["zero_kl"] else "BLOCK"
    )
    return result


def refinement(source: Receipts, panel: str, prior: Record) -> Record:
    """Compare the frozen cap-one probe KL refinement to both linear and Base."""
    data = source.read(
        f"{DECODING}/transformer_lora_secant_kl_v4/results/{panel}_v4_results.json",
        V4_DIGESTS[panel],
    )
    scores = data["summary"]
    linear = "OwnProbe/FiniteSecant/1.0/Linear"
    refined = "OwnProbe/FiniteSecant/1.0/Top4Refined"
    if scores["Base"] != prior["Base"] or scores[linear] != prior[f"{SIX}/MassCap1"]:
        raise ValueError(f"Adapter reference changed on {panel}")
    changes = {
        name: unit[refined]["byte_nll"] - unit[linear]["byte_nll"]
        for name, unit in data["units"].items()
    }
    total = sum(changes.values())
    if len(changes) != 4 or not isclose(total / 4, data["primary_byte_nll"]):
        raise ValueError(f"Inconsistent unit contrast on {panel}")
    result = {
        "refined": scores[refined],
        "refined_minus_linear": data["primary_byte_nll"],
        "unit_differences": changes,
        "improved_units": sum(x < 0 for x in changes.values()),
        "byte_nll_status": "PASS"
        if scores[refined]["byte_nll"] < scores["Base"]["byte_nll"]
        else "BLOCK",
        "exact_status": "HOLD" if scores[refined]["exact_accuracy"] == 0 else "REVIEW",
    }
    if panel == "compositional":
        result["gain_share_s1_s5"] = changes["S1+S5"] / total
    return result


def lora(source: Receipts) -> Record:
    study = f"{DECODING}/transformer_lora_conic_multitoken_v3"
    geometry = source.read(f"{study}/probe_separation_lmin.json")
    original = source.read(f"{DECODING}/transformer_lora_synthesis/study_summary.json")
    panels = {}
    for panel, name in (("part1", "disjoint"), ("compositional", "compositional")):
        data = source.read(f"{study}/{panel}_v3_results.json")
        prior = source.read(
            f"{DECODING}/transformer_lora_hillclimb_v2/{panel}_results.json",
            data["v2_results_sha256"],
        )
        scores = data["scores"]
        row = {
            "base": scores["Base"],
            "v4": refinement(source, panel, scores),
            "v2_softmax": prior["methods"]["UnconstrainedSoftmax-16Op"],
            "v2_zero_gate": prior["methods"]["OldBank+ZeroGate"],
            "fits": len(data["rows"]),
            "abstentions": sum(
                r["arms"][f"{SIX}/MassCap1"]["abstained"] for r in data["rows"].values()
            ),
        }
        for label, arm in (("pos0", POS), ("six_step", SIX)):
            bound = geometry[panel]["rows"][arm]["16"]["operator_frobenius"]
            row[label] = {**scores[f"{arm}/MassCap1"], "l_min": bound["l_min"]}
        row["six_minus_base"] = data["contrasts"][f"{SIX}/MassCap1 minus Base"][
            "byte_nll"
        ]
        row["six_minus_pos0"] = data["contrasts"]["row_at_unit"]["byte_nll"]
        six = row["six_step"]
        row["byte_nll_status"] = (
            "PASS" if six["byte_nll"] < row["base"]["byte_nll"] else "BLOCK"
        )
        row["exact_status"] = "BLOCK" if six["exact_accuracy"] == 0 else "HOLD"
        if panel == "part1":
            if prior["historical_0.5.0"] != original["methods"]:
                raise ValueError(
                    "Original adapter scores differ from the paired reference"
                )
            row["original_bank"] = original["methods"][
                "SVDCanonical-OperatorBasis-LoRA"
            ]
            contrasts = data["units"]["unit_conversion"]["contrasts"]
            row["unit_conversion"] = {
                "row_at_unit": contrasts["row_at_unit"]["byte_nll"],
                "six_minus_base": contrasts[f"{SIX}/MassCap1 minus Base"]["byte_nll"],
            }
        panels[name] = row
    return panels


def _edit_stage(data: Record, arm: str, size: int) -> Record:
    (row,) = (r for r in data["edits"] if r["arm"] == arm and r["size"] == size)
    summary = row["summary"] if "summary" in row else row["paired"]["Origin-Unedited"]
    return {
        "anchor_ppl": summary["anchor_ppl"]["estimate"],
        "strict_loeo": sum(row["items"]["causal"]),
        # Each subject contributes two attempts. The stored value is their mean.
        "paraphrase_flips": int(2 * sum(row["items"]["paraphrase"])),
    }


def editing(source: Receipts) -> Record:
    summary = source.read(
        f"{EDITING}/causal_subject_routing_v3/results/eval_4c_summary.json",
        "5deac80aed7790f4c1448eda9473f121badb44f982addf68a450c44276b386df",
    )
    verbs = source.read(
        f"{EDITING}/relation_frame_paraphrase_v4/results/eval_4d_summary.json",
        "827c8e36943176075b9aad3b22412f5843b83e7b4bf9abba160753bcbf3f494c",
    )
    size = summary["lead_comparison"]["size"]
    models = {}
    for repo, batches in summary["models"].items():
        model = repo.split("/")[-1]
        old = source.read(f"{EDITING}/multiblock_editing_and_merging/{model}.json")
        bounded = source.read(
            f"{EDITING}/multiblock_collateral_hillclimb_v2/{model}.json"
        )
        batch = batches[str(size)]
        early = batch["arms"]["early_opt"]
        combined = _edit_stage(bounded, "Combined-PrefixTikhonovCap", size)
        if any(batch["arms"]["combined_050"][k] != v for k, v in combined.items()):
            raise ValueError(f"Inconsistent paired editing reference for {model}")
        test = verbs["models"][repo][str(size)]
        prefix = test["arms"]["PrefixOnly-1Frame"]
        if not (
            test["primary"]
            and test["prefix_matches_4c_early_opt"]
            and prefix["strict_loeo_flips"] == early["strict_loeo"]
            and prefix["paraphrase_flips"] == early["paraphrase_flips"]
        ):
            raise ValueError(f"Changed routing control for {model}")
        diverse = test["arms"]["SuffixDiverse-6Frame"]
        stages = {
            "SingleBlock": _edit_stage(old, "SingleBlock-MidLayer", size),
            "0.4.0": _edit_stage(old, "Theorem6-SequentialMultiBlock", size),
            "0.5.0": combined,
            summary["study_version"]: {k: early[k] for k in combined},
            verbs["study_version"]: {
                "anchor_ppl": diverse["anchor_ppl"],
                "strict_loeo": diverse["strict_loeo_flips"],
                "paraphrase_flips": diverse["paraphrase_flips"],
            },
        }
        models[model] = {
            "verb_difference": test["diverse_minus_prefix"]["paraphrase"],
            "edits": size,
            "paraphrases": size * 2,
            "base_anchor_ppl": batch["base_anchor_ppl"],
            "stages": stages,
            "both_paraphrases": early["both"],
            "route_difference": batch["contrasts"]["route_bounded"]["paraphrase"],
            "transfer_status": "HOLD",
        }
    return models


def lockbox(source: Receipts) -> Record:
    data = source.read(
        f"{JOINT}/joint_results.json",
        "8871e7a387cb3238155606dedd851bc69ba055dab67a6411d7063139b4282035",
    )
    start = source.read(
        f"{JOINT}/joint_unseal_start_receipt.json", data["start_sha256"]
    )
    claim = source.read(f"{JOINT}/joint_score_claim.json")
    if claim["start_sha256"] != data["start_sha256"]:
        raise ValueError("Reserved evaluation claim differs from start")
    frozen = source.read(
        f"{JOINT}/dev_2b_freeze_manifest.json", start["inputs"]["dev_2b_sha256"]
    )
    cohorts = {}
    for cohort, group in data["cohorts"].items():
        scope = group["open_support"]["verified_primary"]
        targets = {}
        for name, arms in group["targets"].items():
            choice = frozen["cohorts"][cohort]["targets"][name]
            if arms["wave2b"]["arm"] != choice["winner"]:
                raise ValueError(f"Changed frozen choice for {cohort} {name}")
            targets[name] = {
                label: {
                    "arm": row["arm"],
                    "r2": row["pooled"]["r2"],
                    "macro_r2": row["macro_family"]["r2"],
                    "rep_r2": row["permutation"]["r2"],
                    "p": row["permutation"]["p"],
                }
                for label, row in arms.items()
            }
        cohorts[cohort] = {
            "b1": {
                "rows": len(group["reserved_indices"]),
                "parents": len(group["representatives"]),
                "families": len(frozen["protocol"]["lockbox"]),
            },
            "open": {
                "rows": scope["N_eligible"],
                "parents": scope["N_parents_eligible"],
                "families": scope["N_families_eligible"],
            },
            "targets": targets,
        }
    return {"status": "scored", "cohorts": cohorts}


def post_lockbox_2c(source: Receipts) -> Record:
    """Keep the exploratory relative-profile diagnostic separate from 2B."""
    start = source.read(
        f"{RELATIVE}/unseal_2c_start_receipt.json",
        "953e644e5aa51c5ddd84e698d4d650a7d1edc8ec52dd7249323efcf56fa62568",
    )
    result = source.read(
        f"{RELATIVE}/reserved_results.json",
        "31358bdefc8f87e68e7950d7a9514270d641a9b9166f5108ebe2052d4ac044fe",
    )
    if start["manifest_sha256"] != result["manifest_sha256"]:
        raise ValueError("2C start and results name different freezes")
    frozen = source.read(
        f"{RELATIVE}/dev_2c_freeze_manifest.json", result["manifest_sha256"]
    )
    joint = source.read(
        f"{JOINT}/joint_results.json", frozen["input_sha256"]["joint_results.json"]
    )
    cohorts = {}
    for key, group in result["cohorts"].items():
        dev = frozen["cohorts"][key]
        support = joint["cohorts"][key]["open_support"]["verified_primary"]
        if not (
            dev["winner"] == SCALE_NLL
            and dev["lead"] == group["lead"]
            and group["indices"]
            == frozen["splits"][key]["reserved"]
            == support["allowed_indices"]
        ):
            raise ValueError(f"Changed 2C selection or reserved rows for {key}")
        row = group["ladder"][SCALE_NLL]
        cohorts[key] = {
            "rows": row["n_rows"],
            "families": row["total_family_count"],
            "development_r2": dev["ladder"][SCALE_NLL]["r2"],
            "r2": row["r2"],
            "macro_r2": row["macro_r2"],
            "raw_nll_r2": group["ladder"]["RawNLLOnly-OpenRidge"]["r2"],
        }
    return {
        "status": "scored",
        "scope": result["scope"],
        "target": "open_relative",
        "arm": SCALE_NLL,
        "cohorts": cohorts,
    }


def fingerprinting(source: Receipts, baseline: Record) -> Record:
    dev = source.read(
        f"{PROBES}/probe_hillclimb_v2/dev_2a_freeze_manifest.json",
        "62a307f2208daa80c77170101b6650a362019f810e3df0c3399e759ae596c6ce",
    )
    if dev["protocol"]["summary_sha256"] != baseline["inputs"][B1]:
        raise ValueError("Probe development and baseline inputs differ")
    rows = {}
    for name, cohort in dev["cohorts"].items():
        row = {"split_half": cohort["accuracy"]["split_half_overall"]}
        for label, target in (
            ("t1", "T1_accuracy_8d"),
            ("t3", "T3_item_contrasts_768d"),
        ):
            row[label + "_r2"] = cohort["targets"][target]["nested"]["r2"]
            row[label + "_p"] = cohort["permutations"][target]["nested"]["p"]
        rows[name] = row
    return {
        "families": len(dev["protocol"]["development"]),
        "reserved": len(dev["protocol"]["lockbox"]),
        "baseline": [r for r in baseline["checks"] if r["study"] == "B1"],
        "development": rows,
        "lockbox": lockbox(source),
        "post_lockbox_2c": post_lockbox_2c(source),
    }


def build(root: Path) -> Record:
    source = Receipts(root)
    baseline = source.read(BASELINE)
    if baseline["inputs"] != INPUTS:
        raise ValueError("Baseline study digests differ from the sealed references")
    return {
        "cifar100": cifar100(source, baseline),
        "lora": lora(source),
        "editing": editing(source),
        "fingerprinting": fingerprinting(source, baseline),
        "inputs": source.inputs,
    }


def markdown(card: Record) -> str:
    """Keep retrospective comparisons separate from reserved-family results."""
    c = card["cifar100"]
    paired, control = c["split1_paired"], c["augmented_minus_strict"]
    pairs = card["lora"]["compositional"]["v4"]
    probes = card["fingerprinting"]
    diagnostic = probes["post_lockbox_2c"]
    full = diagnostic["cohorts"]["full"]
    dedup = diagnostic["cohorts"]["parent_deduplicated"]
    lines = [
        "# Pre-scale readiness after the paired follow-ups",
        "",
        "| Check | Decision | Evidence on the evaluated panels |",
        "| --- | --- | --- |",
        f"| B1 four-choice accuracy | {probes['baseline'][0]['status']} | No reserved arm beat the development mean in either cohort. |",
        "| Continuous profiles | Mixed | Raw ridge predicted T3 contrasts. Open observations predicted text loss levels. The pre-registered 2B combined ridge missed relative text loss. |",
        f"| Relative byte-NLL (2C) | Exploratory | Post-lockbox normalized ridge scored {full['r2']:.4f} full and {dedup['r2']:.4f} parent-deduplicated on the same four families. |",
        f"| CIFAR-100 residual layout | {c['status']} | Probe ridge and both skip variants beat zero weights on Split 2. |",
        f"| Compositional byte NLL | {pairs['byte_nll_status']} | Probe KL refinement beat Base on average. Only two pairs improved over linear. |",
        f"| Exact compositional answers | {pairs['exact_status']} | {pairs['refined']['exact_accuracy']:.0%} whole-answer accuracy. |",
        "| Paraphrase transfer | HOLD | Five verb substitutions reduced flips on both models despite strong exact-prompt attribution in 4C. |",
        "",
        "## CIFAR-100 decoding",
        "",
        (
            f"**Split 2 calibration changed from {c['baseline_status']} to {c['status']}.** "
            "The validation-selected decoder must beat zero weights on unseen residual tasks. "
            "The follow-up reused the original tasks."
        ),
        "",
        "| Method | Split 1 KL | Accuracy | Split 2 KL | Accuracy |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, name in (
        ("sane", c["baseline_method"]),
        ("origin", "Origin-ZeroBase"),
        ("ridge", RIDGE),
        ("strict", STRICT),
        ("augmented", SKIP),
    ):
        first, second = c["split1"][key], c["residual_unseen"][key]
        lines.append(
            f"| {name} | {first['kl']:.5f} | {first['student_accuracy']:.2%} | "
            f"{second['kl']:.5f} | {second['student_accuracy']:.2%} |"
        )
    low, high = control["bootstrap_95"]
    d = card["lora"]["disjoint"]
    lines += [
        "",
        (
            f"On Split 1, the paired change from SANE to SkipAugmented was "
            f"{paired['mean_difference']:+.5f} KL (two-sided p = {paired['two_sided_p']}). "
            "Probe ridge alone beat zero weights on Split 2. Augmented minus strict "
            f"was {control['mean_difference']:+.5f} KL (95% interval {low:+.5f} to {high:+.5f}). "
            "These comparisons do not isolate a gain from skip augmentation over probe ridge."
        ),
        "",
        "## Pythia-70M adapter decoding",
        "",
        (
            f"The original 0.5.0 operator bank scored {d['original_bank']['byte_nll']:.5f} "
            f"disjoint byte NLL. With separate CPU fits, the v2 forced mixture scored "
            f"{d['v2_softmax']['byte_nll']:.5f} and its zero gate scored "
            f"{d['v2_zero_gate']['byte_nll']:.5f}. The fits and training loss changed together."
        ),
        "",
        (
            "At cap 1 in 0.5.2, the byte NLL check compares six steps with Base. "
            "Exact answers require all tokens to match. Zero exact answers block that check."
        ),
        "",
        (
            "| Panel | Operator L_min, Pos0 to six steps | Base NLL | Pos0 NLL | Six-step NLL | "
            "NLL check | Six-step token accuracy | Exact answers |"
        ),
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |",
    ]
    for panel, row in card["lora"].items():
        pos, six = row["pos0"], row["six_step"]
        lines.append(
            f"| {panel.capitalize()} | {pos['l_min']:.5f} to {six['l_min']:.5f} | "
            f"{row['base']['byte_nll']:.5f} | {pos['byte_nll']:.5f} | "
            f"{six['byte_nll']:.5f} | {row['byte_nll_status']} | "
            f"{six['token_accuracy']:.2%} | {six['exact_accuracy']:.0%} {row['exact_status']} |"
        )
    lines += [
        "",
        (
            f"Six steps abstained on {d['abstentions']}/{d['fits']} disjoint fits. "
            f"Mean byte NLL changed by {d['six_minus_base']:+.5f} against Base and "
            f"{d['six_minus_pos0']:+.5f} against Pos0. "
            "Unit conversion supplied the entire gain over Base, yet six-step loss there was "
            f"{d['unit_conversion']['row_at_unit']:.5f} higher than Pos0. "
            "Horizon and token support changed together, and the disjoint penalty changed. "
            "Proposition 1 gives a finite lower bound on the 16 training adapters. "
            "Its decrease does not establish recovery on new tasks."
        ),
        "",
        "### Probe KL refinement (3B-v4)",
        "",
        (
            "OwnProbe at cap 1 adjusts the finite-secant weights to reduce six-step probe KL. "
            "The NLL check compares the refined adapter with Base. The frozen refinement "
            "contrast compares it with the linear fit on the same four units."
        ),
        "",
        "| Panel | Base NLL | Linear NLL | Refined NLL | Change vs linear | NLL vs Base | Token accuracy | Exact answers |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |",
    ]
    for panel, row in card["lora"].items():
        v4 = row["v4"]
        refined = v4["refined"]
        lines.append(
            f"| {panel.capitalize()} | {row['base']['byte_nll']:.6f} | {row['six_step']['byte_nll']:.6f} | "
            f"{refined['byte_nll']:.6f} | {v4['refined_minus_linear']:+.6f} | {v4['byte_nll_status']} | "
            f"{refined['token_accuracy']:.2%} | {refined['exact_accuracy']:.0%} {v4['exact_status']} |"
        )
    lines += [
        "",
        (
            f"Refinement lowered answer loss on {pairs['improved_units']}/4 skill pairs and raised it on the others. "
            f"S1+S5 supplied {pairs['gain_share_s1_s5']:.1%} of the net gain over linear. "
            "Disjoint answer loss rose despite better probe fit. Both panels reuse earlier tasks."
        ),
        "",
        "## Editing at 32 edits",
        "",
        (
            "Anchor perplexity returned near Base with bounded writes. Strict leave-one-edit-out "
            "(LOEO) counts exact-prompt flips lost on refitting without that edit. "
            "Paraphrase flips count new hits on two held-out phrasings per subject."
        ),
        "",
        "| Model | Stage | Base perplexity | Anchor perplexity | Strict LOEO | Paraphrase flips |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for model, study in card["editing"].items():
        model = "Pythia-70M" if model == "pythia-70m" else model
        for stage, r in study["stages"].items():
            lines.append(
                f"| {model} | {stage} | {study['base_anchor_ppl']:.2f} | "
                f"{r['anchor_ppl']:.2f} | {r['strict_loeo']}/{study['edits']} | "
                f"{r['paraphrase_flips']}/{study['paraphrases']} |"
            )
    lines += [
        "",
        (
            "**HOLD for relation-invariant transfer below 150M parameters.** "
            "With 0.5.1 EarlyMidRoute, neither model got both paraphrases right for any subject. "
            "The routing comparison reused the 0.5.0 subjects."
        ),
        "",
        (
            "In 4D (0.5.2), replacing five post-subject verbs together reduced paraphrase flips "
            "on both models relative to the replayed 4C (0.5.1) control. The result contradicts "
            "the predicted gain for these substitutions. The split was reused and some evaluation "
            "names were visible in source before fitting."
        ),
        "",
        "| Model | Change in flips (percentage points) | Paired 95% interval |",
        "| --- | ---: | ---: |",
    ]
    for model, study in card["editing"].items():
        diff = study["verb_difference"]
        lo, hi = diff["ci95"]
        lines.append(
            f"| {model} | {diff['estimate'] * 100:+.4f} | {lo * 100:+.4f} to {hi * 100:+.4f} |"
        )
    lines += [
        "",
        "## Behavioral fingerprinting",
        "",
        (
            f"B1 used {probes['baseline'][0]['probes']} probes. The paired development analysis used {probes['families']} families. "
            "T1 measures four-choice accuracy. T3 uses continuous contrasts on 256 items. "
            "Development R² uses nested leave-one-family-out predictions. Permutation p values "
            "use parent representatives."
        ),
        "",
        "| Cohort | B1 R² | B1 gate | T1 split-half r | T1 R² | T3 R² | T3 p |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for cohort in probes["baseline"]:
        key = cohort["cohort"]
        dev = probes["development"][key]
        lines.append(
            f"| {key.replace('_', ' ')} | {cohort['r2']:.5f} | {cohort['status']} | "
            f"{dev['split_half']:.3f} | {dev['t1_r2']:.4f} | "
            f"{dev['t3_r2']:.4f} | {dev['t3_p']:.3f} |"
        )
    held = probes["lockbox"]
    lines += [
        "",
        f"### Paired follow-up on {probes['reserved']} reserved families",
        "",
        (
            "B1 previously evaluated all 16 families. Each arm uses its fixed development fit. "
            "Columns show pooled R². The last two columns use the selected 2B arm on one row per parent. "
            "The 1,000 permutations test target assignment within size strata conditional on fixed development fits. "
            "They do not compare arms."
        ),
    ]
    for key, group in held["cohorts"].items():
        b1, opened = group["b1"], group["open"]
        lines += [
            "",
            f"#### {key.replace('_', ' ').capitalize()}",
            "",
            (
                f"B1 includes {b1['rows']} rows from {b1['parents']} parents and {b1['families']} families. "
                f"Open text includes {opened['rows']} eligible rows from {opened['parents']} parents and {opened['families']} families."
            ),
            "",
            "| Target | Col 0 | 2A | Mask only | Selected 2B | 2B pooled | 2B rep. R² | 2B rep. p |",
            "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
        ]
        for target, title in TARGET_NAMES.items():
            arms = group["targets"][target]
            row = arms["wave2b"]
            lines.append(
                f"| {title} | {arms['col0']['r2']:.4f} | {arms['wave2a']['r2']:.4f} | "
                f"{arms[MASK]['r2']:.4f} | {row['arm']} | {row['r2']:.4f} | "
                f"{row['rep_r2']:.4f} | {row['p']:.4f} |"
            )
    lines += [
        "",
        (
            "No arm beat the development mean for T1. Raw ridge retained strong T3 prediction. "
            "The open channel predicted uncentered domain and individual text byte NLL. "
            "The combined arm failed to beat the mean on relative open NLL in either cohort. "
            "The predictor and penalty changed between domain fits, so this comparison cannot isolate centering. "
            "The 32 open items measure byte loss, while T3 measures choice contrasts."
        ),
    ]
    lines += [
        "",
        "### Relative domain byte-NLL on the same reserved families",
        "",
        (
            f"2C selected `{diagnostic['arm']}` on development after observing the 2B results. "
            "This exploratory post-lockbox diagnostic provides no independent cohort confirmation. "
            "Each pooled R² uses the frozen development mean on identical eligible rows."
        ),
        "",
        "| Cohort | Rows | Pre-registered 2B combined R² | Post-lockbox 2C normalized R² | 2C raw NLL R² |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, row in diagnostic["cohorts"].items():
        original = held["cohorts"][key]["targets"]["open_relative"]["wave2b"]
        lines.append(
            f"| {key.replace('_', ' ')} | {row['rows']} | {original['r2']:.4f} | "
            f"{row['r2']:.4f} | {row['raw_nll_r2']:.4f} |"
        )
    lines += [
        "",
        "Raw NLL ridge scored higher after deduplication. The development choice stays fixed.",
        "",
        "## Provenance",
        "",
        (
            "The JSON companion lists SHA-256 hashes for all committed inputs. "
            "These retrospective checks leave the original study decisions unchanged."
        ),
    ]
    lines += [
        "",
        "Regenerate from the repository root after new results are committed.",
        "",
        "```sh",
        "python -m tooling.prescale_readiness build-post-hillclimb --output-dir tooling/prescale_readiness",
        "```",
    ]
    return "\n".join(lines) + "\n"
