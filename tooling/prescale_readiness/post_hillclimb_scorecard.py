"""Read paired follow-ups from one committed tree, without running any study."""

import json
import subprocess
from hashlib import sha256
from pathlib import Path
from typing import Any

from .scorecard import A1, B1, INPUTS

Record = dict[str, Any]
BASELINE = "tooling/prescale_readiness/wave0_retrospective_scorecard.json"
DECODING = "03_weight_decoding/C_controlled_small_experiments"
EDITING = "04_weight_editing/C_controlled_small_experiments"
PROBES = B1.rsplit("/", 2)[0]
JOINT = f"{PROBES}/probe_multichannel_joint_v2"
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

    def files(self, directory: str) -> list[str]:
        raw = self._git("ls-tree", "-r", "--name-only", self.revision, "--", directory)
        return raw.decode().splitlines()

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
        f"{EDITING}/causal_subject_routing_v3/results/eval_4c_summary.json"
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
        stages = {
            "SingleBlock": _edit_stage(old, "SingleBlock-MidLayer", size),
            "0.4.0": _edit_stage(old, "Theorem6-SequentialMultiBlock", size),
            "0.5.0": combined,
            summary["study_version"]: {k: early[k] for k in combined},
        }
        models[model] = {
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
    candidates = [
        p
        for p in source.files(JOINT)
        if Path(p).name in ("reserved_lockbox_results.json", "joint_results.json")
    ]
    if not candidates:
        return {"status": "pending_lockbox_unseal"}
    if len(candidates) != 1:
        raise ValueError("Ambiguous reserved-family receipts")
    data = source.read(candidates[0])
    cohorts = {}
    for cohort, group in data["cohorts"].items():
        targets = {}
        for name, arms in group["targets"].items():
            if arms.get("status") == "unavailable" or arms.get("available") is False:
                targets[name] = {"status": "unavailable"}
                if "reason" in arms:
                    targets[name]["reason"] = arms["reason"]
                continue
            selected = arms["wave2b"]
            metrics = {"arm": selected["arm"]}
            for key, section, reason in (
                ("r2", "pooled", "r2_reason"),
                ("p", "permutation", "p_value_reason"),
            ):
                metrics[key] = selected[section][key]
                if metrics[key] is None:
                    metrics[reason] = selected[section][reason]
            targets[name] = metrics
        if not targets:
            raise ValueError(f"Missing reserved targets for {cohort}")
        cohorts[cohort] = targets
    if not cohorts:
        raise ValueError("Empty reserved-family report")
    return {"status": "scored", "cohorts": cohorts}


def fingerprinting(source: Receipts, baseline: Record) -> Record:
    dev = source.read(f"{PROBES}/probe_hillclimb_v2/dev_2a_freeze_manifest.json")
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
    }


def followups(source: Receipts) -> list[str]:
    """Inventory later result files without inferring gates from a new schema."""
    paths = []
    for folder in (
        f"{DECODING}/transformer_lora_secant_kl_v4",
        f"{EDITING}/relation_frame_paraphrase_v4",
    ):
        for path in source.files(folder):
            file = Path(path)
            if file.suffix == ".json" and (
                "result" in file.stem
                or "summary" in file.stem
                or (file.parent.name == "results" and file.stem.startswith("eval_"))
            ):
                source.read(path)
                paths.append(path)
    return paths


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
        "followups": followups(source),
        "inputs": source.inputs,
    }


def markdown(card: Record) -> str:
    """Keep retrospective comparisons separate from reserved-family results."""
    c = card["cifar100"]
    paired, control = c["split1_paired"], c["augmented_minus_strict"]
    lines = [
        "# Pre-scale readiness after the paired follow-ups",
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
    probes = card["fingerprinting"]
    lines += [
        "",
        (
            "**HOLD for relation-invariant transfer below 150M parameters.** "
            "With 0.5.1 EarlyMidRoute, neither model got both paraphrases right for any subject. "
            "The routing comparison reused the 0.5.0 subjects."
        ),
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
        f"**Reserved families ({probes['reserved']})**  `{held['status']}`",
        "",
        (
            "B1 already evaluated these families. Development results cannot establish "
            "transfer on the reserved comparison."
        ),
    ]
    if held["status"] == "scored":
        lines += [
            "",
            "| Cohort | Target | Frozen multichannel arm | Pooled R² | Representative p |",
            "| --- | --- | --- | ---: | ---: |",
        ]
        for cohort, targets in held["cohorts"].items():
            for target, result in targets.items():
                if "status" in result:
                    reason = f" ({result['reason']})" if "reason" in result else ""
                    values = f"unavailable{reason} | . | ."
                else:
                    r2 = result.get("r2_reason") or f"{result['r2']:.4f}"
                    p = result.get("p_value_reason") or f"{result['p']:.4f}"
                    values = f"{result['arm']} | {r2} | {p}"
                lines.append(f"| {cohort} | {target} | {values} |")
    lines += [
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
    if card["followups"]:
        lines += ["", "Later receipts awaiting separate review", ""]
        lines.extend(f"- `{path}`" for path in card["followups"])
    return "\n".join(lines) + "\n"
