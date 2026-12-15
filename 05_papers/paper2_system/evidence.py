"""Derive the manuscript's tables from the archived study records."""

import argparse
import json
import re
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, permutations, product
from math import factorial, isclose
from pathlib import Path
from statistics import mean
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = {
    "03_weight_decoding/E_empirical_large_experiments/yoneda_decode/yoneda_decode_summary.json": "e4e189bc64a044e079b227085d25bd6d4f7066489b6ef63e6ea855b887e470fc",
    "spaces/atlas_xray/yoneda_atlas_summary.json": "fac2b664033eec7fb00c3fa37654e0c91ec076b2f6a74db473717651e1e6a8bf",
    "spaces/modality_transplant/yoneda_graft_summary.json": "cc69626519e54383e5f08700f7795fe8ff536ada275f8e2e95ac48573f06ece5",
    "spaces/surgical_editor/yoneda_edit_summary.json": "ee1680b7c10576a16eeefe67ff9fee11c1a35740c15c6f88bf6aa3ef119bb5bb",
}
N = 1000  # Ten CIFAR-100 classes with 100 test images each.


def verified_bytes(path: Path, digest: str) -> bytes:
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Study summary changed: {path}")
    return data


Study = dict[str, Any]
Macros = dict[str, str]


def read_summary(path: Path, digest: str) -> Study:
    study: Study = json.loads(verified_bytes(path, digest))
    return study


def correct(accuracy: float, n: int) -> int:
    """Recover counts, allowing for float32 aggregation noise."""
    count = round(n * accuracy)
    if not 0 <= count <= n or abs(count / n - accuracy) > 1e-6:
        raise ValueError(f"Accuracy {accuracy} inconsistent with {n} examples")
    return count


def agreement_bounds(t: int, s: int, n: int) -> tuple[int, int]:
    """Sharp given two correct counts on the same examples and >= 3 classes."""
    if not (0 <= t <= n and 0 <= s <= n):
        raise ValueError("Impossible number of correct answers")
    return max(0, t + s - n), n - abs(t - s)


def rates(values: list[float]) -> str:
    return " & ".join(f"{100 * x:.2f}" for x in values)


def vision(v: dict[str, Any]) -> dict[str, str]:
    tasks = v["plan"]["tasks"][40:48]
    matrix = [[correct(x, N) for x in row] for row in v["assignment"]["matrix"]]
    if len(tasks) != 8 or len(matrix) != 8 or any(len(row) != 8 for row in matrix):
        raise ValueError("Expected eight test tasks and eight source codes")
    teachers = [correct(v["teachers"][f"vit_{i}"]["score"], N) for i in range(40, 48)]
    students = [row[i] for i, row in enumerate(matrix)]
    bounds = [
        agreement_bounds(t, s, N) for t, s in zip(teachers, students, strict=True)
    ]
    low, high = map(sum, zip(*bounds, strict=True))
    total = N * len(tasks)
    matched = sum(students)
    num = sum(
        sum(matrix[i][j] for i, j in enumerate(p)) >= matched
        for p in permutations(range(len(tasks)))
    )
    if (
        num / 40320 != v["assignment"]["exact_p"]
        or matched / total != v["assignment"]["matched"]
    ):
        raise ValueError("Assignment replay disagrees with the archive")
    aligned: dict[int, list[int]] = defaultdict(list)
    rows = []
    for i, row in enumerate(matrix):
        cells = []
        for j, count in enumerate(row):
            if i != j:
                overlap = sum(x == y for x, y in zip(tasks[i], tasks[j], strict=True))
                aligned[overlap].append(count)
            shade = round(100 * count / N)
            cells.append(rf"\scorecell{{{shade}}}{{{count / 10:.1f}}}")
        rows.append(
            f"{i + 1} & " + " & ".join(cells) + rf" & {teachers[i] / 10:.1f} \\"
        )
    off = [x for group in aligned.values() for x in group]
    direct = v["direct_kd"]
    return {
        "MatrixHeader": table_row("Task", *range(1, len(tasks) + 1), "Subject"),
        "VisionTotal": f"{total:,}",
        "VisionCount": str(len(tasks)),
        "VisionSlots": str(len(tasks[0])),
        "TaskSize": f"{N:,}",
        "ProbeImages": str(len(v["plan"]["probes"])),
        "VisionSeen": str(len(v["plan"]["seen"])),
        "VisionHeld": str(len(v["plan"]["unseen"])),
        "Assignment": f"{num}/{factorial(len(tasks)):,}",
        "MatrixRows": "\n".join(rows),
        "SlotRows": "\n".join(
            rf"{k} & {len(vals)} & {mean(vals) / 10:.2f} \\"
            for k, vals in sorted(aligned.items())
        ),
        "StudentTotal": f"{matched:,}",
        "TeacherTotal": f"{sum(teachers):,}",
        "AgreeLow": f"{low:,}",
        "AgreeHigh": f"{high:,}",
        "Disagreements": f"{total - high:,}",
        "AgreementRange": rf"{100 * low / total:.2f}\%\text{{ to }}{100 * high / total:.2f}\%",
        "MeanTeacher": f"{100 * sum(teachers) / total:.2f}",
        "Matched": f"{100 * matched / total:.2f}",
        "WeakestMatch": f"{min(students) / 10:.1f}",
        "BestMismatch": f"{max(off) / 10:.1f}",
        "Cyclic": f"{100 * v['Task-Shuffled-ProbeCode']:.2f}",
        "Constant": f"{100 * v['Constant-Mean-ProbeCode']:.2f}",
        "WeightMean": f"{100 * v['Mean-ArchB-Weights']:.2f}",
        "SameArch": f"{100 * v['Yoneda-CoupledVJP-SameArch']:.2f}",
        "Window": f"{100 * v['Uncoupled-Window-Ablation']:.2f}",
        "WindowGain": f"{100 * (v['Uncoupled-Window-Ablation'] - matched / total):.2f}",
        "Direct": f"{100 * mean(run['direct']['100']['accuracy'] for run in direct):.2f}",
        "Emission": f"{mean(run['decode_ms'] for run in direct):.2f}",
    }


def archived_results(
    p: dict[str, Any],
    atlas: dict[str, Any],
    graft: dict[str, Any],
    edit: dict[str, Any],
) -> dict[str, str]:
    test = [w["accuracy"] for w in p["teachers"].values() if w["split"] == "test"]
    codes = ("Yoneda-CoupledVJP", "Task-Shuffled-ProbeCode", "Constant-Mean-ProbeCode")
    cap = atlas["metrics"]["capability"]
    audio = {
        r["arm"]: r
        for r in graft["results"]
        if r["source"] == "openai/whisper-small" and r["task"] == "speech_commands"
    }
    arms = edit["arms"]
    methods = {
        "AlphaEdit": "AlphaEdit",
        "Covariance cascade": "AlphaEdit-CascadeCov",
        "Every batch": "AlphaEdit-SpectralCascade",
        "Adaptive": "Yoneda-AdaptiveCascade",
    }
    edits = []
    for label, name in methods.items():
        last = arms[name]["curve"][-1]
        if last["edits"] != 3000:
            raise ValueError("Edit endpoints differ")
        edits.append(
            rf"{label} & {100 * last['early_retention']:.1f} & "
            rf"{last['harmonic_score']:.4f} & {last['anchor_ppl']:.2f} \\"
        )
    return {
        "AtlasCount": str(cap["n"]),
        "Opportunities": str(len(arms["Yoneda-AdaptiveCascade"]["trace"]) - 1),
        "EditCount": f"{last['edits']:,}",
        "RuleTeacher": f"{100 * mean(test):.2f}",
        "RuleBase": f"{100 * p['Base-Pythia-70M']:.2f}",
        "RuleRows": "\n".join(
            f"{rank} & " + rates([r[k] for k in codes]) + r" \\"
            for rank, r in p["ranks"].items()
        ),
        "Partial": f"{cap['partial_r2']:.3f}",
        "ExtraSSE": f"{-100 * cap['partial_r2']:.1f}",
        "Rho": f"{cap['rho']:.3f}",
        "SizeRho": f"{cap['size_rho']:.3f}",
        "AudioRows": "\n".join(
            f"{label} & {correct(audio[name]['r1'], audio[name]['n'])} & "
            rf"{correct(audio[name]['accuracy'], audio[name]['n'])} \\"
            for label, name in [
                ("Spectral", "Yoneda-SpectralGraft"),
                ("Ridge", "AnchorBridge-Ridge"),
                ("Permuted anchors", "Permuted-Anchor-Control"),
            ]
        ),
        "EditRows": "\n".join(edits),
        "Refreshes": str(arms["Yoneda-AdaptiveCascade"]["refresh_count"]),
    }


EXTRA = {
    "eligibility": (
        "02_behavioral_fingerprinting/E_empirical_large_experiments/probe_multichannel_joint_v2/README.md",
        "446856e3c72e89a9b71d7c47baa533d66793d50d002388781a2955f350b99bb9",
    ),
    "support": (
        "03_weight_decoding/C_controlled_small_experiments/transformer_lora_conic_multitoken_v3/README.md",
        "7c2a6647a64138db5fb3a33ff2b26e41a92516da8f784b41f83cfb9ed71a2deb",
    ),
    "questions": (
        "02_behavioral_fingerprinting/E_empirical_large_experiments/probe_saturation/README.md",
        "bf0eab1bf1b19916b1cd1e9d3dcf40001f46b031134a78f8db81c70be039d6a8",
    ),
    "pilot": (
        "tooling/prescale_readiness/wave0_retrospective_scorecard.json",
        "24ac352a5ddc0e04a94b1257ed0de644fc31f660b3d0bd2e3c4188ecbbed177b",
    ),
    "scores": (
        "tooling/prescale_readiness/overnight_hillclimb_scorecard.json",
        "c80879725931a680f5d67f5d0fd12c061c53b7973d2e8004c7d914d97bf7ab93",
    ),
    "replay": (
        "tooling/prescale_readiness/offline_replay_summary.json",
        "e41710695ec2bfd91690e10700caa491b79a2425d97339ef6fcc7ca0df26d471",
    ),
    "fidelity": (
        "tooling/prescale_readiness/consistent_fidelity_summary.json",
        "b8c11c62d79eedb15f6c7f10988ff4ea7e4545a27e962e2554f8147d9c4a6308",
    ),
    "bakeoff": (
        "03_weight_decoding/E_empirical_large_experiments/from_scratch_bakeoff/study_summary.json",
        "1df7f767705f2452e78d96721551ff08fdc9d9203ad257eecbebc5dda7c5634a",
    ),
    "followup": (
        "03_weight_decoding/E_empirical_large_experiments/from_scratch_hillclimb_v2/study_summary.json",
        "ca11252488863c45019b297d71806843abedf4948300b0cb3e692cd5f9a53ef8",
    ),
    "texts": (
        "02_behavioral_fingerprinting/behavioral-fingerprinting/src/behavioral_fingerprinting/open_texts.json",
        "dc40b484de506309f66f9f3e483a105dbed9508dca41179e6184768b4be112ef",
    ),
    "outliers": (
        "02_behavioral_fingerprinting/E_empirical_large_experiments/probe_relative_normalization_v3/dev_forensics.json",
        "8e80a347e59cae9f06b8729742efe6da22a24988dabcf2852e9add85d7730a1b",
    ),
    "saturation": (
        "02_behavioral_fingerprinting/E_empirical_large_experiments/probe_saturation/study_summary.json",
        "f981a779dafc677395b104c1f3fda02709c06da5ebab72187f0c87cb2c11637b",
    ),
    "fit": (
        "02_behavioral_fingerprinting/E_empirical_large_experiments/probe_relative_normalization_v3/dev_2c_freeze_manifest.json",
        "d3763c56abe02b8e9da0086317081dd2fb04d71b928411334a241f0a7121241d",
    ),
    "latency": (
        "03_weight_decoding/E_empirical_large_experiments/from_scratch_hillclimb_v2/ridge_latency.json",
        "8efe5b9a0c4dbf23571f7463bf9dd97b28ee44edab244db4fea1ff36aaff11c9",
    ),
    "audio": (
        "03_weight_decoding/E_empirical_large_experiments/yoneda_graft/README.md",
        "fe9a1ffd75b69eac2146ff244b385cdc89eabbfc81897a68c4a4461e0b832cb1",
    ),
    "protocols": (
        "03_weight_decoding/E_empirical_large_experiments/yoneda_decode/README.md",
        "40ff4583044ba2f5f47037459863640ac5bbeab46894543330caa6d7f0b42f57",
    ),
}


def table_row(*cells: object) -> str:
    return " & ".join(map(str, cells)) + r" \\"


def prefix_check(depth: int = 3) -> Macros:
    """Index prefixes as a binary heap and exhaust every fixed panel."""
    nodes = 2**depth - 1
    subjects = list(product(range(2), repeat=nodes))
    panels = list(combinations(range(nodes), depth))

    def word(bits: tuple[int, ...]) -> int:
        i = 0
        for _ in range(depth):
            i = 2 * i + 1 + bits[i]
        return i

    def worst(panel: tuple[int, ...]) -> int:
        groups: dict[tuple[int, ...], set[int]] = defaultdict(set)
        for bits in subjects:
            groups[tuple(bits[i] for i in panel)].add(word(bits))
        return max(map(len, groups.values()))

    best = min(map(worst, panels))
    if best != 2 ** (depth - ((depth + 1).bit_length() - 1)):
        raise ValueError("Prefix minimax count differs")
    return {
        "PrefixTables": str(len(subjects)),
        "PrefixPanels": str(len(panels)),
        "PrefixDepth": str(depth),
        "WorstWords": str(best),
    }


def profiles(data: dict[str, Study]) -> Macros:
    score = data["scores"]["fingerprinting"]
    replay = data["replay"]["02_behavioral_fingerprinting"]
    sat = data["saturation"]
    source = replay["probe_relative_normalization_v3"]
    names = ("full", "parent_deduplicated")
    rows = []
    for arm in (
        "ScaleNormalizedNLLOnly-OpenRidge",
        "RawNLLOnly-OpenRidge",
        "DirectDomainContrast",
        "NestedOOF-3ChannelStack",
    ):
        points = [source[c]["arms"][arm] for c in names]
        for cohort, point in zip(names, points, strict=True):
            if not (
                point["valid_target_rows"]
                == point["directional_valid_rows"]
                == source[cohort]["reserved"]
            ):
                raise ValueError("Incomplete profile denominators")
            if not isclose(
                point["standardized_zscore_r2"],
                2 * point["row_cosine"] - 1,
                abs_tol=1e-10,
            ):
                raise ValueError("Profile score and cosine disagree")
        rows.append(
            table_row(
                arm,
                *(
                    f"{p[k]:.3f}"
                    for k in ("pooled_r2", "standardized_zscore_r2", "row_cosine")
                    for p in points
                ),
            )
        )
    out = sorted(data["outliers"]["full"]["rows"], key=lambda x: -x["sse"])[:2]
    weights = [data["fit"]["cohorts"][c]["final_fit"]["weights"] for c in names]
    texts = replay["open_texts"]
    obs, ev = texts["observations_per_domain"], texts["evaluation_per_domain"]
    math = len(texts["math"])
    if set(data["texts"]) != set(texts["math"] + texts["programming"]) or any(
        len(x) != obs + ev for x in data["texts"].values()
    ):
        raise ValueError("Open text partition changed")
    grids = [sat[c]["grid"][-1] for c in names]
    joint = replay["probe_multichannel_joint_v2"]
    cohorts = score["lockbox"]["cohorts"]
    if any(cohorts[c]["open"]["rows"] != source[c]["reserved"] for c in names):
        raise ValueError("Reserved open-text cohorts disagree")
    return {
        "ProfileRows": "\n".join(rows),
        "SatCount": str(sat["coverage"]["n"]),
        "SatSample": str(grids[1]["n"]),
        "SatParents": str(sat["coverage"]["parents"]),
        "Families": str(sat["coverage"]["families"]),
        "Reserved": str(score["reserved"]),
        "ChoiceRows": "/".join(str(cohorts[c]["b1"]["rows"]) for c in names),
        "ReservedRows": "/".join(str(source[c]["reserved"]) for c in names),
        "Observations": str(texts["observations"]),
        "Evaluations": str(texts["evaluation"]),
        "MathBuckets": str(math),
        "MathCounts": f"{math * obs}/{math * ev}",
        "CodeCounts": f"{obs}/{ev}",
        "DomainCount": str(len(data["texts"])),
        "NumericalRank": f"{grids[0]['mean_numerical_rank']:.0f}",
        "EntropyRanks": "/".join(
            f"{g['entropy_rank_geometric_mean']:.2f}" for g in grids
        ),
        "PanelQuestions": str(grids[0]["k"]),
        "SplitHalf": "/".join(
            f"{score['development'][c]['split_half']:.3f}" for c in names
        ),
        "Grouped": "/".join(f"{x['r2']:.3f}" for x in score["baseline"]),
        "Contrasts": "/".join(
            f"{score['lockbox']['cohorts'][c]['targets']['T3_item_contrasts_768d']['col0']['r2']:.3f}"
            for c in names
        ),
        "OpenDomains": "/".join(f"{joint[c]['open_domain']:.3f}" for c in names),
        "OpenItems": "/".join(f"{joint[c]['open_items']:.3f}" for c in names),
        "FailedRelative": "/".join(f"{joint[c]['open_relative']:.3f}" for c in names),
        "Spread": " and ".join(f"{r['observation_sd']:.2f}" for r in out),
        "ErrorShare": f"{100 * sum(r['fraction'] for r in out):.2f}",
        "StackWeights": " and ".join(
            "[" + ", ".join(f"{v:.3f}" if v else str(int(v)) for v in w) + "]"
            for w in weights
        ),
    }


def scratch(data: dict[str, Study]) -> Macros:
    first, second = data["bakeoff"], data["followup"]
    pilot = data["pilot"]["resource_backtest"]
    wide = next(
        r
        for r in first["synthetic_memory"]
        if r["capacity"] == pilot["target_capacity"]
    )
    parity = []
    for device in ("cpu", "mps"):
        tensors = first["replay"][device]["tensors"]
        parity.append(
            f"{sum(t['passed'] and t['byte_equal'] for t in tensors.values())}/{len(tensors)}"
        )
    if parity[0] != parity[1] or not all(
        first["replay"][k]["passed"] for k in ("cpu", "mps")
    ):
        raise ValueError("Device checks disagree")
    tasks = second["methods"]["ReZero-SkipAugmented"]["split1"]["task_kl"]
    layouts = [key for key in second["rows"] if key.startswith("split1.")]
    residual = {}
    rows = []
    for label, arm in (
        ("SANE", "SANE-ChunkParallel"),
        ("p-diff", "PDiff-FunctionalFlow"),
        ("Zero", "Origin-ZeroBase"),
        ("HybridTrunk-ProbeRidge", "HybridTrunk-ClosedFormProbeRidge"),
        ("ReZero-StrictUnseenSkip", "ReZero-StrictUnseenSkip"),
        ("ReZero-SkipAugmented", "ReZero-SkipAugmented"),
        ("DirectEmulator (shared reference)", "ConditionalEmulator-Direct"),
    ):
        cells = []
        for split in ("split1", "residual_unseen"):
            metrics = (
                first["methods"][arm]["metrics"][split]
                if arm in first["methods"]
                else second["methods"][arm][split]["means"]
            )
            cells.extend(
                [f"{metrics['kl']:.3f}", f"{100 * metrics['student_accuracy']:.2f}"]
            )
        rows.append(table_row(label, *cells))
        if label in ("SANE", "Zero"):
            residual[label] = cells[-2:]
    return {
        "ScratchRows": "\n".join(rows),
        "Teachers": str(first["teacher_count"]),
        "ScratchTasks": str(len(tasks)),
        "ScratchLayouts": str(len(layouts)),
        "ResidualKL": f"{residual['SANE'][0]} vs {residual['Zero'][0]}",
        "ResidualAcc": rf"{residual['SANE'][1]}\% vs {residual['Zero'][1]}\%",
        "TensorParity": parity[0],
        "ScratchProbes": str(first["training_counts"]["probe"]),
        "WideParams": f"{wide['trainable_parameters']:,}",
        "WidePeak": f"{wide['mps_tensor_peak'] / 2**20:,.2f}",
        "WideRss": f"{wide['rss_peak'] / 2**20:,.2f}",
        "WideBoundary": f"{wide['saved_boundary_bytes'] / 2**20:.2f}",
        "WideStep": f"{1000 * wide['median_seconds']:,.2f}",
        "WideRate": f"{1 / wide['median_seconds']:.4f}",
        "PilotRate": f"{pilot['predicted_steps_per_second']:.4f}",
        "PilotRss": f"{pilot['predicted_rss_mib']:,.2f}",
        "PilotCount": str(pilot["fit_count"]),
        "RidgeTime": f"{second['ridge']['single_head_median_ms']:.2f}",
        "ValTime": f"{data['latency']['median_ms']:.2f}",
        "PairedP": str(data["scores"]["cifar100"]["split1_paired"]["two_sided_p"]),
    }


def adapters(score: Study, replay: Study) -> Macros:
    dis, comp = score["lora"]["disjoint"], score["lora"]["compositional"]
    scale = score["lora_scale_gate"]
    decoding = replay["03_weight_decoding"]
    separation = decoding["transformer_lora_conic_multitoken_v3"]["l_min"]
    refined = decoding["transformer_lora_secant_kl_v4"]
    multi = "MultiToken-6Step-TrainSupport"
    own = "OwnProbe/FiniteSecant/1.0/Top4Refined"
    for name, panel in (("part1", dis), ("compositional", comp)):
        if not (
            isclose(separation[name][multi], panel["six_step"]["l_min"])
            and isclose(separation[name]["Pos0-BaseTop32"], panel["pos0"]["l_min"])
            and isclose(
                refined[name][own]["byte_nll"], panel["v4"]["refined"]["byte_nll"]
            )
        ):
            raise ValueError("Adapter scorecard and replay disagree")
    rows = []
    for arm, x in scale["arms"].items():
        penalty = x["lambda"]
        rows.append(
            table_row(
                arm,
                f"{penalty:g}" if penalty is not None else "n/a",
                f"{x['byte_nll']:.3f}",
                f"{100 * x['token_accuracy']:.2f}",
                f"{x['exact_count']}/{x['examples']}",
            )
        )

    def slopes(a: Study) -> str:
        return rf"{a['pos0']['l_min']:.3f}\to {a['six_step']['l_min']:.3f}"

    arms = scale["arms"]
    best_own = max(
        (x for arm, x in arms.items() if arm.startswith("OwnProbe ")),
        key=lambda x: x["exact_accuracy"],
    )
    mean_probe = arms["MeanProbe selected Top4Refined"]
    return {
        "OwnExact": f"{best_own['exact_count']}/{best_own['examples']}",
        "MeanExact": f"{mean_probe['exact_count']}/{mean_probe['examples']}",
        "MeanExactPct": f"{100 * mean_probe['exact_accuracy']:.2f}",
        "Horizon": multi.split("-")[1].removesuffix("Step"),
        "TopCoords": own.split("/")[-1].removeprefix("Top").removesuffix("Refined"),
        "AdapterRows": "\n".join(rows),
        "DisSlope": slopes(dis),
        "CompSlope": slopes(comp),
        "OriginalLoss": f"{dis['original_bank']['byte_nll']:.3f}",
        "AbstainLoss": f"{dis['six_step']['byte_nll']:.3f}",
        "Abstentions": f"{dis['abstentions']}/{dis['fits']}",
        "RefinedDisjoint": f"{dis['v4']['refined']['byte_nll']:.3f}",
        "ComposedBase": f"{comp['base']['byte_nll']:.3f}",
        "ComposedLinear": f"{comp['six_step']['byte_nll']:.3f}",
        "ComposedRefined": f"{comp['v4']['refined']['byte_nll']:.3f}",
        "SmallWins": f"{comp['v4']['improved_units']}/{len(comp['v4']['unit_differences'])}",
        "LargeWins": f"{scale['selected_vs_base']['pair_wins']}/{len(scale['arms']['Base']['exact_by_pair'])}",
        "DirectSteps": str(scale["teacher_steps"]),
        "ExactStatus": scale["exact_status"],
    }


def fidelity(summary: Study) -> Macros:
    d = summary["decoding"]
    protocol = summary["protocol"]
    result: Macros = {}
    for group in ("weak", "strong"):
        gate = d[group]["gate"]
        n = len(gate["absolute_gains"])
        result[group.title() + "Pass"] = f"{correct(gate['fraction_passing'], n)}/{n}"
        result[group.title() + "Gain"] = f"{100 * gate['mean_relative_gain']:+.1f}"
        result[group.title() + "Steps"] = str(protocol[group]["steps"])
    rows = []
    for name, x in {
        **d["arms"],
        "CrossDomainProbeControl": d["CrossDomainProbeControl"],
    }.items():
        rows.append(
            table_row(
                name,
                f"{x['forward_kl']:.4f}",
                f"{100 * x['top1_agreement']:.2f}",
                f"{x['mean_cosine']:.4f}",
                f"{x['mean_relative_l2']:.4f}",
                f"{x['mean_cka']:.4f}",
            )
        )
    swap = d["arms"]["ProbeKLRefined"]["swap"]
    lo, hi = swap["continuous_kl_swap_all_ci95"]
    d_lo, d_hi = swap["continuous_kl_swap_on_d_ci95"]
    per_domain = protocol["splits"]["heldout_eval_sequences"][1]
    if any(len(row["sequence_lengths"]) != per_domain for row in d["domains"].values()):
        raise ValueError("Unexpected held-out sequence count")
    result.update(
        FidelityRows="\n".join(rows),
        MinAbs=str(protocol["gate"]["min_abs_gain"]),
        MinRel=f"{100 * protocol['gate']['min_relative_gain']:g}",
        StrongBlocks=str(len(protocol["strong"]["blocks"])),
        TestTeachers=str(d["test_size"]),
        EvalPerDomain=str(per_domain),
        EvalSequences=str(len(d["domains"]) * per_domain),
        CrossKL=f"{d['CrossDomainProbeControl']['forward_kl']:.3f}",
        RidgeKL=f"{d['arms']['ClosedFormProbeRidge']['forward_kl']:.4f}",
        SiblingKL=f"{d['arms']['SameDomainSiblingProbeControl']['forward_kl']:.4f}",
        ProbePassages=str(d["probe_passages"]),
        Continuation=str(d["probe_positions"] // d["probe_passages"]),
        BasisCount=str(d["bank_size"] // len(d["domains"])),
        Draws=f"{d['bootstrap_draws']:,}",
        RefinedTop=f"{100 * d['arms']['ProbeKLRefined']['top1_agreement']:.2f}",
        RefinedKL=f"{d['arms']['ProbeKLRefined']['forward_kl']:.4f}",
        Confidence=next(
            k.removeprefix("continuous_kl_swap_all_ci")
            for k in swap
            if k.startswith("continuous_kl_swap_all_ci")
        ),
        SwapRate=f"{100 * swap['disagreement_rate']:.2f}",
        SwapTop=f"{100 * swap['discrete_swap_advantage']:+.2f}",
        SwapKL=f"{swap['continuous_kl_swap_all']:.4f}",
        SwapCI=f"[{lo:+.4f},{hi:+.4f}]",
        SwapDKL=f"{swap['continuous_kl_swap_on_d']:.4f}",
        SwapDCI=f"[{d_lo:+.4f},{d_hi:+.4f}]",
        SwapTokens=f"{swap['total_tokens']:,}",
        SwapDisagreements=str(swap["disagreement_count"]),
    )
    return result


def bounded_routing(scores: Study) -> Macros:
    path = "04_weight_editing/C_controlled_small_experiments/causal_subject_routing_v3/results/eval_4c_summary.json"
    study = read_summary(ROOT / path, scores["inputs"][path])
    history = scores["editing"]["SmolLM2-135M"]
    n, prompts = history["edits"], history["paraphrases"]
    panel = study["models"]["HuggingFaceTB/SmolLM2-135M"][str(n)]
    late, early = (panel["arms"][key] for key in ("late_opt", "early_opt"))
    contrast = panel["contrasts"]["route_bounded"]
    if any(
        early[key] != history["stages"]["0.5.1"][key]
        for key in ("strict_loeo", "paraphrase_flips")
    ) or not isclose(
        (early["paraphrase_flips"] - late["paraphrase_flips"]) / prompts,
        contrast["paraphrase"]["estimate"],
    ):
        raise ValueError("Bounded routing comparison disagrees with study records")
    any_hit = contrast["mcnemar"]["subject_any_paraphrase_hit"]
    return {
        "RouteStrict": rf"{late['strict_loeo']}/{n}\to {early['strict_loeo']}/{n}",
        "RouteFlips": rf"{late['paraphrase_flips']}/{prompts}\to {early['paraphrase_flips']}/{prompts}",
        "RouteAnyP": f"{any_hit['p_two_sided']:.3f}",
    }


def interventions(data: dict[str, Study]) -> Macros:
    scores = data["scores"]
    scale = scores["paraphrase_scale_gate"]
    n = scale["subjects"]
    routes = scale["routes"]
    rows = []
    for name, x in routes.items():
        if not name.endswith(" early"):
            continue
        late = routes[name.removesuffix(" early") + " late"]
        rows.append(
            table_row(
                name.removesuffix(" early"),
                *(
                    f"{x[k]}/{late[k]}"
                    for k in (
                        "any_hit",
                        "strict_loeo",
                        "preserved",
                        "intrusions",
                        "bleed",
                    )
                ),
            )
        )
    if any(
        r["template_flips"][0] or r["both_hit"] or r["both_new"]
        for r in routes.values()
    ):
        raise ValueError("Template asymmetry changed")
    stages = []
    preserve = []
    history = scores["editing"]
    for label, stage in (
        ("Single block", "SingleBlock"),
        ("Hard, late", "0.4.0"),
        ("Damped, late (0.5.0)", "0.5.0"),
        ("Damped, early to middle (0.5.1)", "0.5.1"),
        ("Changed verbs", "0.5.2"),
    ):
        cells = []
        for model in ("pythia-70m", "SmolLM2-135M"):
            r = history[model]["stages"][stage]
            cells.extend(
                [f"{r['anchor_ppl']:,.2f}", r["strict_loeo"], r["paraphrase_flips"]]
            )
        stages.append(table_row(label, *cells))
    for model, arms in data["fidelity"]["editing"].items():
        for arm, x in arms.items():
            preserve.append(
                table_row(
                    model.split("/")[-1].replace("pythia-70m", "Pythia-70M"),
                    arm[:4],
                    f"{x['anchor_ppl']:,.2f}",
                    x["strict_loeo"],
                    f"{x['forward_kl']:.4f}",
                    f"{x['mean_cosine']:.4f}",
                    f"{x['mean_cka']:.4f}",
                )
            )
    pythia = data["fidelity"]["editing"]["EleutherAI/pythia-70m"]
    soft = pythia["SoftTikhonov11520Tok_EarlyMid"]
    expanded = data["replay"]["04_weight_editing"][
        "multiblock_collateral_hillclimb_v2"
    ]["pythia-70m_32"]
    single = history["SmolLM2-135M"]["stages"]["SingleBlock"]["strict_loeo"]
    reference = routes["Pythia-70M early"]
    other = routes["SmolLM2-135M early"]
    if any(
        other[key] != reference[key]
        for key in ("strict_loeo", "preserved", "controls", "bleed", "eligible_pairs")
    ):
        raise ValueError("Small-model outcomes differ")
    return {
        "ScaleRows": "\n".join(rows),
        "HistoryRows": "\n".join(stages),
        "PreserveRows": "\n".join(preserve),
        "ScaleArms": str(len(routes)),
        "EditSubjects": str(n),
        "EditPrompts": str(scale["prompts"]),
        "SinglePct": f"{100 * single / n:.1f}",
        "StrictHits": f"{reference['strict_loeo']}/{n}",
        "KeptCount": f"{reference['preserved']}/{reference['controls']}",
        "BleedCount": f"{reference['bleed']}/{reference['eligible_pairs']}",
        "VerbP": f"{100 * history['pythia-70m']['verb_difference']['estimate']:.2f}",
        "VerbS": f"{100 * history['SmolLM2-135M']['verb_difference']['estimate']:.2f}",
        "StrictPct": f"{100 * reference['strict_loeo'] / n:.1f}",
        "Controls": str(reference["controls"]),
        "Eligible": str(reference["eligible_pairs"]),
        "AnchorCount": str(soft["anchor_passages"]),
        "HardTokens": str(pythia["HardNullspace32Tok_Late"]["covariance_tokens"]),
        "SoftTokens": f"{soft['covariance_tokens']:,}",
        "Trust": f"{100 * soft['step_cap']:g}",
        "NoHits": str(max(r["template_flips"][0] for r in routes.values())),
        "FrozenCount": str(expanded["Ctrl-ExpandedAllTokenAnchors"]["strict_loeo"]),
        "EditStatus": scale["transfer_status"],
    }


def protocols(graft: Study) -> Macros:
    # Retrieval by exposure was published only in the study report.
    def report(key: str, pattern: str) -> tuple[str, ...]:
        path, digest = EXTRA[key]
        match = re.search(pattern, verified_bytes(ROOT / path, digest).decode())
        if match is None:
            raise ValueError(f"Missing protocol detail in {path}")
        return match.groups()

    seen, n, unseen, m = report(
        "audio",
        r"calibration-present words \(\x60(\d+) / (\d+) =\s+[\d.]+\x60 vs \x60(\d+) / (\d+)",
    )
    audio = next(
        r
        for r in graft["results"]
        if r["source"] == "openai/whisper-small"
        and r["task"] == "speech_commands"
        and r["arm"] == "Yoneda-SpectralGraft"
    )
    if (int(n), int(m), int(seen) + int(unseen)) != (
        audio["seen_commands_n"],
        audio["unseen_commands_n"],
        correct(audio["r1"], audio["n"]),
    ):
        raise ValueError("Exposure counts disagree with aggregate retrieval")
    (chance,) = report("protocols", r"4-way chance = \x60([\d.]+)\x60")
    (questions,) = report(
        "questions", r"observation questions and (\d+) target questions"
    )
    (steps,) = report("protocols", r"\x60(\d+)\x60 AdamW Steps")
    (blocks,) = report("protocols", r"step-matched (\d+)-block")
    (retrospective,) = report("eligibility", r"original (\d+) accepted indices")
    top, train = report(
        "support",
        r"retains the (\d+)\s+tokens with highest maximum probability across Base and the (\d+) training",
    )
    return {
        "Retrospective": retrospective,
        "SupportWidth": top,
        "SupportTeachers": train,
        "SeenAudio": f"{seen}/{n}",
        "UnseenAudio": f"{unseen}/{m}",
        "AudioCount": str(audio["n"]),
        "Chance": f"{float(chance) * 100:.2f}",
        "SymbolSteps": steps,
        "TargetQuestions": questions,
        "Calibrators": str(graft["calibration"]["paired_anchors"]),
        "WindowBlocks": blocks,
    }


def render() -> str:
    decode, atlas, graft, edit = [read_summary(ROOT / p, h) for p, h in SOURCES.items()]
    data = {
        k: read_summary(ROOT / p, h)
        for k, (p, h) in EXTRA.items()
        if p.endswith(".json")
    }
    for path, digest in data["scores"]["inputs"].items():
        verified_bytes(ROOT / path, digest)
    replay = data["replay"]
    if (
        replay["scorecards"] != dict(EXTRA[k] for k in ("pilot", "scores"))
        or replay["fidelity"]["sha256"] != EXTRA["fidelity"][1]
    ):
        raise ValueError("Replay refers to different inputs")
    values = vision(decode["vision"])
    values.update(archived_results(decode["pythia"], atlas, graft, edit))
    for group in (
        prefix_check(),
        profiles(data),
        scratch(data),
        adapters(data["scores"], replay),
        fidelity(data["fidelity"]),
        bounded_routing(data["scores"]),
        interventions(data),
        protocols(graft),
    ):
        if values.keys() & group.keys():
            raise ValueError("Duplicate macro")
        values.update(group)
    return "% Generated by evidence.py from hash-checked study records.\n" + "".join(
        rf"\newcommand{{\{key}}}{{{value}}}" + "\n" for key, value in values.items()
    )


def check_output(output: Path, expected: str) -> None:
    if output.read_bytes() != expected.encode():
        raise SystemExit(
            "Stale evidence.tex. Run python evidence.py and review the diff."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="fail if evidence.tex differs"
    )
    output = HERE / "evidence.tex"
    expected = render()
    if parser.parse_args().check:
        check_output(output, expected)
        print(
            "Verified source digests, scorecard inputs, prefix panels, 40,320 assignments and evidence.tex."
        )
    else:
        output.write_bytes(expected.encode())
