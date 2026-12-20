"""Single-use Stage-2 confirmatory evaluator (lm_eval==0.4.13, induction, fluency, SHA-256).

Executes unmodified upstream lm_eval==0.4.13 tasks (wikitext, arc_challenge, arc_easy,
piqa, hellaswag, and gsm8k), the deduplicated N=256 variable-offset (Delta in [11, 47])
2-gram associative induction suite with 1-gram A/B conflict foils, and the N=64 unseen
64-topic non-degenerate open-ended generation gate, saving compact SHA-256-verified
item-outcome bitvectors and document loglikelihoods.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.statistical_analysis import (
    bootstrap_document_perplexity_ci,
    summarize_binomial_metric,
)

CANDIDATE_SINGLE_TOKEN_WORDS: tuple[str, ...] = (
    "copper",
    "silver",
    "golden",
    "iron",
    "north",
    "south",
    "east",
    "west",
    "river",
    "valley",
    "forest",
    "desert",
    "island",
    "harbor",
    "market",
    "bridge",
    "garden",
    "palace",
    "castle",
    "temple",
    "winter",
    "summer",
    "spring",
    "autumn",
    "planet",
    "orbit",
    "shadow",
    "mirror",
    "anchor",
    "column",
    "marble",
    "velvet",
    "timber",
    "fabric",
    "engine",
    "signal",
    "pocket",
    "basket",
    "window",
    "candle",
    "ribbon",
    "button",
    "hammer",
    "shield",
    "banner",
    "crown",
    "yellow",
    "purple",
    "orange",
    "green",
    "white",
    "black",
    "brown",
    "round",
    "quiet",
    "rapid",
    "noble",
    "solid",
    "clear",
    "sharp",
    "grand",
    "fresh",
    "prime",
    "basic",
    "local",
    "solar",
    "royal",
    "civic",
    "urban",
    "rural",
    "vital",
    "moral",
    "legal",
    "final",
    "total",
    "equal",
    "major",
    "minor",
    "outer",
    "inner",
    "metal",
    "stone",
    "glass",
    "paper",
    "wheel",
    "tower",
    "cabin",
    "vessel",
    "pilot",
    "frame",
    "panel",
    "cable",
    "valve",
    "prism",
    "crest",
    "grove",
)

UNSEEN_64_TOPIC_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "physics_refraction",
        "Explain why a beam of light bends when passing from air into water:\n",
    ),
    (
        "physics_gyroscope",
        "Describe how angular momentum keeps a spinning gyroscope upright:\n",
    ),
    (
        "physics_superconductor",
        "Explain the Meissner effect in a cooled superconducting material:\n",
    ),
    (
        "physics_doppler",
        "Describe why the pitch of an approaching siren sounds higher to a stationary listener:\n",
    ),
    (
        "physics_entropy",
        "Explain the second law of thermodynamics using heat flow between two bodies:\n",
    ),
    (
        "physics_capacitor",
        "Describe how a parallel-plate capacitor stores electric energy in an electric field:\n",
    ),
    (
        "physics_pendulum",
        "Explain why the period of a small-angle pendulum depends on length rather than mass:\n",
    ),
    (
        "physics_blackbody",
        "Describe how the peak wavelength of thermal radiation shifts as temperature rises:\n",
    ),
    (
        "biology_mitochondria",
        "Explain how the proton gradient across the inner mitochondrial membrane drives ATP synthesis:\n",
    ),
    (
        "biology_enzymes",
        "Describe how an enzyme lowers the activation energy of a chemical reaction:\n",
    ),
    (
        "biology_myelin",
        "Explain why myelinated axons conduct nerve impulses faster than unmyelinated fibers:\n",
    ),
    (
        "biology_stomata",
        "Describe how guard cells regulate gas exchange and water loss in plant leaves:\n",
    ),
    (
        "biology_crispr",
        "Explain how guide RNA directs Cas9 endonuclease to a target DNA locus:\n",
    ),
    (
        "biology_ribosome",
        "Describe how transfer RNA anticodons pair with messenger RNA codons during translation:\n",
    ),
    (
        "biology_hemoglobin",
        "Explain cooperative oxygen binding in the four subunits of hemoglobin:\n",
    ),
    (
        "biology_nitrogen_cycle",
        "Describe the role of root-nodule bacteria in biological nitrogen fixation:\n",
    ),
    (
        "math_prime_infinitude",
        "Prove in clear steps why there are infinitely many prime numbers:\n",
    ),
    (
        "math_bayes_rule",
        "Explain how Bayes theorem updates a prior probability given new diagnostic evidence:\n",
    ),
    (
        "math_pigeonhole",
        "State the pigeonhole principle and illustrate it with a concrete counting problem:\n",
    ),
    (
        "math_geometric_series",
        "Derive the closed-form sum of a convergent infinite geometric series:\n",
    ),
    (
        "math_modular_inverse",
        "Explain when an integer has a multiplicative inverse modulo m:\n",
    ),
    (
        "math_central_limit",
        "Describe what the central limit theorem states about sample averages:\n",
    ),
    (
        "math_eigenvalues",
        "Explain the geometric meaning of an eigenvector and eigenvalue of a linear map:\n",
    ),
    (
        "math_warehouse_boxes",
        "Question: A depot receives 18 pallets with 25 cartons each and ships 190 cartons. How many cartons remain?\nAnswer:",
    ),
    (
        "cs_hash_collisions",
        "Explain how open addressing resolves collisions in a hash table:\n",
    ),
    (
        "cs_dijkstra",
        "Describe why Dijkstra shortest-path algorithm requires non-negative edge weights:\n",
    ),
    (
        "cs_deadlock",
        "List the four conditions required for a resource deadlock in an operating system:\n",
    ),
    (
        "cs_tcp_handshake",
        "Explain the three-way handshake that establishes a reliable TCP connection:\n",
    ),
    (
        "cs_garbage_collection",
        "Compare reference counting with mark-and-sweep memory reclamation:\n",
    ),
    (
        "cs_b_tree_index",
        "Explain why relational databases use B-trees rather than binary search trees on disk:\n",
    ),
    (
        "cs_python_gcd",
        'def greatest_common_divisor(a: int, b: int) -> int:\n    """Compute the nonnegative greatest common divisor via Euclid algorithm."""\n',
    ),
    (
        "cs_python_rle",
        'def run_length_encode(items: list[str]) -> list[tuple[str, int]]:\n    """Compress consecutive identical strings into (value, count) pairs."""\n',
    ),
    (
        "eng_suspension_bridge",
        "Explain how main cables and vertical suspenders transfer deck loads to bridge towers:\n",
    ),
    (
        "eng_three_phase_power",
        "Describe why three-phase alternating current is used for high-voltage power transmission:\n",
    ),
    (
        "eng_pid_controller",
        "Explain the separate roles of proportional, integral, and derivative terms in feedback control:\n",
    ),
    (
        "eng_heat_exchanger",
        "Explain why counterflow heat exchangers achieve higher thermal efficiency than parallel flow:\n",
    ),
    (
        "eng_prestressed_concrete",
        "Describe why steel tendons are tensioned inside concrete beams to resist tensile cracking:\n",
    ),
    (
        "eng_turbofan_bypass",
        "Explain how high bypass ratios reduce fuel consumption in commercial jet engines:\n",
    ),
    (
        "eng_kalman_filter",
        "Describe how a Kalman filter fuses noisy sensor readings with a dynamical state model:\n",
    ),
    (
        "eng_error_correcting_ecc",
        "Explain how Hamming parity bits detect and correct single-bit memory errors:\n",
    ),
    (
        "earth_rain_shadow",
        "Explain why arid rain-shadow deserts form on the leeward side of coastal mountain ranges:\n",
    ),
    (
        "earth_coriolis",
        "Describe how planetary rotation deflects large-scale wind systems in each hemisphere:\n",
    ),
    (
        "earth_aquifer",
        "Explain the difference between an unconfined water-table aquifer and a confined artesian aquifer:\n",
    ),
    (
        "earth_seismic_waves",
        "Compare compressional P-waves and shear S-waves during seismic propagation through Earth:\n",
    ),
    (
        "earth_glacier_moraine",
        "Describe how advancing and retreating alpine glaciers deposit terminal and lateral moraines:\n",
    ),
    (
        "earth_carbon_weathering",
        "Explain how silicate rock weathering regulates atmospheric carbon dioxide over geologic time:\n",
    ),
    (
        "earth_estuary_salinity",
        "Describe how freshwater river inflow and ocean tides create stratified wedge circulation in estuaries:\n",
    ),
    (
        "earth_ozone_stratosphere",
        "Explain how stratospheric ozone absorbs ultraviolet solar radiation:\n",
    ),
    (
        "history_movable_type",
        "Describe how cast metal movable type transformed book production and literacy:\n",
    ),
    (
        "history_chronometer",
        "Explain why accurate marine chronometers solved longitude measurement at sea:\n",
    ),
    (
        "history_telegraph_code",
        "Describe how electrical telegraph relays enabled long-distance continental communication:\n",
    ),
    (
        "history_bessemer_steel",
        "Explain how pneumatic decarburization lowered the cost of structural steel:\n",
    ),
    (
        "history_pasteurization",
        "Describe how controlled thermal treatment prevented microbial spoilage in food preservation:\n",
    ),
    (
        "history_transistor",
        "Explain why solid-state semiconductor transistors replaced vacuum tubes in digital logic:\n",
    ),
    (
        "history_crop_rotation",
        "Describe how four-field leguminous crop rotation restored arable soil fertility:\n",
    ),
    (
        "history_containerization",
        "Explain how standardized intermodal shipping containers lowered maritime port turnaround times:\n",
    ),
    (
        "econ_comparative_advantage",
        "Explain why two regions can both gain from trade under comparative advantage:\n",
    ),
    (
        "econ_opportunity_cost",
        "Define opportunity cost and illustrate how scarce capital allocation depends on it:\n",
    ),
    (
        "econ_public_goods",
        "Explain why non-excludable and non-rivalrous goods face free-rider underprovision:\n",
    ),
    (
        "econ_inflation_index",
        "Describe how a basket-weighted consumer price index measures price-level changes:\n",
    ),
    (
        "stats_confounding",
        "Explain how randomized treatment assignment prevents confounding bias in experiments:\n",
    ),
    (
        "stats_survivorship_bias",
        "Describe survivorship bias and explain how missing failed observations distort conclusions:\n",
    ),
    (
        "stats_multiple_testing",
        "Explain why testing many hypotheses simultaneously inflates false-positive discoveries:\n",
    ),
    (
        "stats_regression_to_mean",
        "Explain why extreme initial measurements tend to move closer to the population average on retesting:\n",
    ),
)


def check_free_ssd_gib(min_gib: float = 165.0) -> float:
    stat = os.statvfs("/private/tmp")
    free_gib = float(stat.f_bavail * stat.f_frsize) / float(1024**3)
    if free_gib < min_gib:
        raise RuntimeError(
            f"Free SSD {free_gib:.3f} GiB fell below floor {min_gib:.3f} GiB"
        )
    return round(free_gib, 3)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    arr = tensor.detach().cpu().contiguous()
    raw = arr.view(torch.uint8).numpy().tobytes()
    h = hashlib.sha256()
    h.update(f"{arr.dtype}:{tuple(arr.shape)}:".encode("ascii"))
    h.update(raw)
    return h.hexdigest()


def compute_checkpoint_manifest(ckpt_dir: Path) -> dict[str, Any]:
    """Hash every .safetensors file and compute an aggregate deterministic tensor manifest digest."""
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    st_files = sorted(ckpt_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"Missing .safetensors in {ckpt_dir}")

    shard_hashes: dict[str, str] = {}
    tensor_digests: dict[str, str] = {}
    total_params = 0
    total_bytes = 0
    for st in st_files:
        shard_hashes[st.name] = sha256_file(st)
        total_bytes += st.stat().st_size
        sd = load_file(str(st), device="cpu")
        for k in sorted(sd.keys()):
            t = sd[k]
            total_params += int(t.numel())
            tensor_digests[k] = tensor_sha256(t)
        del sd

    manifest_blob = json.dumps(tensor_digests, sort_keys=True).encode("ascii")
    aggregate_tensor_sha = hashlib.sha256(manifest_blob).hexdigest()
    return {
        "model_type": str(cfg.get("model_type", "unknown")),
        "architectures": cfg.get("architectures", []),
        "vocab_size": int(cfg["vocab_size"]),
        "hidden_size": int(cfg["hidden_size"]),
        "intermediate_size": int(cfg.get("intermediate_size", 0)),
        "num_hidden_layers": int(cfg["num_hidden_layers"]),
        "num_attention_heads": int(cfg.get("num_attention_heads", 0)),
        "num_key_value_heads": int(cfg.get("num_key_value_heads", 0)),
        "exact_parameter_count": total_params,
        "safetensors_total_bytes": total_bytes,
        "safetensors_sha256": shard_hashes,
        "tensor_count": len(tensor_digests),
        "aggregate_tensor_manifest_sha256": aggregate_tensor_sha,
    }


def build_variable_offset_induction_suite(
    tokenizer: Any,
    *,
    num_sequences: int = 256,
    delta_min: int = 11,
    delta_max: int = 47,
    seed: int = 20261220,
) -> list[dict[str, Any]]:
    """Build N=256 unique variable-offset (Delta in [11, 47]) associative induction items with 1-gram foils."""
    valid_words: list[tuple[str, int]] = []
    for w in CANDIDATE_SINGLE_TOKEN_WORDS:
        ids = tokenizer.encode(" " + w, add_special_tokens=False)
        if len(ids) == 1:
            valid_words.append((w, int(ids[0])))
    if len(valid_words) < 48:
        raise RuntimeError(
            f"Insufficient single-token words ({len(valid_words)}) for tokenizer"
        )

    rng = random.Random(seed)
    seen_prompts: set[str] = set()
    items: list[dict[str, Any]] = []

    anchor_ids = tokenizer.encode("Log:", add_special_tokens=False)
    if not anchor_ids:
        raise RuntimeError("Tokenizer returned empty encoding for prefix anchor")

    attempt = 0
    while len(items) < num_sequences:
        attempt += 1
        if attempt > num_sequences * 40:
            raise RuntimeError("Could not build unique variable-offset induction suite")

        idx = len(items)
        # Stratify Delta uniformly across [11, 47] (37 distinct offsets, none equal to 8)
        delta = delta_min + (
            (idx * 17 + rng.randint(0, 3)) % (delta_max - delta_min + 1)
        )
        assert delta_min <= delta <= delta_max and delta != 8

        total_body_words = delta + rng.randint(18, 28)
        include_b_foil = (idx % 2) == 1
        foil_after_target = ((idx // 2) % 2) == 1

        chosen = rng.sample(valid_words, 6 + min(42, total_body_words))
        (
            (w_a, id_a),
            (w_b, id_b),
            (w_c, id_c),
            (w_x, id_x),
            (w_y, _id_y),
            (w_z, id_z),
        ) = chosen[:6]
        fillers = chosen[6:]

        # Build body word list of length total_body_words ending in [..., A, B]
        # Target triple [A, B, C] placed so C is at index (total_body_words - delta),
        # i.e. A at (total_body_words - delta - 2), B at (total_body_words - delta - 1), C at (total_body_words - delta).
        body_len = total_body_words + 2
        words: list[str] = [fillers[p % len(fillers)][0] for p in range(body_len)]
        # Make filler positions cycle cleanly without adjacent duplicates or target collisions
        for p in range(body_len):
            words[p] = fillers[(p * 7 + idx) % len(fillers)][0]

        t_pos = body_len - 2 - delta
        if t_pos < 4:
            continue
        words[t_pos] = w_a
        words[t_pos + 1] = w_b
        words[t_pos + 2] = w_c

        # Place conflicting 1-gram A-foil [A, X] without overlapping [t_pos - 1 .. t_pos + 3] or tail
        if foil_after_target and (t_pos + 5) <= (body_len - 6):
            a_foil_pos = rng.randint(t_pos + 4, body_len - 6)
        else:
            if t_pos < 6:
                continue
            a_foil_pos = rng.randint(1, t_pos - 3)
        words[a_foil_pos] = w_a
        words[a_foil_pos + 1] = w_x

        b_foil_pos: int | None = None
        if include_b_foil:
            # Find a non-overlapping 3-slot window for [Y, B, Z]
            candidates_b = [
                pos
                for pos in range(1, body_len - 6)
                if abs(pos - t_pos) >= 4 and abs(pos - a_foil_pos) >= 3
            ]
            if not candidates_b:
                continue
            b_foil_pos = rng.choice(candidates_b)
            words[b_foil_pos] = w_y
            words[b_foil_pos + 1] = w_b
            words[b_foil_pos + 2] = w_z

        words[body_len - 2] = w_a
        words[body_len - 1] = w_b

        prompt = "Log: " + " ".join(words)
        if prompt in seen_prompts:
            continue

        full_ids = tokenizer.encode(prompt, add_special_tokens=False)
        # Verify exact single-token alignment at the tail and lag Delta
        if (
            full_ids[-2] != id_a
            or full_ids[-1] != id_b
            or full_ids[-2 - delta] != id_a
            or full_ids[-1 - delta] != id_b
            or full_ids[-delta] != id_c
        ):
            continue

        fixed_lag8_word = words[body_len - 8]
        seen_prompts.add(prompt)
        items.append(
            {
                "item_id": idx,
                "prompt": prompt,
                "delta_tokens": delta,
                "include_b_foil": include_b_foil,
                "a_foil_more_recent": bool(a_foil_pos > t_pos),
                "target_word": w_c,
                "target_token_id": id_c,
                "a_foil_word": w_x,
                "a_foil_token_id": id_x,
                "b_foil_word": w_z if include_b_foil else None,
                "b_foil_token_id": id_z if include_b_foil else None,
                "fixed_lag8_word": fixed_lag8_word,
            }
        )

    assert len(seen_prompts) == num_sequences
    return items


def _normalize_first_word(text: str) -> str:
    tokens = text.strip().split()
    if not tokens:
        return ""
    return re.sub(r"[^A-Za-z0-9]", "", tokens[0]).lower()


def _compute_4gram_rep_rate(token_ids: list[int]) -> float:
    if len(token_ids) < 4:
        return 0.0
    ngrams = [tuple(token_ids[i : i + 4]) for i in range(len(token_ids) - 3)]
    return 1.0 - (float(len(set(ngrams))) / float(len(ngrams)))


def run_induction_and_fluency_suites(
    checkpoint_dir: Path,
    device_str: str = "mps",
    dtype_str: str = "auto",
) -> dict[str, Any]:
    """Run Suite B (N=256 variable-offset induction) and Suite C (N=64 non-degenerate generation)."""
    device = torch.device(
        device_str
        if (device_str != "mps" or torch.backends.mps.is_available())
        else "cpu"
    )
    torch_dtype: torch.dtype | str
    if device.type == "cpu":
        torch_dtype = torch.float32
    elif dtype_str == "bfloat16":
        torch_dtype = torch.bfloat16
    elif dtype_str == "float16":
        torch_dtype = torch.float16
    else:
        torch_dtype = "auto"

    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint_dir), trust_remote_code=False
    )
    model = (
        AutoModelForCausalLM.from_pretrained(
            str(checkpoint_dir),
            dtype=torch_dtype,
            low_cpu_mem_usage=False,
            trust_remote_code=False,
        )
        .to(device)
        .eval()
    )

    try:
        # Suite B: N=256 variable-offset associative induction
        ind_items = build_variable_offset_induction_suite(tokenizer, num_sequences=256)
        prompts_blob = "\n".join(it["prompt"] for it in ind_items).encode("utf-8")
        ind_suite_sha256 = hashlib.sha256(prompts_blob).hexdigest()

        ind_bits: list[int] = []
        a_foil_hits = 0
        b_foil_hits = 0
        b_foil_total = 0
        lag8_hits = 0
        no_b_foil_hits = 0
        no_b_foil_total = 0
        with_b_foil_correct = 0

        # Evaluate exact greedy argmax next-token prediction (+ 2-token decoded word fallback)
        with torch.no_grad():
            for it in ind_items:
                inp = tokenizer.encode(
                    it["prompt"], return_tensors="pt", add_special_tokens=False
                ).to(device)
                logits = model(input_ids=inp).logits[0, -1].float()
                pred_id = int(torch.argmax(logits).item())
                pred_str = _normalize_first_word(
                    str(tokenizer.decode([pred_id], skip_special_tokens=True))
                )

                is_hit = int(
                    pred_id == int(it["target_token_id"])
                    or pred_str == str(it["target_word"]).lower()
                )
                ind_bits.append(is_hit)

                if (
                    pred_id == int(it["a_foil_token_id"])
                    or pred_str == str(it["a_foil_word"]).lower()
                ):
                    a_foil_hits += 1
                if pred_str == str(it["fixed_lag8_word"]).lower() and not is_hit:
                    lag8_hits += 1
                if bool(it["include_b_foil"]):
                    b_foil_total += 1
                    with_b_foil_correct += is_hit
                    if it["b_foil_token_id"] is not None and (
                        pred_id == int(it["b_foil_token_id"])
                        or pred_str == str(it["b_foil_word"]).lower()
                    ):
                        b_foil_hits += 1
                else:
                    no_b_foil_total += 1
                    no_b_foil_hits += is_hit

        ind_summary = summarize_binomial_metric(ind_bits, fixed_chance=0.0)
        ind_summary.update(
            {
                "suite_prompts_sha256": ind_suite_sha256,
                "unique_prompt_count": len(ind_items),
                "delta_min": min(int(it["delta_tokens"]) for it in ind_items),
                "delta_max": max(int(it["delta_tokens"]) for it in ind_items),
                "a_only_stratum_acc": round(
                    float(no_b_foil_hits) / float(max(1, no_b_foil_total)), 6
                ),
                "ab_joint_foil_stratum_acc": round(
                    float(with_b_foil_correct) / float(max(1, b_foil_total)), 6
                ),
                "a_foil_error_rate": round(
                    float(a_foil_hits) / float(len(ind_items)), 6
                ),
                "b_foil_error_rate_on_b_stratum": round(
                    float(b_foil_hits) / float(max(1, b_foil_total)), 6
                ),
                "fixed_lag8_copy_error_rate": round(
                    float(lag8_hits) / float(len(ind_items)), 6
                ),
            }
        )

        # Suite C: N=64 unseen non-degenerate open-ended generation gate
        assert len(UNSEEN_64_TOPIC_PROMPTS) == 64
        assert len({t for t, _ in UNSEEN_64_TOPIC_PROMPTS}) == 64
        eos_id = tokenizer.eos_token_id

        empty_ws_count = 0
        premature_eos_lt8_count = 0
        rep_4gram_collapse_count = 0
        surviving_bits: list[int] = []
        rep_rates: list[float] = []
        eos_hits = 0
        sample_outputs: list[dict[str, Any]] = []

        with torch.no_grad():
            for p_idx, (topic_id, prompt_text) in enumerate(UNSEEN_64_TOPIC_PROMPTS):
                inp = tokenizer.encode(
                    prompt_text, return_tensors="pt", add_special_tokens=False
                ).to(device)
                attn_mask = torch.ones_like(inp)
                in_len = int(inp.shape[1])
                gen_out = model.generate(
                    input_ids=inp,
                    attention_mask=attn_mask,
                    max_new_tokens=128,
                    do_sample=False,
                    pad_token_id=int(eos_id if eos_id is not None else 0),
                )
                raw_new = [int(t) for t in gen_out[0, in_len:].tolist()]
                hit_eos = False
                trimmed: list[int] = []
                for tid in raw_new:
                    if eos_id is not None and tid == int(eos_id):
                        hit_eos = True
                        break
                    trimmed.append(tid)
                if hit_eos:
                    eos_hits += 1

                gen_text = str(tokenizer.decode(trimmed, skip_special_tokens=True))
                rep_4 = _compute_4gram_rep_rate(trimmed)
                rep_rates.append(rep_4)

                is_empty = len(gen_text.strip()) == 0
                is_premature = (not is_empty) and hit_eos and (len(trimmed) < 8)
                is_rep_collapse = rep_4 >= 0.25
                if is_empty:
                    empty_ws_count += 1
                if is_premature:
                    premature_eos_lt8_count += 1
                if is_rep_collapse:
                    rep_4gram_collapse_count += 1

                survived = int(
                    (not is_empty)
                    and (not is_premature)
                    and (not is_rep_collapse)
                    and (len(trimmed) >= 8)
                )
                surviving_bits.append(survived)

                if p_idx % 8 == 0:
                    sample_outputs.append(
                        {
                            "topic_id": topic_id,
                            "generated_tokens": len(trimmed),
                            "hit_eos": hit_eos,
                            "rep_4gram_rate": round(rep_4, 4),
                            "survived_gate": bool(survived),
                            "completion_preview": gen_text[:240],
                        }
                    )

        gen_summary = summarize_binomial_metric(surviving_bits)
        gen_summary.update(
            {
                "empty_or_whitespace_count": empty_ws_count,
                "premature_eos_lt8_count": premature_eos_lt8_count,
                "rep_4gram_collapse_count": rep_4gram_collapse_count,
                "surviving_non_degenerate_count": sum(surviving_bits),
                "eos_stop_rate": round(float(eos_hits) / 64.0, 6),
                "mean_rep_4gram_rate": round(sum(rep_rates) / float(len(rep_rates)), 6),
                "representative_samples": sample_outputs,
            }
        )

        return {
            "variable_offset_induction_256": ind_summary,
            "variable_offset_induction_bitstring": "".join(str(b) for b in ind_bits),
            "open_ended_non_degenerate_64": gen_summary,
            "open_ended_non_degenerate_bitstring": "".join(
                str(b) for b in surviving_bits
            ),
        }
    finally:
        del model
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        gc.collect()


def _parse_lm_eval_outputs(eval_out_dir: Path) -> dict[str, Any]:
    results_files = sorted(eval_out_dir.rglob("results_*.json"))
    if not results_files:
        raise FileNotFoundError(f"No results_*.json produced under {eval_out_dir}")
    res_path = results_files[-1]
    res_json = json.loads(res_path.read_text(encoding="utf-8"))
    raw_results = res_json["results"]

    sample_files = sorted(eval_out_dir.rglob("samples_*.jsonl"))
    sample_digests: dict[str, str] = {}
    task_summaries: dict[str, Any] = {}
    bitvectors: dict[str, str] = {}
    wikitext_docs: dict[str, Any] | None = None

    for sf in sample_files:
        sample_digests[sf.name] = sha256_file(sf)
        with sf.open("rb") as f_in:
            rows = [json.loads(raw_line) for raw_line in f_in if raw_line.strip()]
        rows.sort(key=lambda r: int(r.get("doc_id", 0)))

        if "samples_wikitext_" in sf.name:
            lls: list[float] = []
            words: list[int] = []
            nbytes: list[int] = []
            for r in rows:
                bp = r["byte_perplexity"]
                wp = r["word_perplexity"]
                lls.append(float(bp[0]))
                nbytes.append(int(bp[1]))
                words.append(int(wp[1]))
            byte_boot = bootstrap_document_perplexity_ci(
                lls, nbytes, num_resamples=2000, seed=20261221
            )
            word_boot = bootstrap_document_perplexity_ci(
                lls, words, num_resamples=2000, seed=20261221
            )
            wikitext_docs = {
                "doc_count": len(rows),
                "doc_loglikelihoods": [round(v, 6) for v in lls],
                "doc_words": words,
                "doc_bytes": nbytes,
            }
            wt_up = raw_results.get("wikitext", {})
            task_summaries["wikitext"] = {
                "upstream_word_perplexity": wt_up.get("word_perplexity,none"),
                "upstream_byte_perplexity": wt_up.get("byte_perplexity,none"),
                "upstream_bits_per_byte": wt_up.get("bits_per_byte,none"),
                "byte_perplexity_bootstrap": byte_boot,
                "word_perplexity_bootstrap": word_boot,
            }

        elif any(
            f"samples_{tname}_" in sf.name
            for tname in ("arc_challenge", "arc_easy", "piqa", "hellaswag")
        ):
            tname = next(
                t
                for t in ("arc_challenge", "arc_easy", "piqa", "hellaswag")
                if f"samples_{t}_" in sf.name
            )
            bits_norm = [round(float(r["acc_norm"])) for r in rows]
            bits_raw = [round(float(r["acc"])) for r in rows]
            choice_counts: list[int] | None = None
            fixed_chance: float | None = None
            if tname in ("arc_challenge", "arc_easy"):
                choice_counts = [len(r["doc"]["choices"]["text"]) for r in rows]
            elif tname == "piqa":
                fixed_chance = 0.5
            elif tname == "hellaswag":
                fixed_chance = 0.25

            norm_stat = summarize_binomial_metric(
                bits_norm, choice_counts=choice_counts, fixed_chance=fixed_chance
            )
            raw_stat = summarize_binomial_metric(
                bits_raw, choice_counts=choice_counts, fixed_chance=fixed_chance
            )
            up = raw_results.get(tname, {})
            task_summaries[tname] = {
                "primary_metric": "acc_norm",
                "upstream_acc_norm": up.get("acc_norm,none"),
                "upstream_acc_norm_stderr": up.get("acc_norm_stderr,none"),
                "upstream_acc": up.get("acc,none"),
                "upstream_acc_stderr": up.get("acc_stderr,none"),
                "acc_norm_stats": norm_stat,
                "acc_stats": raw_stat,
            }
            bitvectors[tname] = "".join(str(b) for b in bits_norm)
            bitvectors[f"{tname}_acc_raw"] = "".join(str(b) for b in bits_raw)

        elif "samples_gsm8k_" in sf.name:
            by_filter: dict[str, list[dict[str, Any]]] = {}
            for r in rows:
                f_name = str(r.get("filter", "flexible-extract"))
                by_filter.setdefault(f_name, []).append(r)
            g_entry = task_summaries.setdefault(
                "gsm8k",
                {
                    "primary_metric": "exact_match,flexible-extract",
                    "upstream": raw_results.get("gsm8k", {}),
                    "filters": {},
                },
            )
            for filt_tag, f_rows in sorted(by_filter.items()):
                f_rows.sort(key=lambda r: int(r.get("doc_id", 0)))
                bits_em = [round(float(r["exact_match"])) for r in f_rows]
                em_stat = summarize_binomial_metric(bits_em, fixed_chance=0.0)
                g_entry["filters"][filt_tag] = em_stat
                if "flexible" in filt_tag:
                    bitvectors["gsm8k"] = "".join(str(b) for b in bits_em)
                else:
                    bitvectors[f"gsm8k_{filt_tag.replace('-', '_')}"] = "".join(
                        str(b) for b in bits_em
                    )

    return {
        "lm_eval_git_hash": res_json.get("git_hash"),
        "lm_eval_raw_results": raw_results,
        "raw_samples_sha256_before_cleanup": sample_digests,
        "tasks": task_summaries,
        "bitvectors": bitvectors,
        "wikitext_documents": wikitext_docs,
    }


def run_upstream_lm_eval(
    checkpoint_dir: Path,
    tasks_csv: str,
    ephemeral_out_dir: Path,
    *,
    device: str = "mps",
    dtype: str = "auto",
    batch_size: str = "64",
) -> tuple[dict[str, Any], float]:
    """Execute unmodified python -m lm_eval and distill item-level outcomes."""
    if ephemeral_out_dir.exists():
        shutil.rmtree(ephemeral_out_dir)
    ephemeral_out_dir.mkdir(parents=True, exist_ok=True)

    model_args = f"pretrained={checkpoint_dir},dtype={dtype},trust_remote_code=False"
    cmd = [
        sys.executable,
        "-m",
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        model_args,
        "--tasks",
        tasks_csv,
        "--device",
        device,
        "--batch_size",
        batch_size,
        "--output_path",
        str(ephemeral_out_dir),
        "--log_samples",
    ]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        elapsed = round(time.monotonic() - t0, 3)
        if proc.returncode != 0:
            raise RuntimeError(
                f"lm_eval failed ({proc.returncode}) on {tasks_csv}:\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-3000:]}"
            )
        parsed = _parse_lm_eval_outputs(ephemeral_out_dir)
        return parsed, elapsed
    finally:
        shutil.rmtree(ephemeral_out_dir, ignore_errors=True)


def evaluate_single_checkpoint(
    model_id: str,
    category: str,
    checkpoint_dir: Path,
    output_receipt_path: Path,
    *,
    tasks_csv: str = "wikitext,arc_challenge,arc_easy,piqa,hellaswag",
    run_gsm8k: bool = True,
    gsm8k_skip_reason: str | None = None,
    device: str = "mps",
    dtype: str = "auto",
    batch_size: str = "64",
    wikitext_batch_size: str = "4",
    gsm8k_batch_size: str = "64",
    ephemeral_eval_root: Path = Path("/private/tmp/muat-stage2-ckpt/lm_eval_tmp"),
    extra_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full Stage-2 confirmatory battery on a single checkpoint and write compact receipt."""
    if output_receipt_path.exists():
        raise FileExistsError(
            f"Single-use Stage-2 confirmatory receipt lock: {output_receipt_path} already exists"
        )
    free_entry = check_free_ssd_gib(165.0)
    t_total = time.monotonic()
    ckpt_manifest = compute_checkpoint_manifest(checkpoint_dir)

    requested_tasks = [t.strip() for t in tasks_csv.split(",") if t.strip()]
    tasks_out: dict[str, Any] = {}
    bitvectors_out: dict[str, str] = {}
    raw_samples_sha: dict[str, str] = {}
    raw_results_out: dict[str, Any] = {}
    wikitext_docs: dict[str, Any] | None = None
    core_sec = 0.0

    if "wikitext" in requested_tasks:
        wt_parsed, wt_sec = run_upstream_lm_eval(
            checkpoint_dir=checkpoint_dir,
            tasks_csv="wikitext",
            ephemeral_out_dir=ephemeral_eval_root / f"{model_id}_wikitext",
            device=device,
            dtype=dtype,
            batch_size=wikitext_batch_size,
        )
        core_sec = round(core_sec + wt_sec, 3)
        tasks_out.update(wt_parsed["tasks"])
        bitvectors_out.update(wt_parsed["bitvectors"])
        raw_samples_sha.update(wt_parsed["raw_samples_sha256_before_cleanup"])
        raw_results_out.update(wt_parsed["lm_eval_raw_results"])
        wikitext_docs = wt_parsed["wikitext_documents"]

    mc_tasks = [t for t in requested_tasks if t != "wikitext"]
    if mc_tasks:
        mc_parsed, mc_sec = run_upstream_lm_eval(
            checkpoint_dir=checkpoint_dir,
            tasks_csv=",".join(mc_tasks),
            ephemeral_out_dir=ephemeral_eval_root / f"{model_id}_mc",
            device=device,
            dtype=dtype,
            batch_size=batch_size,
        )
        core_sec = round(core_sec + mc_sec, 3)
        tasks_out.update(mc_parsed["tasks"])
        bitvectors_out.update(mc_parsed["bitvectors"])
        raw_samples_sha.update(mc_parsed["raw_samples_sha256_before_cleanup"])
        raw_results_out.update(mc_parsed["lm_eval_raw_results"])

    gsm8k_sec: float | None = None

    if run_gsm8k:
        gsm8k_status = "EVALUATED_FULL_N1319"
        gsm_parsed, gsm8k_sec = run_upstream_lm_eval(
            checkpoint_dir=checkpoint_dir,
            tasks_csv="gsm8k",
            ephemeral_out_dir=ephemeral_eval_root / f"{model_id}_gsm8k",
            device=device,
            dtype=dtype,
            batch_size=gsm8k_batch_size,
        )
        tasks_out.update(gsm_parsed["tasks"])
        if "gsm8k" in tasks_out and isinstance(tasks_out["gsm8k"], dict):
            tasks_out["gsm8k"]["gsm8k_status"] = gsm8k_status
        bitvectors_out.update(gsm_parsed["bitvectors"])
        raw_samples_sha.update(gsm_parsed["raw_samples_sha256_before_cleanup"])
        raw_results_out.update(gsm_parsed["lm_eval_raw_results"])
    else:
        gsm8k_status = gsm8k_skip_reason or "EXCLUDED_PREREGISTERED_NON_EOS_COLLAPSE"
        tasks_out["gsm8k"] = {
            "status": gsm8k_status,
            "gsm8k_status": gsm8k_status,
        }

    ind_flu = run_induction_and_fluency_suites(
        checkpoint_dir=checkpoint_dir,
        device_str=device,
        dtype_str=dtype,
    )
    tasks_out["variable_offset_induction_256"] = ind_flu[
        "variable_offset_induction_256"
    ]
    tasks_out["open_ended_non_degenerate_64"] = ind_flu["open_ended_non_degenerate_64"]
    bitvectors_out["variable_offset_induction_256"] = ind_flu[
        "variable_offset_induction_bitstring"
    ]
    bitvectors_out["open_ended_non_degenerate_64"] = ind_flu[
        "open_ended_non_degenerate_bitstring"
    ]

    free_exit = check_free_ssd_gib(165.0)
    receipt: dict[str, Any] = {
        "model_id": model_id,
        "category": category,
        "gsm8k_status": gsm8k_status,
        "harness": {
            "lm_eval_version": "0.4.13",
            "device": device,
            "dtype": dtype,
            "wikitext_batch_size": wikitext_batch_size,
            "core_batch_size": batch_size,
            "gsm8k_batch_size": gsm8k_batch_size if run_gsm8k else None,
            "core_wall_clock_sec": core_sec,
            "gsm8k_wall_clock_sec": gsm8k_sec,
            "total_wall_clock_sec": round(time.monotonic() - t_total, 3),
        },
        "disk_free_gib": {
            "entry": free_entry,
            "exit": free_exit,
        },
        "checkpoint_manifest": ckpt_manifest,
        "provenance": extra_provenance or {},
        "tasks": tasks_out,
        "lm_eval_raw_results": raw_results_out,
        "raw_samples_sha256_before_cleanup": raw_samples_sha,
        "wikitext_documents": wikitext_docs,
        "item_bitvectors": bitvectors_out,
    }
    output_receipt_path.parent.mkdir(parents=True, exist_ok=True)
    output_receipt_path.write_text(
        json.dumps(receipt, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run single-use Stage-2 evaluation on one checkpoint."
    )
    parser.add_argument("--model-id", type=str, required=True)
    parser.add_argument("--category", type=str, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--tasks",
        type=str,
        default="wikitext,arc_challenge,arc_easy,piqa,hellaswag",
    )
    parser.add_argument("--skip-gsm8k", action="store_true")
    parser.add_argument("--gsm8k-skip-reason", type=str, default=None)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--batch-size", type=str, default="64")
    parser.add_argument("--wikitext-batch-size", type=str, default="4")
    parser.add_argument("--gsm8k-batch-size", type=str, default="64")
    parser.add_argument("--provenance-json", type=Path, default=None)
    args = parser.parse_args()

    extra_prov: dict[str, Any] | None = None
    if args.provenance_json is not None and args.provenance_json.is_file():
        extra_prov = json.loads(args.provenance_json.read_text(encoding="utf-8"))

    evaluate_single_checkpoint(
        model_id=args.model_id,
        category=args.category,
        checkpoint_dir=args.checkpoint_dir,
        output_receipt_path=args.output,
        tasks_csv=args.tasks,
        run_gsm8k=not args.skip_gsm8k,
        gsm8k_skip_reason=args.gsm8k_skip_reason,
        device=args.device,
        dtype=args.dtype,
        batch_size=args.batch_size,
        wikitext_batch_size=args.wikitext_batch_size,
        gsm8k_batch_size=args.gsm8k_batch_size,
        extra_provenance=extra_prov,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
