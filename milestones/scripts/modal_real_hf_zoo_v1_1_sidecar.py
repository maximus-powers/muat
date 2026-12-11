"""Off-Pi Modal CPU Eligibility Sidecar & Bounded Prospective Pilot Manifest (`v1.1`).

Preserves `real_hf_zoo_100k_10m_census.json` (`ffd63f5d...`, 116 raw links) untouched
and runs a deterministic CPU-only module, lineage, PEFT, and split audit producing:
  1. `milestones/06_empirical_and_open_llms/real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json`
  2. `milestones/06_empirical_and_open_llms/real_hf_zoo_pilot_manifest_v1_1.json`

Addresses all 5 Astra pre-GPU review items + Max's Option A1, Quantized-Subject Training
Efficiency, and Sparse-to-Dense (`B = 1..10`) Multi-Behavior Superposition refinements.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import modal

_THIS_FILE = Path(__file__).resolve()
REPO_ROOT = (
    _THIS_FILE.parents[2]
    if len(_THIS_FILE.parents) > 2 and (_THIS_FILE.parents[2] / "milestones").exists()
    else Path("/workspace/muat")
)

PINNED_CENSUS_V1_SHA256 = (
    "ffd63f5dc67ebbe277d73a3c2c60266e4abadfe498f740b9dbb311c9fe90bf30"
)
HARD_UNIQUE_PARAM_CEILING = 10_000_000
SIDECAR_CPU_TIMEOUT_SEC = 240
SIDECAR_CPU_RATE_USD_PER_HR = 0.40
SIDECAR_STUDY_ID = "real_zoo_census"
SIDECAR_STUDY_SUBCAP_USD = 0.45

# Corrected head pattern: matches root/final readout heads ONLY (never GPT-Neo `mlp.c_fc`!)
STRICT_HEAD_KEY_RE = re.compile(
    r"(^classifier\.|^lm_head\.|^head\.|^fc\.|^score\.|\.classifier\.|^cls\.predictions\.)",
    re.IGNORECASE,
)

EXPLICIT_QUARANTINED_CHILD_IDS: dict[str, str] = {
    "h2oai/llama2-0b-unit-test": "QUARANTINED_UNIT_TEST_FIXTURE",
    "samoline/f264b653-31cc-4bb8-847a-2092ec8b1d74": "QUARANTINED_UNPROVEN_UUID_TEST_LORA",
    "samoline/testest_83894893789457": "QUARANTINED_UNPROVEN_TEST_LORA",
    "samoline/test_dpo_83894893789453": "QUARANTINED_UNPROVEN_TEST_LORA",
    "samoline/test_dpo_83894893789460": "QUARANTINED_UNPROVEN_TEST_LORA",
    "timm/tf_mobilenetv3_small_075.in1k": "QUARANTINED_SEPARATE_TF_PRETRAINING_PORT_LOW_COS",
}

EXPLICIT_QUARANTINED_PARENT_IDS: dict[str, str] = {
    "MaxJeblick/llama2-0b-unit-test": "QUARANTINED_UNIT_TEST_FIXTURE",
    "SamSec007/phishbyte": "QUARANTINED_NON_TRANSFORMER_FEATURE_CLASSIFIER_PHI_SUBSTRING",
}

STANDALONE_CIFAR_ARCH_TARGETS: list[dict[str, Any]] = [
    {
        "arch_name": "cifar10_resnet20",
        "num_classes": 10,
        "topology": "V_classical_res_fire_cnn",
        "width_group": "resnet20_d64",
    },
    {
        "arch_name": "cifar100_resnet20",
        "num_classes": 100,
        "topology": "V_classical_res_fire_cnn",
        "width_group": "resnet20_d64",
    },
    {
        "arch_name": "cifar100_resnet56",
        "num_classes": 100,
        "topology": "V_classical_res_fire_cnn",
        "width_group": "resnet56_d64",
    },
    {
        "arch_name": "cifar100_shufflenetv2_x0_5",
        "num_classes": 100,
        "topology": "V_classical_res_fire_cnn",
        "width_group": "shufflenetv2_width_0p5x",
    },
    {
        "arch_name": "cifar100_shufflenetv2_x1_0",
        "num_classes": 100,
        "topology": "V_classical_res_fire_cnn",
        "width_group": "shufflenetv2_width_1p0x",
    },
    {
        "arch_name": "cifar100_mobilenetv2_x0_5",
        "num_classes": 100,
        "topology": "V_mbconv_mobilenet",
        "width_group": "mobilenetv2_width_0p5x",
    },
    {
        "arch_name": "cifar100_mobilenetv2_x1_0",
        "num_classes": 100,
        "topology": "V_mbconv_mobilenet",
        "width_group": "mobilenetv2_width_1p0x",
    },
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "huggingface_hub>=0.26.0",
        "numpy>=1.26.4",
        "peft>=0.13.0",
        "safetensors>=0.4.5",
        "timm>=1.0.11",
        "torch>=2.6.0",
        "transformers>=4.46.0",
    )
    .add_local_dir(
        str(REPO_ROOT / "model_zoo" / "muat_lib"),
        remote_path="/workspace/muat/model_zoo/muat_lib",
        ignore=["**/__pycache__", "**/*.pyc", "**/related_works/**/*.pdf"],
    )
    .add_local_file(
        str(
            REPO_ROOT
            / "milestones"
            / "06_empirical_and_open_llms"
            / "real_hf_zoo_100k_10m_census.json"
        ),
        remote_path="/workspace/muat/milestones/06_empirical_and_open_llms/real_hf_zoo_100k_10m_census.json",
    )
)

app = modal.App("muat-real-hf-zoo-cpu-census", image=image)


def assign_bucket(n_params: int) -> str:
    """Assign strict size bucket from verified unique storage parameters."""
    if n_params < 100_000:
        return "EXCLUDED_UNDER_100K"
    if n_params <= 1_000_000:
        return "100K_to_1M"
    if n_params <= 5_000_000:
        return "1M_to_5M"
    if n_params <= HARD_UNIQUE_PARAM_CEILING:
        return "5M_to_10M"
    return "EXCLUDED_OVER_10M_CAP"


@app.function(
    cpu=4.0,
    memory=16384,
    timeout=SIDECAR_CPU_TIMEOUT_SEC,
    secrets=[modal.Secret.from_name("zeno-hf-token")],
)
def build_v1_1_sidecar_and_pilot_manifest_remote() -> dict[str, Any]:
    """Run strict CPU module, tied-storage, PEFT, and lineage audit on Modal CPU."""
    import urllib.request

    import torch
    import transformers
    from huggingface_hub import hf_hub_download
    from peft import PeftModel

    t0 = time.time()
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or None
    )

    census_path = Path(
        "/workspace/muat/milestones/06_empirical_and_open_llms/real_hf_zoo_100k_10m_census.json"
    )
    raw_bytes = census_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != PINNED_CENSUS_V1_SHA256:
        raise ValueError(
            f"Immutable census SHA mismatch: {actual_sha} != {PINNED_CENSUS_V1_SHA256}"
        )
    census = json.loads(raw_bytes.decode("utf-8"))

    def audit_real_cpu_module(repo_id: str, revision: str) -> dict[str, Any]:
        """Load actual PyTorch module on CPU (`trust_remote_code=False`) and audit storage pointers."""
        from safetensors.torch import load_file as load_safetensors_file

        try:
            cfg = transformers.AutoConfig.from_pretrained(
                repo_id, revision=revision, token=token, trust_remote_code=False
            )
        except Exception as cfg_exc:  # noqa: BLE001
            if "bert" in repo_id.lower():
                cfg = transformers.BertConfig.from_pretrained(
                    repo_id, revision=revision, token=token
                )
            else:
                # Custom non-AutoConfig state-dict repo (e.g. CarlosZamG/resnet-20-realwaste, 0 children)
                sd_obj: dict[str, Any] = {}
                weight_fname = None
                cand_probe_notes: list[str] = []
                for cand_name in ("model.safetensors", "pytorch_model.bin"):
                    try:
                        wp = hf_hub_download(
                            repo_id, cand_name, revision=revision, token=token
                        )
                        weight_fname = cand_name
                        if cand_name.endswith(".safetensors"):
                            sd_obj = load_safetensors_file(wp)
                        else:
                            sd_obj = torch.load(
                                wp, map_location="cpu", weights_only=True
                            )
                        break
                    except Exception as w_exc:  # noqa: BLE001
                        cand_probe_notes.append(f"{cand_name}:{type(w_exc).__name__}")
                float_params = 0
                buf_tensors: list[dict[str, Any]] = []
                for tk, tv in sd_obj.items():
                    if not isinstance(tv, torch.Tensor):
                        continue
                    if any(
                        b in tk
                        for b in ("running_mean", "running_var", "num_batches_tracked")
                    ) or not tv.is_floating_point():
                        buf_tensors.append(
                            {"name": tk, "dtype": str(tv.dtype), "numel": int(tv.numel())}
                        )
                    else:
                        float_params += int(tv.numel())
                return {
                    "repo_id": repo_id,
                    "revision": revision,
                    "cpu_load_status": (
                        f"custom_non_autoconfig_state_dict_verified:{type(cfg_exc).__name__}"
                    ),
                    "weight_file_inspected": weight_fname,
                    "unique_params_from_verified_state_dict": float_params,
                    "excluded_buffers_count": len(buf_tensors),
                    "excluded_buffers_sample": buf_tensors[:8],
                    "used_in_pilot": False,
                    "pilot_exclusion_reason": "ZERO_CHILDREN_CUSTOM_NON_AUTOCONFIG_WRAPPER",
                }

        mtype = str(getattr(cfg, "model_type", "") or "").lower()
        try:
            if mtype == "t5":
                mod = transformers.AutoModelForSeq2SeqLM.from_pretrained(
                    repo_id, revision=revision, token=token, trust_remote_code=False
                )
            elif mtype in ("gpt_neo", "gpt2", "llama"):
                mod = transformers.AutoModelForCausalLM.from_pretrained(
                    repo_id, revision=revision, token=token, trust_remote_code=False
                )
            elif mtype in ("bert", "albert", "electra", "roberta"):
                try:
                    mod = transformers.AutoModelForPreTraining.from_pretrained(
                        repo_id, revision=revision, token=token, trust_remote_code=False
                    )
                except Exception:  # noqa: BLE001
                    mod = transformers.AutoModel.from_pretrained(
                        repo_id, revision=revision, token=token, trust_remote_code=False
                    )
            else:
                mod = transformers.AutoModelForImageClassification.from_pretrained(
                    repo_id, revision=revision, token=token, trust_remote_code=False
                )
        except Exception:  # noqa: BLE001
            # Fallback for pytorch_model.bin-only standard configs using weights_only=True
            bin_p = hf_hub_download(
                repo_id, "pytorch_model.bin", revision=revision, token=token
            )
            raw_sd = torch.load(bin_p, map_location="cpu", weights_only=True)
            norm_sd = {
                k.replace(".LayerNorm.gamma", ".LayerNorm.weight").replace(
                    ".LayerNorm.beta", ".LayerNorm.bias"
                ): v
                for k, v in raw_sd.items()
            }
            if mtype in ("bert", "albert", "electra", "roberta"):
                try:
                    mod = transformers.AutoModelForPreTraining.from_config(cfg)
                except Exception:  # noqa: BLE001
                    mod = transformers.AutoModel.from_config(cfg)
            elif mtype in ("gpt_neo", "gpt2", "llama"):
                mod = transformers.AutoModelForCausalLM.from_config(cfg)
            else:
                mod = transformers.AutoModelForImageClassification.from_config(cfg)
            mod.load_state_dict(norm_sd, strict=False)
            if hasattr(mod, "tie_weights"):
                mod.tie_weights()
        mod.eval()

        ptr_to_names: dict[tuple[int, int, tuple[int, ...]], list[str]] = {}
        unique_total = 0
        emb_unique = 0
        head_unique = 0
        for name, p in mod.named_parameters(remove_duplicate=False):
            key = (
                int(p.untyped_storage().data_ptr()),
                int(p.storage_offset()),
                tuple(int(s) for s in p.shape),
            )
            if key not in ptr_to_names:
                ptr_to_names[key] = [name]
                cnt = int(p.numel())
                unique_total += cnt
                nl = name.lower()
                if any(
                    tok in nl
                    for tok in (
                        "embed",
                        "wte",
                        "wpe",
                        "shared.weight",
                        "pos_embed",
                        "cls_token",
                    )
                ):
                    emb_unique += cnt
                elif STRICT_HEAD_KEY_RE.search(name):
                    head_unique += cnt
            else:
                ptr_to_names[key].append(name)

        tied_groups = [names for names in ptr_to_names.values() if len(names) > 1]
        excluded_buffers = [
            {"name": bname, "dtype": str(b.dtype), "numel": int(b.numel())}
            for bname, b in mod.named_buffers(remove_duplicate=True)
        ]
        return {
            "repo_id": repo_id,
            "revision": revision,
            "cpu_module_class": type(mod).__name__,
            "model_type": mtype,
            "unique_params_by_data_ptr": unique_total,
            "embedding_unique_params_strict": emb_unique,
            "head_unique_params_strict": head_unique,
            "trunk_unique_params_strict": unique_total - emb_unique - head_unique,
            "tied_parameter_groups_by_data_ptr": tied_groups,
            "excluded_buffers_count": len(excluded_buffers),
            "excluded_buffers_sample": excluded_buffers[:8],
            "model_obj": mod,
        }

    # 1. Strict CPU module audits (T5 shared embeddings, TinyStories c_fc fix, ALBERT/ELECTRA, and previously-null roots)
    strict_cpu_targets: list[tuple[str, str]] = [
        ("google/t5-efficient-tiny", "3441d7e8bf3f89841f366d39452b95200416e4a9"),
    ]
    extra_roots_to_audit = {
        "roneneldan/TinyStories-1M",
        "roneneldan/TinyStories-3M",
        "ckiplab/albert-tiny-chinese",
        "bsu-slim/electra-tiny",
        "prajjwal1/bert-tiny",
        "google/bert_uncased_L-2_H-128_A-2",
    }
    null_arch_roots: list[tuple[str, str]] = []
    seen_audit_ids: set[str] = {"google/t5-efficient-tiny"}
    for pt in census["verified_parent_trees"]:
        pid = pt["parent_repo_id"]
        if pid in EXPLICIT_QUARANTINED_PARENT_IDS or pid in seen_audit_ids:
            continue
        if pt.get("instantiated_arch_class") is None or pid in extra_roots_to_audit:
            null_arch_roots.append((pid, pt["parent_revision"]))
            seen_audit_ids.add(pid)

    strict_module_audits: dict[str, dict[str, Any]] = {}
    cached_mods: dict[str, Any] = {}
    for rid, rev in [*strict_cpu_targets, *null_arch_roots]:
        try:
            aud = audit_real_cpu_module(rid, rev)
            if rid in ("prajjwal1/bert-tiny", "google/bert_uncased_L-2_H-128_A-2"):
                cached_mods[rid] = aud.pop("model_obj")
            else:
                aud.pop("model_obj", None)
            strict_module_audits[rid] = aud
        except Exception as exc:  # noqa: BLE001
            strict_module_audits[rid] = {
                "repo_id": rid,
                "revision": rev,
                "cpu_load_status": f"custom_checkpoint_state_dict_only:{type(exc).__name__}",
            }

    # Verify whether `prajjwal1/bert-tiny` and `google/bert_uncased_L-2_H-128_A-2` are exact weight ports
    bert_tiny_port_audit: dict[str, Any] = {}
    if (
        "prajjwal1/bert-tiny" in cached_mods
        and "google/bert_uncased_L-2_H-128_A-2" in cached_mods
    ):
        sd_a = dict(cached_mods["prajjwal1/bert-tiny"].named_parameters())
        sd_b = dict(cached_mods["google/bert_uncased_L-2_H-128_A-2"].named_parameters())
        shared_k = sorted(set(sd_a.keys()) & set(sd_b.keys()))
        max_diff = 0.0
        for k in shared_k:
            d = float(
                (sd_a[k].detach().float() - sd_b[k].detach().float())
                .abs()
                .max()
                .item()
            )
            max_diff = max(max_diff, d)
        bert_tiny_port_audit = {
            "repo_a": "prajjwal1/bert-tiny",
            "repo_b": "google/bert_uncased_L-2_H-128_A-2",
            "shared_parameter_tensors": len(shared_k),
            "max_abs_fp32_weight_diff": max_diff,
            "is_exact_weight_port": max_diff <= 1e-6,
            "lineage_grouping_rule": "GROUPED_AS_SINGLE_ROOT_LINEAGE_L_GOOGLE_BERT_L2_H128",
        }
    cached_mods.clear()

    # 2. Strict PEFT adapter verification (base revision, target axes, nonzero scaled BA, merge/reload parity)
    peft_deep_audits: list[dict[str, Any]] = []
    for pt in census["verified_parent_trees"]:
        pid = pt["parent_repo_id"]
        prev = pt["parent_revision"]
        for ch in pt["eligible_children"]:
            if ch["finetune_kind"] != "peft_lora_adapter":
                continue
            cid = ch["repo_id"]
            crev = ch["revision"]
            if cid in EXPLICIT_QUARANTINED_CHILD_IDS:
                peft_deep_audits.append(
                    {
                        "adapter_repo_id": cid,
                        "parent_repo_id": pid,
                        "status": EXPLICIT_QUARANTINED_CHILD_IDS[cid],
                        "eligible_for_pilot": False,
                    }
                )
                continue
            try:
                acfg_p = hf_hub_download(
                    cid, "adapter_config.json", revision=crev, token=token
                )
                acfg = json.loads(Path(acfg_p).read_text(encoding="utf-8"))
                # Detect if adapter saves a custom-sized classifier head (e.g. Food-101 101-way vs ImageNet 1000-way)
                from safetensors.torch import load_file as load_st_peft

                adapter_sd: dict[str, Any] = {}
                adapter_probe_notes: list[str] = []
                for aname in ("adapter_model.safetensors", "adapter_model.bin"):
                    try:
                        ap_path = hf_hub_download(
                            cid, aname, revision=crev, token=token
                        )
                        if aname.endswith(".safetensors"):
                            adapter_sd = load_st_peft(ap_path)
                        else:
                            adapter_sd = torch.load(
                                ap_path, map_location="cpu", weights_only=True
                            )
                        break
                    except Exception as a_exc:  # noqa: BLE001
                        adapter_probe_notes.append(f"{aname}:{type(a_exc).__name__}")
                detected_num_labels: int | None = None
                for ak, av in adapter_sd.items():
                    if (
                        isinstance(av, torch.Tensor)
                        and av.ndim == 2
                        and ak.endswith(("classifier.weight", "classifier.modules_to_save.default.weight"))
                        and "lora_" not in ak
                    ):
                        detected_num_labels = int(av.shape[0])
                        break

                base_kwargs: dict[str, Any] = {
                    "revision": prev,
                    "token": token,
                    "trust_remote_code": False,
                }
                if detected_num_labels is not None:
                    base_kwargs["num_labels"] = detected_num_labels
                    base_kwargs["ignore_mismatched_sizes"] = True
                else:
                    base_kwargs["ignore_mismatched_sizes"] = False

                base_mod = transformers.AutoModelForImageClassification.from_pretrained(
                    pid,
                    **base_kwargs,
                )
                base_mod.eval()
                peft_mod = PeftModel.from_pretrained(
                    base_mod, cid, revision=crev, is_trainable=False
                )
                peft_mod.eval()

                r_val = int(acfg.get("r", 1))
                alpha_val = float(acfg.get("lora_alpha", r_val))
                scale = alpha_val / max(1, r_val)

                sd_peft = peft_mod.state_dict()
                a_tensors = {
                    k.split(".lora_A.")[0]: v.detach().float()
                    for k, v in sd_peft.items()
                    if ".lora_A." in k
                }
                b_tensors = {
                    k.split(".lora_B.")[0]: v.detach().float()
                    for k, v in sd_peft.items()
                    if ".lora_B." in k
                }
                ba_norms: list[float] = []
                for mk, at in sorted(a_tensors.items()):
                    bt = b_tensors.get(mk)
                    if bt is not None and at.ndim == 2 and bt.ndim == 2:
                        ba = scale * (bt @ at)
                        ba_norms.append(float(torch.linalg.norm(ba).item()))

                torch.manual_seed(20261211)
                dummy_x = torch.randn(2, 3, 256, 256)
                with torch.no_grad():
                    out_unmerged = peft_mod(dummy_x).logits.detach().float()
                merged_mod = peft_mod.merge_and_unload()
                merged_mod.eval()
                with torch.no_grad():
                    out_merged = merged_mod(dummy_x).logits.detach().float()
                merge_max_diff = float((out_unmerged - out_merged).abs().max().item())
                merged_unique_params = sum(
                    int(p.numel())
                    for _n, p in merged_mod.named_parameters(remove_duplicate=True)
                )
                min_ba = min(ba_norms) if ba_norms else 0.0
                peft_ok = (
                    len(ba_norms) > 0
                    and min_ba > 1e-6
                    and merge_max_diff <= 1e-4
                    and merged_unique_params <= HARD_UNIQUE_PARAM_CEILING
                )
                peft_deep_audits.append(
                    {
                        "adapter_repo_id": cid,
                        "adapter_revision": crev,
                        "parent_repo_id": pid,
                        "parent_revision": prev,
                        "declared_base_model": acfg.get("base_model_name_or_path"),
                        "rank_r": r_val,
                        "lora_alpha": alpha_val,
                        "target_modules": acfg.get("target_modules"),
                        "verified_adapted_layers": len(ba_norms),
                        "min_scaled_ba_frob_norm": round(min_ba, 8),
                        "max_scaled_ba_frob_norm": round(
                            max(ba_norms) if ba_norms else 0.0, 8
                        ),
                        "merge_and_unload_max_logit_diff": round(merge_max_diff, 8),
                        "post_merge_unique_params": merged_unique_params,
                        "within_10m_post_merge": merged_unique_params
                        <= HARD_UNIQUE_PARAM_CEILING,
                        "eligible_for_pilot": peft_ok,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                peft_deep_audits.append(
                    {
                        "adapter_repo_id": cid,
                        "parent_repo_id": pid,
                        "status": f"peft_load_or_head_mismatch:{type(exc).__name__}",
                        "eligible_for_pilot": False,
                    }
                )

    # 3. Inspect standalone public PyTorch CIFAR-10/100 checkpoints via official GitHub Releases API
    standalone_cifar_audits: list[dict[str, Any]] = []
    tmp_dl = Path("/tmp/cifar_zoo_audit")
    tmp_dl.mkdir(parents=True, exist_ok=True)
    asset_url_by_prefix: dict[str, str] = {}
    release_tag_by_prefix: dict[str, str] = {}
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/chenyaofo/pytorch-cifar-models/releases",
            headers={"Accept": "application/vnd.github+json", "User-Agent": "muat-census"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            releases_json = json.loads(resp.read().decode("utf-8"))
        for rel in releases_json:
            rtag = str(rel.get("tag_name") or "")
            for asset in rel.get("assets") or []:
                aname = str(asset.get("name") or "")
                aurl = str(asset.get("browser_download_url") or "")
                if aname.endswith(".pt") and aurl:
                    stem = aname.split("-")[0] if "-" in aname else aname[:-3]
                    asset_url_by_prefix.setdefault(stem, aurl)
                    release_tag_by_prefix.setdefault(stem, rtag)
    except Exception as exc:  # noqa: BLE001
        release_tag_by_prefix["_api_error"] = f"{type(exc).__name__}:{exc}"

    for sp in STANDALONE_CIFAR_ARCH_TARGETS:
        aname = sp["arch_name"]
        dl_url = asset_url_by_prefix.get(aname)
        if not dl_url:
            standalone_cifar_audits.append(
                {
                    "arch_name": aname,
                    "provenance_class": "STANDALONE_PUBLIC_MODEL_ZOO_NO_PARENT_EDGE",
                    "status": "release_asset_not_found_in_github_api",
                }
            )
            continue
        pt_file = tmp_dl / f"{aname}.pt"
        urllib.request.urlretrieve(dl_url, pt_file)
        f_bytes = pt_file.read_bytes()
        f_sha = hashlib.sha256(f_bytes).hexdigest()
        sd = torch.load(pt_file, map_location="cpu", weights_only=True)
        float_params = 0
        buffer_items = 0
        head_shape: list[int] = []
        for k, v in sd.items():
            if not isinstance(v, torch.Tensor):
                continue
            if any(
                b in k
                for b in ("running_mean", "running_var", "num_batches_tracked")
            ):
                buffer_items += 1
                continue
            if v.is_floating_point():
                float_params += int(v.numel())
                if k.endswith(
                    ("fc.weight", "classifier.1.weight", "linear.weight", "classifier.weight")
                ):
                    head_shape = [int(x) for x in v.shape]
        penult_d = head_shape[1] if len(head_shape) == 2 else None
        standalone_cifar_audits.append(
            {
                "arch_name": aname,
                "provenance_class": "STANDALONE_PUBLIC_MODEL_ZOO_NO_PARENT_EDGE",
                "release_tag": release_tag_by_prefix.get(aname),
                "immutable_release_url": dl_url,
                "weight_file_sha256": f_sha,
                "weight_bytes": len(f_bytes),
                "topology": sp["topology"],
                "width_group": sp["width_group"],
                "num_classes": sp["num_classes"],
                "penultimate_width_d": penult_d,
                "unique_trainable_params": float_params,
                "bn_stat_buffers_excluded": buffer_items,
                "size_bucket": assign_bucket(float_params),
                "within_10m_ceiling": float_params <= HARD_UNIQUE_PARAM_CEILING,
            }
        )

    # 4. Classify all 116 raw candidate links + dual Root-N vs Actual-Child-N tables
    all_link_records: list[dict[str, Any]] = []
    buckets = ["100K_to_1M", "1M_to_5M", "5M_to_10M"]
    mods = ["vision", "text"]

    def _empty_grid() -> dict[str, dict[str, int]]:
        return {b: {m: 0 for m in mods} for b in buckets}

    raw_by_root = _empty_grid()
    raw_by_child = _empty_grid()
    literal111_by_child = _empty_grid()
    clean110_by_root = _empty_grid()
    clean110_by_child = _empty_grid()
    bucket_shift_links = 0
    roots_with_le2_clean_children: list[dict[str, Any]] = []

    for pt in census["verified_parent_trees"]:
        pid = pt["parent_repo_id"]
        p_bucket = pt["size_bucket"]
        mod = pt["modality"]
        fam = pt["family_id"]
        root_cluster = (
            "L_root_google_bert_L2_H128"
            if pid in ("prajjwal1/bert-tiny", "google/bert_uncased_L-2_H-128_A-2")
            else f"L_root_{pid.replace('/', '__')}"
        )
        root_clean_count = 0

        for ch in pt["eligible_children"]:
            cid = ch["repo_id"]
            c_bucket = ch["size_bucket"]
            raw_by_root[p_bucket][mod] += 1
            raw_by_child[c_bucket][mod] += 1

            quarantine_reason = EXPLICIT_QUARANTINED_PARENT_IDS.get(
                pid
            ) or EXPLICIT_QUARANTINED_CHILD_IDS.get(cid)
            cos_val = ch.get("backbone_mean_cosine")
            if (
                quarantine_reason is None
                and ch["finetune_kind"] == "full_weight_finetune"
                and cos_val is not None
                and float(cos_val) < 0.80
            ):
                quarantine_reason = f"QUARANTINED_LOW_BACKBONE_COSINE:{cos_val}"

            # Literal 111 scrub (before excluding the 4th UUID samoline LoRA)
            if quarantine_reason in (None, "QUARANTINED_UNPROVEN_UUID_TEST_LORA"):
                literal111_by_child[c_bucket][mod] += 1

            n_lbl = int(ch["num_labels"])
            if mod == "text" and fam == "T_causal_decoder_lm":
                likelihood_kind = "causal_lm_next_token_softmax"
            elif n_lbl == 1:
                likelihood_kind = "singleton_logit_bce_or_reranker_non_simplex"
            elif n_lbl == 0:
                likelihood_kind = (
                    "mlm_or_embedding_encoder_no_kway_classifier"
                    if mod == "text"
                    else "implicit_config_multiclass_requires_card_label_map"
                )
            else:
                likelihood_kind = f"multiclass_softmax_{n_lbl}way"

            author_prefix = cid.split("/")[0].lower()
            ds_list = list(ch.get("declared_datasets") or [])
            has_declared_ds = len(ds_list) > 0

            if quarantine_reason is None:
                root_clean_count += 1
                clean110_by_root[p_bucket][mod] += 1
                clean110_by_child[c_bucket][mod] += 1
                if p_bucket != c_bucket:
                    bucket_shift_links += 1

            all_link_records.append(
                {
                    "parent_repo_id": pid,
                    "parent_revision": pt["parent_revision"],
                    "parent_unique_params": pt["parent_unique_params"],
                    "root_size_bucket": p_bucket,
                    "root_lineage_cluster": root_cluster,
                    "child_repo_id": cid,
                    "child_revision": ch["revision"],
                    "child_unique_params": ch["unique_params"],
                    "actual_child_size_bucket": c_bucket,
                    "crossed_bucket_from_root_to_child": p_bucket != c_bucket,
                    "modality": mod,
                    "family_id": fam,
                    "finetune_kind": ch["finetune_kind"],
                    "backbone_rel_l2_delta": ch.get("backbone_rel_l2_delta"),
                    "backbone_mean_cosine": cos_val,
                    "num_labels": n_lbl,
                    "lawful_likelihood_type": likelihood_kind,
                    "author_namespace": author_prefix,
                    "declared_datasets": ds_list,
                    "has_declared_dataset_metadata": has_declared_ds,
                    "quarantine_status": quarantine_reason or "CLEAN_CANDIDATE_110",
                }
            )

        if 1 <= root_clean_count <= 2:
            roots_with_le2_clean_children.append(
                {
                    "parent_repo_id": pid,
                    "modality": mod,
                    "family_id": fam,
                    "clean_children_count": root_clean_count,
                    "split_policy": "HELD_OUT_CASE_STUDY_OR_CROSS_SIZE_WITHIN_FAMILY_PANEL_NEVER_3WAY_PER_ROOT_SPLIT",
                }
            )

    literal_111 = [
        r
        for r in all_link_records
        if r["quarantine_status"]
        in ("CLEAN_CANDIDATE_110", "QUARANTINED_UNPROVEN_UUID_TEST_LORA")
    ]
    missing_ds_in_literal111 = sum(
        1 for r in literal_111 if not r["has_declared_dataset_metadata"]
    )
    clean_110 = [
        r for r in all_link_records if r["quarantine_status"] == "CLEAN_CANDIDATE_110"
    ]
    missing_ds_in_clean110 = sum(
        1 for r in clean_110 if not r["has_declared_dataset_metadata"]
    )

    # 5. Bounded Prospective Qualifying Pilot Manifest (`Real-HF-Pilot-v1.1`, Option A1)
    pilot_manifest = {
        "schema_version": "muat_real_hf_pilot_manifest_v1_1",
        "selected_max_option": "Option_A1_primary_cohort",
        "stories260k_in_primary_ladder": False,
        "sub_1m_large_vocab_text_cell_status": "ABSENT_IN_BOUNDED_SEARCH_EMPTY_CELL",
        "sub_1m_vision_hf_parent_tree_status": (
            "SINGLE_PARENT_TREE_APPLE_MOBILEVIT_XX_SMALL_5_CHILDREN_K_IN_2_10_13__NO_100WAY_HF_CHILD"
        ),
        "hard_unique_param_ceiling": HARD_UNIQUE_PARAM_CEILING,
        "global_project_cap_usd": 50.0,
        "approved_real_hf_total_carveout_usd": 12.00,
        "pilot_study_id": "real_hf_pilot",
        "pilot_study_subcap_usd": 2.50,
        "bounded_first_dispatch_cost_matrix": {
            "hardware": "Modal L4 GPU (24 GB VRAM, $1.15/hr)",
            "n_parallel_l4_workers": 2,
            "worker_decorated_timeout_sec": 1800,
            "container_overhead_sec": 30,
            "worst_case_pre_dispatch_reservation_usd": round(
                2 * (1830.0 / 3600.0) * 1.15, 6
            ),
            "expected_wall_clock_elapsed_per_worker_sec": 720,
            "expected_settled_l4_spend_usd": round(
                2 * (750.0 / 3600.0) * 1.15, 6
            ),
            "astra_independent_replay_allowance_usd": 0.45,
            "sealed_test_looks_in_pilot": 0,
        },
        "sub_experiment_p1_matched_real_hf_trees": {
            "description": (
                "Task-matched real HF fine-tuning trees with strict whole-branch / author-cluster "
                "partitioning, lawful train_cal-fitted parent readouts (never leaking child private heads "
                "to Regime P), and matched serialized-byte parent+SVD/quantized-delta codecs in Regime W."
            ),
            "within_family_fixed_width_text_depth_panel": {
                "dataset": "dair-ai/emotion (6-class, split: validation=D_fit/P_probe, test=D_audit) & AmazonScience/massive (en-US 60-class)",
                "fixed_hidden_width_H": 128,
                "rungs": [
                    {
                        "parent": "google/bert_uncased_L-4_H-128_A-2",
                        "emotion_child": "gokuls/bert_uncased_L-4_H-128_A-2_emotion",
                        "massive_child": "gokuls/bert_uncased_L-4_H-128_A-2_massive",
                        "child_unique_params_emotion": 4783238,
                        "role": "train_cal_and_cross_depth_anchor",
                    },
                    {
                        "parent": "google/bert_uncased_L-6_H-128_A-2",
                        "emotion_child": "gokuls/bert_uncased_L-6_H-128_A-2_emotion",
                        "massive_child": "gokuls/bert_uncased_L-6_H-128_A-2_massive",
                        "child_unique_params_emotion": 5179782,
                        "role": "dev_val_depth_rung",
                    },
                    {
                        "parent": "google/bert_uncased_L-8_H-128_A-2",
                        "emotion_child": "gokuls/bert_uncased_L-8_H-128_A-2_emotion",
                        "massive_child": "gokuls/bert_uncased_L-8_H-128_A-2_massive",
                        "child_unique_params_emotion": 5576326,
                        "role": "dev_val_depth_rung",
                    },
                    {
                        "parent": "google/bert_uncased_L-12_H-128_A-2",
                        "emotion_child": "gokuls/bert_uncased_L-12_H-128_A-2_emotion",
                        "massive_child": "gokuls/bert_uncased_L-12_H-128_A-2_massive",
                        "child_unique_params_emotion": 6369414,
                        "role": "sealed_holdout_depth_rung_reserved_0_looks",
                    },
                ],
                "note_on_L2_H128": "No Emotion/MASSIVE child exists on L-2_H-128 in census; L-2_H-128 is evaluated on GLUE SST-2 without cross-task interpolation.",
                "separate_joint_depth_width_contrast": {
                    "parent": "google/bert_uncased_L-2_H-256_A-4",
                    "emotion_child": "gokuls/bert_uncased_L-2_H-256_A-4_emotion",
                    "massive_child": "gokuls/bert_uncased_L-2_H-256_A-4_massive",
                    "child_unique_params_emotion": 9592582,
                    "scope_label": "JOINT_DEPTH_AND_WIDTH_CHANGE_NOT_PURE_DEPTH",
                },
            },
            "within_family_vision_convnextv2_panel": {
                "dataset": "matthieulel/galaxy10_decals (10-class astronomical morphology, stratified held-out test)",
                "rungs": [
                    {
                        "parent": "facebook/convnextv2-atto-1k-224",
                        "child": "matthieulel/convnextv2-atto-1k-224-galaxy10-decals-full-v2",
                        "child_unique_params": 3390610,
                        "role": "train_cal",
                    },
                    {
                        "parent": "facebook/convnextv2-femto-1k-224",
                        "child": "matthieulel/convnextv2-femto-1k-224-galaxy10-decals-full-v2",
                        "child_unique_params": 4852090,
                        "role": "dev_val",
                    },
                    {
                        "parent": "facebook/convnextv2-pico-1k-224",
                        "child": "matthieulel/convnextv2-pico-1k-224-galaxy10-decals-full-v2",
                        "child_unique_params": 8558410,
                        "role": "sealed_holdout_reserved_0_looks",
                    },
                ],
            },
            "cross_topology_and_sub1m_case_panels": [
                {
                    "cell": "100K_to_1M::vision",
                    "parent": "apple/mobilevit-xx-small",
                    "child": "Manuappu5670/mobilevit-xx-small-finetuned-eurosat",
                    "child_unique_params": 954234,
                    "dataset": "timm/eurosat-rgb (10-class)",
                    "role": "dev_val_sub1m_case_study",
                },
                {
                    "cell": "1M_to_5M::vision_food101_cross_design",
                    "pairs": [
                        (
                            "timm/mobilenetv3_small_100.lamb_in1k",
                            "evalstate/food101-mobilenet-demo",
                            1621381,
                        ),
                        (
                            "google/mobilenet_v2_1.0_224",
                            "rajkr/mobilenet-v2-food101",
                            2353253,
                        ),
                        (
                            "apple/mobilevit-small",
                            "Tr13/my_awesome_food_model",
                            5002373,
                        ),
                        (
                            "google/efficientnet-b1",
                            "gabrielganan/efficientnet_b1-food101",
                            6642565,
                        ),
                    ],
                    "dataset": "ethz/food101 (101-class validation split)",
                    "scope_label": "CROSS_DESIGN_FIXED_DATASET_COMPARISON",
                },
                {
                    "cell": "1M_to_5M::text_causal_lm",
                    "parent": "roneneldan/TinyStories-1M",
                    "child": "EphAsad/IllaryiaStories-1M",
                    "child_unique_params": 3745984,
                    "dataset": "roneneldan/TinyStories validation prompts (shared 50,257-token readout)",
                    "role": "dev_val_shared_vocab_causal_lm",
                },
                {
                    "cell": "5M_to_10M::text_electra_single_child",
                    "parent": "bsu-slim/electra-tiny",
                    "child": "anhleHGF/tiny-electra-sst2-distilled",
                    "child_unique_params": 5741354,
                    "dataset": "nyu-mll/glue sst2 validation",
                    "role": "held_out_family_case_study_under_globally_frozen_method",
                },
            ],
            "lawful_readout_and_metric_contract": {
                "never_pass_child_head_to_regime_p": True,
                "incompatible_head_parent_baseline": (
                    "Frozen parent backbone + ridge linear readout fitted strictly on train_cal/D_fit "
                    "examples, frozen across all Regime P arms and charged to setup cost."
                ),
                "protected_drift_readout": (
                    "Evaluated through parent W_0's retained native pretraining head (ImageNet-1000 / "
                    "BERT 30,522-way MLM / GPT-Neo 50,257-way LM) on frozen D_prot inputs."
                ),
                "loss_oriented_recovery_formula": "(L_parent_cal - L_hat) / (L_parent_cal - L_child), reported as N/A alongside raw NLL/Acc whenever (L_parent_cal - L_child) <= 1e-3.",
                "regime_w_naive_codecs": [
                    "parent_plus_truncated_svd_delta_matched_bytes",
                    "parent_plus_uniform_quantized_delta_matched_bytes",
                    "lossless_fp32_child_ceiling",
                ],
            },
        },
        "frozen_split_and_provenance_contract": {
            "deterministic_split_seed": 20261211,
            "example_grouping_rule": (
                "Deterministic SHA-256 hash partition grouped by source image/scene ID (Vision) "
                "or canonical lowercased utterance / parallel-translation ID (Text) across "
                "P_probe (256 unlabeled), D_fit (up to 1024 labeled, internally split 80%/20% "
                "into D_fit_train/D_fit_stop within the declared P budget), D_prot (256 protected "
                "reference inputs), and untouched D_audit (512 evaluation examples)."
            ),
            "missing_declared_datasets_policy": (
                "The 56 clean candidates (57 in the 111 literal scrub) lacking declared_datasets "
                "are excluded from confirmatory scoring unless model-card + label-map provenance "
                "uniquely identifies the upstream training split and an independent evaluation "
                "holdout is verified."
            ),
            "lineage_dedup_and_fingerprint_fields": [
                "parent_repo_id_and_40char_revision",
                "child_repo_id_and_40char_revision",
                "canonical_fp32_cast_backbone_sha256",
                "native_checkpoint_source_dtype_origin",
                "processor_and_sorted_id2label_sha256",
                "post_edit_unique_params_by_data_ptr_lte_10000000",
            ],
            "costed_call_matrix_fields": [
                "setup_parent_readout_forwards",
                "offline_meta_train_subject_forwards",
                "per_edit_p_probe_forwards",
                "per_edit_d_fit_train_and_stop_forwards",
                "total_distinct_target_inputs_revealed",
                "total_target_tokens_or_pixels_processed",
            ],
        },
        "sub_experiment_p2_small_bucket_sparse_to_dense_superposition": {
            "description": (
                "Centerpiece fixed-N multi-behavior density sweep B in {1, 2, 4, 6, 8, 10} on "
                "two matched widths of the same CIFAR-100 architecture (explicitly labeled as "
                "constructed multi-behavior checkpoints from standalone public CIFAR-100 roots), "
                "testing sparse B=1 encoder/editor training -> zero-shot dense B=2..10 transfer "
                "and B/d knee scaling across genuinely distinct edited-layer widths d."
            ),
            "matched_two_width_backbone_pair": [
                {
                    "arch_name": "cifar100_shufflenetv2_x0_5",
                    "provenance": "STANDALONE_PUBLIC_MODEL_ZOO_CONSTRUCTED_B_COMBINATIONS",
                    "unique_trainable_params_N": 444292,
                    "fixed_num_classes_K": 100,
                    "width_multiplier": 0.5,
                    "edited_stage3_trunk_width_d": 192,
                    "conv5_projection_width": 1024,
                },
                {
                    "arch_name": "cifar100_shufflenetv2_x1_0",
                    "provenance": "STANDALONE_PUBLIC_MODEL_ZOO_CONSTRUCTED_B_COMBINATIONS",
                    "unique_trainable_params_N": 1356104,
                    "fixed_num_classes_K": 100,
                    "width_multiplier": 1.0,
                    "edited_stage3_trunk_width_d": 464,
                    "conv5_projection_width": 1024,
                },
            ],
            "controlled_penultimate_and_subspace_width_anchors": {
                "resnet20_compact_penultimate_anchor": {
                    "arch_name": "cifar100_resnet20",
                    "unique_trainable_params_N": 278324,
                    "penultimate_width_d": 64,
                    "fixed_num_classes_K": 100,
                },
                "explicit_linear_subspace_rank_knee_grid_d_sub": [8, 16, 32],
                "knee_interpretation_rule": (
                    "Evaluate multi-behavior edits both at the width-scaled Stage-3 trunk representation "
                    "(d=192 vs d=464 on ShuffleNetV2 0.5x vs 1.0x) and across explicit rank-constrained "
                    "linear editing subspaces d_sub in {8, 16, 32} (where p + B > d_sub triggers exact "
                    "Theorem #74 B-r crowding), reporting within-width curves separately from cross-width knees."
                ),
            },
            "secondary_real_hf_text_diagnostic": "gokuls/bert_uncased_L-4_H-128_A-2_massive (fixed N=4,790,204, K=60)",
            "behavior_density_grid_B": [1, 2, 4, 6, 8, 10],
            "latent_dimension_grid_d_z": [2, 4, 6, 8, 10, 16, 32],
            "independent_combinations_per_B": {
                "B_1_train_cal_single_behavior_lineages": 15,
                "B_dense_heldout_combinations_per_rung": 6,
                "total_heldout_dense_checkpoints_per_width": 30,
            },
            "mandatory_controls": [
                "pre_codec_disjoint_test_verification_all_B_behaviors_present_gte_85pct",
                "joint_input_50_50_patch_superposition_nonadditive_conflict_slice",
                "always_protected_external_40_class_panel_even_at_B_eq_10",
                "matched_single_behavior_B1_reference",
                "simple_independent_delta_sum_composition_baseline",
                "fixed_total_P_160_vs_fixed_per_behavior_P_32xB",
            ],
        },
        "sub_experiment_p3_quantized_subject_training_and_precision_stability": {
            "primary_precisions": [
                "FP32",
                "BF16",
                "INT8_per_channel_sym",
                "INT4_group64_sym",
            ],
            "matched_granularity_control": "INT8_group64_sym",
            "optional_diagnostics_excluded_from_primary_budget": ["NF4_group64", "INT2_group64"],
            "training_subject_precision_arms": [
                {
                    "arm_id": "train_FP32_subjects",
                    "subject_storage_dtype": "FP32",
                    "training_forward_arithmetic": "FP32_native",
                    "supervision_source": "FP32_train_cal_subjects_only",
                    "fp32_subject_forwards_during_training": "100pct",
                    "primary_zero_shot_eval_target": "unseen_FP32_dev_val_lineages",
                },
                {
                    "arm_id": "train_INT8_subjects_only",
                    "subject_storage_dtype": "INT8_per_channel_sym_plus_fp16_scales_norms",
                    "training_forward_arithmetic": "dequant_BF16_or_FP32_matmul_explicitly_logged",
                    "supervision_source": "Q8_train_cal_subjects_only_zero_FP32_targets",
                    "fp32_subject_forwards_during_training": 0,
                    "primary_zero_shot_eval_target": "unseen_FP32_dev_val_lineages",
                },
                {
                    "arm_id": "train_INT4_subjects_only",
                    "subject_storage_dtype": "INT4_group64_sym_packed_plus_fp16_scales_norms",
                    "training_forward_arithmetic": "dequant_BF16_or_FP32_matmul_explicitly_logged",
                    "supervision_source": "Q4_train_cal_subjects_only_zero_FP32_targets",
                    "fp32_subject_forwards_during_training": 0,
                    "primary_zero_shot_eval_target": "unseen_FP32_dev_val_lineages",
                },
            ],
            "orthogonal_deployed_meta_model_precisions": [
                "meta_FP32",
                "meta_BF16",
                "meta_INT8_per_channel",
                "meta_INT4_group64",
            ],
            "secondary_meta_capacity_arm": (
                "0.5x-width smaller encoder/hypernet paired with its own same-size FP32-subject training control"
            ),
            "charged_resource_components": [
                "subject_quantization_and_packing_cost",
                "probe_signature_forward_generation",
                "meta_optimizer_state_and_backward_passes",
                "dequantization_and_any_activation_or_probe_cache",
            ],
            "separately_reported_resource_axes": [
                "synchronized_end_to_end_wall_clock_ms",
                "measured_peak_device_and_host_memory_bytes",
                "exact_serialized_payload_bytes_incl_scales_and_deltas",
            ],
            "post_edit_stability_arms": [
                "W_plus_Delta32_fp32_reference",
                "W_plus_Delta16_cast_only_fp32_base_control",
                "Q_W_unedited_quantization_drift_only",
                "Q_W_plus_zero_control",
                "Q_W_plus_Delta16_fixed_scales",
                "Q_W_plus_Delta16_probe_refit_scales",
                "frozen_Q_W_plus_Delta16_unmerged",
            ],
            "retrieval_gallery_controls": [
                "within_family_same_head_multi_candidate_gallery",
                "metadata_shape_only_chance_and_collision_accounting",
                "known_quantizer_requantized_fp32_gallery_code_match_baseline",
                "alias_and_self_removed_knn_behavioral_neighbor_preservation",
            ],
            "predeclared_near_equal_tost_margins_on_unseen_fp32": {
                "max_retrieval_or_neighbor_recall_drop": 0.030,
                "max_compiled_edit_target_tv_increase": 0.015,
                "max_compiled_edit_target_kl_nats_increase": 0.020,
                "required_resource_gain": (
                    "Subject storage payload reduction >= 3.5x (INT8) / >= 6.5x (INT4) with "
                    "synchronized end-to-end time, peak memory, and serialized bytes reported separately."
                ),
            },
        },
        "earned_next_stage_and_one_look_escrow_rules": {
            "stage2_dev_earns_stage3_5m_10m_expansion_if": (
                "All pre-codec subject checks pass, 0 post-edit checkpoints exceed 10,000,000 unique params, "
                "Regime P local-frame / balanced-LoRA beats unmodified/head-only parent baseline on >= 80% "
                "of dev_val branches with 95% branch-bootstrap LCB > 0, and cumulative Real-HF spend <= $6.50."
            ),
            "one_look_callback_rule": (
                "Export complete per-branch, per-example sufficient statistics in JSON so independent "
                "verification replays every metric and CI on CPU without a second private evaluation."
            ),
        },
    }

    sidecar = {
        "schema_version": "muat_real_hf_zoo_eligibility_sidecar_v1_1",
        "base_census_sha256": actual_sha,
        "elapsed_sec": round(time.time() - t0, 3),
        "census_billing_reconciliation_disclosure": {
            "five_run_settled_subtotal_usd": 0.13534676,
            "six_run_settled_total_usd": 0.13756201,
            "prior_census_effective_conservative_charge_usd": 0.25189625,
            "exceeded_initial_0p10_discovery_target": True,
            "fail_closed_pre_dispatch_enforced_going_forward": True,
        },
        "unit_and_binning_summary": {
            "raw_candidate_links_total": len(all_link_records),
            "literal_named_scrub_candidates_total": len(literal_111),
            "literal_111_missing_declared_datasets_count": missing_ds_in_literal111,
            "literal_111_counts_by_actual_child_N": literal111_by_child,
            "quarantined_links_total_incl_uuid_lora": len(all_link_records) - len(clean_110),
            "clean_candidate_links_total": len(clean_110),
            "links_crossing_size_bucket_from_root_to_child": bucket_shift_links,
            "clean_110_missing_declared_datasets_count": missing_ds_in_clean110,
            "roots_with_1_or_2_clean_children": roots_with_le2_clean_children,
            "raw_116_counts_by_root_N": raw_by_root,
            "raw_116_counts_by_actual_child_N": raw_by_child,
            "clean_110_counts_by_root_N": clean110_by_root,
            "clean_110_counts_by_actual_child_N": clean110_by_child,
        },
        "strict_cpu_module_and_tied_storage_audits": strict_module_audits,
        "prajjwal1_bert_tiny_vs_google_L2_H128_port_audit": bert_tiny_port_audit,
        "peft_deep_merge_and_nonzero_ba_audits": peft_deep_audits,
        "standalone_public_cifar_zoo_audits": standalone_cifar_audits,
        "candidate_links_116_classified": all_link_records,
    }
    return {"sidecar": sidecar, "pilot_manifest": pilot_manifest}


@app.local_entrypoint()
def main(
    out_sidecar: str = "milestones/06_empirical_and_open_llms/real_hf_zoo_100k_10m_eligibility_sidecar_v1_1.json",
    out_manifest: str = "milestones/06_empirical_and_open_llms/real_hf_zoo_pilot_manifest_v1_1.json",
) -> None:
    """Fail-closed pre-dispatch check, run Modal CPU audit, and write sidecar + pilot manifest."""
    import sys

    sys.path.insert(0, str(REPO_ROOT))
    from model_zoo.muat_lib.harness.billing_guard import (
        BatchReservationSpec,
        ProjectBillingGuard,
        resolve_shared_billing_registry_path,
    )

    guard = ProjectBillingGuard(resolve_shared_billing_registry_path(REPO_ROOT))
    guard.sync_all_sources(REPO_ROOT)
    app_id = str(getattr(app, "app_id", "") or "")
    entry_id = guard.reserve_batch(
        BatchReservationSpec(
            study_id=SIDECAR_STUDY_ID,
            stage="real_hf_zoo_v1_1_cpu_eligibility_sidecar",
            decorated_timeout_sec=SIDECAR_CPU_TIMEOUT_SEC,
            n_workers=1,
            rate_usd_per_hr=SIDECAR_CPU_RATE_USD_PER_HR,
        ),
        study_subcap_usd=SIDECAR_STUDY_SUBCAP_USD,
        actual_worker_timeout_sec=SIDECAR_CPU_TIMEOUT_SEC,
        app_id=app_id,
    )
    t0 = time.time()
    try:
        res = build_v1_1_sidecar_and_pilot_manifest_remote.remote()
        actual_aid = str(getattr(app, "app_id", "") or app_id)
        guard.finalize_batch(
            entry_id,
            succeeded=True,
            worker_elapsed_secs=[time.time() - t0],
            app_id=actual_aid,
        )
    except Exception as exc:
        guard.finalize_batch(
            entry_id,
            succeeded=False,
            error_summary=f"{type(exc).__name__}: {exc}",
            app_id=str(getattr(app, "app_id", "") or app_id),
        )
        raise

    billing_summary = guard.sync_all_sources(REPO_ROOT)
    sidecar = res["sidecar"]
    sidecar["modal_app_id"] = str(getattr(app, "app_id", "") or app_id)
    sidecar["shared_billing_summary"] = billing_summary
    pilot_manifest = res["pilot_manifest"]

    sp = (REPO_ROOT / out_sidecar).resolve()
    mp = (REPO_ROOT / out_manifest).resolve()
    s_txt = json.dumps(sidecar, indent=2, sort_keys=True) + "\n"
    m_txt = json.dumps(pilot_manifest, indent=2, sort_keys=True) + "\n"
    sp.write_text(s_txt, encoding="utf-8")
    mp.write_text(m_txt, encoding="utf-8")
    s_sha = hashlib.sha256(s_txt.encode("utf-8")).hexdigest()
    m_sha = hashlib.sha256(m_txt.encode("utf-8")).hexdigest()

    print(
        json.dumps(
            {
                "modal_app_id": sidecar["modal_app_id"],
                "elapsed_sec": sidecar["elapsed_sec"],
                "sidecar_sha256": s_sha,
                "pilot_manifest_sha256": m_sha,
                "unit_and_binning_summary": sidecar["unit_and_binning_summary"],
                "t5_audit": {
                    k: v
                    for k, v in sidecar[
                        "strict_cpu_module_and_tied_storage_audits"
                    ]
                    .get("google/t5-efficient-tiny", {})
                    .items()
                    if k != "excluded_buffers_sample"
                },
                "tinystories_1m_audit": {
                    k: v
                    for k, v in sidecar[
                        "strict_cpu_module_and_tied_storage_audits"
                    ]
                    .get("roneneldan/TinyStories-1M", {})
                    .items()
                    if k != "excluded_buffers_sample"
                },
                "bert_tiny_port_audit": sidecar[
                    "prajjwal1_bert_tiny_vs_google_L2_H128_port_audit"
                ],
                "peft_audits_count": len(
                    sidecar["peft_deep_merge_and_nonzero_ba_audits"]
                ),
                "standalone_cifar_count": len(
                    sidecar["standalone_public_cifar_zoo_audits"]
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
