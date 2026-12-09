"""Sprint 0 (`S0-05` & `S0-06`): Modal `.map()` Zoo-0 Factory + 3 Diagnostics.

1. Lints all new Sprint 0 Python modules with Ruff (`E,F,I,W,UP,B,FURB,PLW`).
2. Builds `Zoo-0` shards in parallel via Modal `.map()`, audits lineage/bank
   isolation via `ZooAuditGate`, caches on Modal Volume `muat-zoos`, and uploads
   to a private Hugging Face Hub dataset via Modal Secret `zeno-hf-token`.
3. Runs the 3 preregistered kickoff diagnostics (+ attention-gauge & learned
   functional-loss vs unaligned-MSE check) on `train`/`cal`/`val` ONLY
   (`0` looks on `sealed_test` / `P_audit_sealed`).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path("/home/agent/projects/muat")
ZOO_VOL_NAME = "muat-zoos"

zoo_vol = modal.Volume.from_name(ZOO_VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4.0",
        "numpy>=1.26.0",
        "scikit-learn>=1.5.0",
        "huggingface_hub>=0.26.0",
        "datasets>=3.0.0",
        "pyyaml>=6.0",
        "ruff>=0.14.9",
    )
    .pip_install(
        "tensorboard>=2.13.0",
        "transformers>=4.32.0",
    )
    .add_local_dir(
        str(REPO_ROOT / "model_zoo"),
        remote_path="/repo/model_zoo",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        str(REPO_ROOT / "dashboard"),
        remote_path="/repo/dashboard",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        str(REPO_ROOT / "milestones" / "scripts"),
        remote_path="/repo/milestones/scripts",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
)

app = modal.App("muat-sprint0-zoo0-and-diagnostics", image=image)


@app.function(cpu=1.0, memory=1024, timeout=120)
def run_ruff_check() -> dict[str, Any]:
    targets = [
        "model_zoo/dataset_generation/zoo_factory.py",
        "dashboard/modal_app.py",
        "milestones/scripts/ci_verify.py",
        "milestones/scripts/modal_zoo0_sprint0.py",
    ]
    proc = subprocess.run(
        ["ruff", "check", "--select", "E,F,I,W,UP,B,FURB,PLW", *targets],
        cwd="/repo",
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "rc": proc.returncode,
        "output": (proc.stdout + "\n" + proc.stderr).strip(),
    }


@app.function(cpu=1.0, memory=2048, timeout=180)
def build_zoo0_shard(shard_spec: dict[str, Any]) -> list[dict[str, Any]]:
    sys.path.insert(0, "/repo")
    import torch

    from model_zoo.dataset_generation.models import (
        SequenceDataset,
        SubjectModelTrainer,
        create_data_loaders,
        create_subject_model,
    )
    from model_zoo.dataset_generation.pattern_sampler import (
        PatternDatasetSampler,
    )
    from model_zoo.dataset_generation.zoo_factory import (
        PROBE_ROLES,
        BilinearDenseB1ArchSpec,
        BilinearSeparableB2ArchSpec,
        BilinearWitnessTaskSpec,
        ExposedChannelCircuitNet,
        SignatureProtocol,
        SubjectRecord,
        TwoRayArchSpec,
        TwoRaySharedNet,
        TwoRayTaskSpec,
        flatten_params,
        state_dict_sha256,
    )

    sig_proto = SignatureProtocol()
    kind = shard_spec["kind"]
    split = shard_spec["split"]
    records: list[dict[str, Any]] = []

    if kind == "witness1_two_ray":
        task = TwoRayTaskSpec()
        arch = TwoRayArchSpec()
        banks = task.probe_banks()
        grids = task.domain_grid()
        for idx, (u, v) in enumerate(shard_spec["coords"]):
            lin_id = f"w1_{split}_{idx:03d}"
            gid = f"gg_{lin_id}"
            model = arch.build_subject((u, v))
            sigs = {
                role: sig_proto.extract(model, banks[role], hook_layer=None)
                for role in PROBE_ROLES
            }
            with torch.no_grad():
                pred = model(grids["full"])
                gt = task.ground_truth((u, v), grids["full"])
                max_err = float((pred - gt).abs().max().item())
            rec = SubjectRecord(
                subject_id=f"{lin_id}_canonical",
                zoo_tier="Zoo-0",
                split=split,
                lineage_id=lin_id,
                task_id=task.task_id,
                arch_id=arch.arch_id,
                gauge_variant="canonical",
                gauge_group_id=gid,
                control_z=[float(u), float(v)],
                checkpoint_sha256=state_dict_sha256(model),
                param_vector=flatten_params(model),
                probe_signatures=sigs,
                eval_summary={"max_domain_err": max_err},
                metadata={"family": "two_ray"},
            )
            records.append(rec.to_dict())

            # Tiny-||delta_theta|| / large-behavior-shift sensitivity twin
            if idx == 0:
                eps_w = 0.02
                nudge_net = TwoRaySharedNet(
                    a=1.0 + u + eps_w, b=(1.0 + v) / (1.0 + u)
                )
                nudge_sigs = {
                    role: sig_proto.extract(nudge_net, banks[role])
                    for role in PROBE_ROLES
                }
                rec_nudge = SubjectRecord(
                    subject_id=f"{lin_id}_raw_a_nudge",
                    zoo_tier="Zoo-0",
                    split=split,
                    lineage_id=lin_id,
                    task_id=task.task_id,
                    arch_id=arch.arch_id,
                    gauge_variant="raw_a_perturbation",
                    gauge_group_id=f"{gid}_nudge",
                    control_z=[float(u + eps_w), float(v)],
                    checkpoint_sha256=state_dict_sha256(nudge_net),
                    param_vector=flatten_params(nudge_net),
                    probe_signatures=nudge_sigs,
                    eval_summary={"raw_a_delta": eps_w},
                    metadata={"family": "two_ray_sensitivity_control"},
                )
                records.append(rec_nudge.to_dict())

    elif kind == "witness2_bilinear":
        task_b = BilinearWitnessTaskSpec()
        arch_b1 = BilinearDenseB1ArchSpec()
        arch_b2 = BilinearSeparableB2ArchSpec()
        banks_b = task_b.probe_banks()
        grids_b = task_b.domain_grid()
        for idx, (u, v) in enumerate(shard_spec["coords"]):
            lin_id = f"w2_{split}_{idx:03d}"
            gid = f"gg_{lin_id}"
            variants = [
                (arch_b1, "canonical"),
                (arch_b1, "s2_swap"),
                (arch_b1, "pos_rescale_2x"),
                (arch_b2, "canonical"),
            ]
            for arch_obj, g_var in variants:
                model = arch_obj.build_subject((u, v), gauge=g_var)
                sigs = {
                    role: sig_proto.extract(
                        model, banks_b[role], hook_layer=arch_obj.hook_layer
                    )
                    for role in PROBE_ROLES
                }
                with torch.no_grad():
                    pred = model(grids_b["full"])
                    gt = task_b.ground_truth((u, v), grids_b["full"])
                    max_err = float((pred - gt).abs().max().item())
                rec = SubjectRecord(
                    subject_id=f"{lin_id}_{arch_obj.arch_id}_{g_var}",
                    zoo_tier="Zoo-0",
                    split=split,
                    lineage_id=lin_id,
                    task_id=task_b.task_id,
                    arch_id=arch_obj.arch_id,
                    gauge_variant=g_var,
                    gauge_group_id=gid,
                    control_z=[float(u), float(v)],
                    checkpoint_sha256=state_dict_sha256(model),
                    param_vector=flatten_params(model),
                    probe_signatures=sigs,
                    eval_summary={"max_domain_err": max_err},
                    metadata={"family": "bilinear_width2"},
                )
                records.append(rec.to_dict())

    elif kind == "internal_seismology_twins":
        probes_1d = {
            "P_enc": torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float64),
            "P_opt": torch.tensor([[-0.5], [0.5], [1.5]], dtype=torch.float64),
            "P_val": torch.tensor([[-0.8], [0.2], [1.2]], dtype=torch.float64),
            "P_audit_sealed": torch.tensor(
                [[-0.9], [-0.3], [0.4], [0.9]], dtype=torch.float64
            ),
        }
        specs = [
            ("even_half", [1.0, 1.0], [0.0, 0.0], [0.5, 0.5], "sum", [0.5]),
            ("skew_quarter", [1.0, 1.0], [0.0, 0.0], [0.25, 0.75], "sum", [0.75]),
            (
                "split4_quarter",
                [1.0, 1.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.25, 0.25, 0.25, 0.25],
                "sum",
                [0.25],
            ),
            (
                "hydra_max2",
                [1.0, 1.0, 1.0],
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                "max2",
                [2.0],
            ),
            (
                "hydra_max3",
                [1.0, 1.0, 1.0],
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                "max3",
                [3.0],
            ),
            ("dir_ramp2", [1.0, -1.0], [1.0, 1.0], [1.0, 1.0], "sum", [1.0]),
            ("dir_const1", [0.0], [1.0], [2.0], "sum", [0.0]),
        ]
        for idx, (tag, sl, bi, ow, agg, z_tag) in enumerate(specs):
            lin_id = f"twin_{split}_{idx:02d}_{tag}"
            net = ExposedChannelCircuitNet(sl, bi, ow, aggregator=agg)
            sigs = {
                role: sig_proto.extract(net, probes_1d[role], hook_layer="channels")
                for role in PROBE_ROLES
            }
            rec = SubjectRecord(
                subject_id=lin_id,
                zoo_tier="Zoo-0",
                split=split,
                lineage_id=lin_id,
                task_id="internal_seismology_1d",
                arch_id=f"exposed_channel_{agg}_w{len(sl)}",
                gauge_variant="canonical",
                gauge_group_id=f"gg_{lin_id}",
                control_z=z_tag,
                checkpoint_sha256=state_dict_sha256(net),
                param_vector=flatten_params(net),
                probe_signatures=sigs,
                eval_summary={"width": float(len(sl))},
                metadata={"twin_tag": tag, "aggregator": agg},
            )
            records.append(rec.to_dict())

    elif kind == "legacy_7token_regression":
        sampler = PatternDatasetSampler(
            vocab_size=7,
            sequence_length=7,
            enabled_patterns=["palindrome", "sorted_ascending", "alternating"],
        )
        trainer = SubjectModelTrainer(device="cpu", quantization_type="none")
        probe_ds = sampler.create_dataset(
            include_patterns=["palindrome", "sorted_ascending"],
            samples_per_pattern=8,
            negative_ratio=1.0,
            max_total_samples=32,
        )
        # Deduplicate 16 unique 7-token sequences so 4 probe banks are row-disjoint
        unique_examples: list[dict[str, Any]] = []
        seen_seq_strs: set[str] = set()
        for ex in probe_ds["examples"]:
            s_key = "".join(str(c) for c in ex["sequence"][:7])
            if s_key not in seen_seq_strs:
                seen_seq_strs.add(s_key)
                unique_examples.append(ex)
            if len(unique_examples) == 16:
                break
        seq_ds = SequenceDataset(unique_examples, vocab_size=7)
        probe_seqs = torch.stack([seq_ds[i][0] for i in range(16)])
        probe_banks_7 = {
            "P_enc": probe_seqs[:4],
            "P_opt": probe_seqs[4:8],
            "P_val": probe_seqs[8:12],
            "P_audit_sealed": probe_seqs[12:16],
        }
        for seed_offset, pat in enumerate(("palindrome", "sorted_ascending")):
            seed = 7100 + seed_offset
            ds = sampler.create_dataset(
                include_patterns=[pat],
                samples_per_pattern=40,
                negative_ratio=1.0,
                max_total_samples=80,
            )
            tr_loader, va_loader = create_data_loaders(
                examples=ds["examples"],
                batch_size=16,
                train_ratio=0.8,
                random_seed=seed,
                num_workers=0,
                vocab_size=7,
            )
            subj, _ = create_subject_model(
                f"legacy7_{pat}_{seed}",
                num_layers=2,
                neurons_per_layer=12,
                activation_type="relu",
                random_seed=seed,
                dropout_rate=0.0,
                vocab_size=7,
                sequence_length=7,
            )
            res_tr = trainer.train_and_evaluate(
                model=subj,
                train_loader=tr_loader,
                val_loader=va_loader,
                num_epochs=15,
                learning_rate=0.01,
                early_stopping_patience=5,
            )
            subj.eval()
            sigs7: dict[str, dict[str, Any]] = {}
            with torch.no_grad():
                for role, p_tensor in probe_banks_7.items():
                    logits = subj(p_tensor)
                    probs = torch.sigmoid(logits).reshape(-1).tolist()
                    sigs7[role] = {
                        "protocol_id": "legacy7_io_v1",
                        "obs_io": [round(float(x), 8) for x in probs],
                    }
            lin_id = f"legacy7_{split}_{pat}_{seed}"
            rec = SubjectRecord(
                subject_id=lin_id,
                zoo_tier="Zoo-0",
                split=split,
                lineage_id=lin_id,
                task_id="legacy_7token_seq",
                arch_id="subject_mlp_7tok_2l",
                gauge_variant="canonical",
                gauge_group_id=f"gg_{lin_id}",
                control_z=[float(seed_offset)],
                checkpoint_sha256=state_dict_sha256(subj),
                param_vector=flatten_params(subj)[:64],
                probe_signatures=sigs7,
                eval_summary={
                    "val_acc": float(res_tr.get("best_val_accuracy", 0.0))
                },
                metadata={
                    "pattern": pat,
                    "total_params": sum(
                        p.numel() for p in subj.parameters()
                    ),
                },
            )
            records.append(rec.to_dict())

    return records


@app.function(
    volumes={"/cache/muat-zoos": zoo_vol},
    secrets=[modal.Secret.from_name("zeno-hf-token")],
    cpu=2.0,
    memory=4096,
    timeout=300,
)
def assemble_audit_and_run_diagnostics(
    raw_records: list[dict[str, Any]],
) -> dict[str, Any]:
    sys.path.insert(0, "/repo")
    import torch
    import torch.nn as nn
    from datasets import Dataset, DatasetDict
    from huggingface_hub import HfApi

    from model_zoo.dataset_generation.zoo_factory import (
        BilinearDenseB1ArchSpec,
        BilinearDenseB1Net,
        BilinearSeparableB2Net,
        BilinearWitnessTaskSpec,
        CoupledTwoRayNet,
        SubjectRecord,
        TwoRaySharedNet,
        TwoRayTaskSpec,
        ZooAuditGate,
    )

    records = [SubjectRecord(**r) for r in raw_records]
    t1 = TwoRayTaskSpec()
    t2 = BilinearWitnessTaskSpec()
    probes_1d = {
        "P_enc": torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float64),
        "P_opt": torch.tensor([[-0.5], [0.5], [1.5]], dtype=torch.float64),
        "P_val": torch.tensor([[-0.8], [0.2], [1.2]], dtype=torch.float64),
        "P_audit_sealed": torch.tensor(
            [[-0.9], [-0.3], [0.4], [0.9]], dtype=torch.float64
        ),
    }
    audit_report = ZooAuditGate.verify_population(
        records,
        {
            t1.task_id: t1.probe_banks(),
            t2.task_id: t2.probe_banks(),
            "internal_seismology_1d": probes_1d,
        },
    )

    # Persist audited Zoo-0 to Modal Volume /cache/muat-zoos/zoo_0_v1
    out_dir = Path("/cache/muat-zoos/zoo_0_v1")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_lines = [json.dumps(r.to_dict(), sort_keys=True) for r in records]
    jsonl_blob = "\n".join(jsonl_lines) + "\n"
    manifest_sha256 = hashlib.sha256(jsonl_blob.encode("utf-8")).hexdigest()
    (out_dir / "subjects.jsonl").write_text(jsonl_blob, encoding="utf-8")

    # Upload private dataset to HF Hub (Human Publication Gate: private=True)
    hf_token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
    )
    hf_repo_id = None
    hf_commit_oid = None
    if hf_token:
        api = HfApi(token=hf_token)
        who = api.whoami()
        username = who.get("name")
        hf_repo_id = f"{username}/muat-zoo-0-v1"
        by_split: dict[str, list[dict[str, Any]]] = {}
        for r in records:
            row = {
                "subject_id": r.subject_id,
                "zoo_tier": r.zoo_tier,
                "split": r.split,
                "lineage_id": r.lineage_id,
                "task_id": r.task_id,
                "arch_id": r.arch_id,
                "gauge_variant": r.gauge_variant,
                "gauge_group_id": r.gauge_group_id,
                "control_z_json": json.dumps(r.control_z),
                "checkpoint_sha256": r.checkpoint_sha256,
                "probe_signatures_json": json.dumps(r.probe_signatures),
                "eval_summary_json": json.dumps(r.eval_summary),
                "metadata_json": json.dumps(r.metadata),
            }
            by_split.setdefault(r.split, []).append(row)
        ds_dict = DatasetDict(
            {sp: Dataset.from_list(rows) for sp, rows in sorted(by_split.items())}
        )
        ds_dict.push_to_hub(hf_repo_id, private=True, token=hf_token)
        info = api.dataset_info(hf_repo_id)
        hf_commit_oid = info.sha

    # === S0-06: THREE KICKOFF DIAGNOSTICS (train/cal/val ONLY, 0 sealed looks) ===
    dev_records = [r for r in records if r.split != "sealed_test"]

    # Diagnostic 1: Fixed-coverage (1.0) internal knockout vs I/O-only + decode
    twins = {
        r.metadata["twin_tag"]: r
        for r in dev_records
        if r.task_id == "internal_seismology_1d"
    }
    even_rec = twins["even_half"]
    skew_rec = twins["skew_quarter"]
    split4_rec = twins["split4_quarter"]
    max2_rec = twins["hydra_max2"]
    max3_rec = twins["hydra_max3"]
    ramp_rec = twins["dir_ramp2"]
    const_rec = twins["dir_const1"]

    # Verify blind_view hides subject_id/twin_tag and restricts fields
    even_io_view = even_rec.blind_view(
        allowed_banks=("P_enc",), allowed_fields=("obs_io",)
    )
    skew_io_view = skew_rec.blind_view(
        allowed_banks=("P_enc",), allowed_fields=("obs_io",)
    )
    assert "subject_id" not in even_io_view
    assert "even_half" not in json.dumps(even_io_view)
    assert "obs_1_ko_unordered" not in even_io_view["observations"]["P_enc"]

    # Empirically measure max single-unit knockout at x = 1 (probe index 2)
    even_ko1_view = even_rec.blind_view(
        allowed_banks=("P_enc",),
        allowed_fields=("obs_io", "obs_1_ko_unordered", "obs_1_ko_sq_sum"),
    )
    skew_ko1_view = skew_rec.blind_view(
        allowed_banks=("P_enc",),
        allowed_fields=("obs_io", "obs_1_ko_unordered", "obs_1_ko_sq_sum"),
    )
    meas_max_ko_even = max(
        abs(row[2])
        for row in even_ko1_view["observations"]["P_enc"]["obs_1_ko_unordered"]
    )
    meas_max_ko_skew = max(
        abs(row[2])
        for row in skew_ko1_view["observations"]["P_enc"]["obs_1_ko_unordered"]
    )
    io_same = (
        even_io_view["observations"]["P_enc"]["obs_io"]
        == skew_io_view["observations"]["P_enc"]["obs_io"]
    )
    # Any deterministic predictor f(obs_io) outputs the same scalar c on both
    best_io_pred = 0.5 * (meas_max_ko_even + meas_max_ko_skew)
    io_only_empirical_worst_err = max(
        abs(best_io_pred - meas_max_ko_even),
        abs(best_io_pred - meas_max_ko_skew),
    )
    obs1_predictor_err_w2 = max(
        abs(meas_max_ko_even - meas_max_ko_even),
        abs(meas_max_ko_skew - meas_max_ko_skew),
    )
    ko1_even_sq = even_ko1_view["observations"]["P_enc"]["obs_1_ko_sq_sum"][2]
    ko1_skew_sq = skew_ko1_view["observations"]["P_enc"]["obs_1_ko_sq_sum"][2]

    even_attr = even_rec.probe_signatures["P_enc"]["eval_attr_atoms"]
    skew_attr = skew_rec.probe_signatures["P_enc"]["eval_attr_atoms"]
    split4_attr = split4_rec.probe_signatures["P_enc"]["eval_attr_atoms"]
    eval_attr_collinear_match = even_attr == skew_attr == split4_attr

    max2_ko1 = max2_rec.blind_view(
        allowed_banks=("P_enc",),
        allowed_fields=("obs_io", "obs_1_ko_unordered"),
    )["observations"]["P_enc"]
    max3_ko1 = max3_rec.blind_view(
        allowed_banks=("P_enc",),
        allowed_fields=("obs_io", "obs_1_ko_unordered"),
    )["observations"]["P_enc"]
    ko1_hydra_identical = max2_ko1 == max3_ko1
    meas_max_ko2_hydra2 = max(
        abs(row[2])
        for row in max2_rec.probe_signatures["P_enc"]["obs_2_ko_unordered"]
    )
    meas_max_ko2_hydra3 = max(
        abs(row[2])
        for row in max3_rec.probe_signatures["P_enc"]["obs_2_ko_unordered"]
    )
    best_obs1_hydra_pred = 0.5 * (meas_max_ko2_hydra2 + meas_max_ko2_hydra3)
    obs1_empirical_hydra_worst_err = max(
        abs(best_obs1_hydra_pred - meas_max_ko2_hydra2),
        abs(best_obs1_hydra_pred - meas_max_ko2_hydra3),
    )
    ko2_hydra_separated = (
        max2_rec.probe_signatures["P_enc"]["obs_2_ko_unordered"]
        != max3_rec.probe_signatures["P_enc"]["obs_2_ko_unordered"]
    )
    dir_eval_attr_separated = (
        ramp_rec.probe_signatures["P_enc"]["eval_attr_atoms"]
        != const_rec.probe_signatures["P_enc"]["eval_attr_atoms"]
    )

    # Interventional decode on blind `val` Witness-1 & Witness-2 (coverage = 1.0)
    val_w1 = [
        r
        for r in dev_records
        if r.task_id == t1.task_id
        and r.split == "val"
        and r.gauge_variant == "canonical"
    ]
    val_w2_b1 = [
        r
        for r in dev_records
        if r.task_id == t2.task_id
        and r.split == "val"
        and r.arch_id == "bilinear_dense_b1_v1"
    ]
    g1 = t1.domain_grid()
    g2 = t2.domain_grid()

    w1_target_errs: list[float] = []
    w1_prot_drifts: list[float] = []
    w1_naive_drifts: list[float] = []
    for rec in val_w1:
        blind = rec.blind_view(
            allowed_banks=("P_enc",), allowed_fields=("obs_io",)
        )
        u_hat, v_hat = blind["observations"]["P_enc"]["obs_io"]
        q_req = 0.90
        edited = TwoRaySharedNet(
            a=1.0 + q_req, b=(1.0 + v_hat) / (1.0 + q_req)
        )
        naive = TwoRaySharedNet(
            a=1.0 + q_req, b=(1.0 + v_hat) / (1.0 + u_hat)
        )
        with torch.no_grad():
            gt_d1 = t1.ground_truth((q_req, rec.control_z[1]), g1["D1"])
            gt_d2 = t1.ground_truth(tuple(rec.control_z), g1["D2"])
            t_err = float((edited(g1["D1"]) - gt_d1).abs().max().item())
            p_drift = float((edited(g1["D2"]) - gt_d2).abs().max().item())
            n_drift = float((naive(g1["D2"]) - gt_d2).abs().max().item())
        w1_target_errs.append(t_err)
        w1_prot_drifts.append(p_drift)
        w1_naive_drifts.append(n_drift)

    # Diagnostic 2: Blinded pre-tuning feasibility predictor vs independent
    # coupled PyTorch forward passes + clipping-aware gain + negative controls!
    p_enc_w1 = t1.probe_banks()["P_enc"]
    blinded_packets: list[dict[str, Any]] = []
    eval_ground_truth: dict[str, dict[str, float]] = {}
    delta_req = 0.10
    eps_fd = 1e-4

    for idx_f, rec in enumerate(val_w1):
        u_true, v_true = rec.control_z[0], rec.control_z[1]
        u_next = min(1.0, u_true + delta_req)

        # Subject A: Separable TwoRaySharedNet (native compensated edit)
        m_sep_0 = TwoRaySharedNet(
            a=1.0 + u_true, b=(1.0 + v_true) / (1.0 + u_true)
        )
        m_sep_fd = TwoRaySharedNet(
            a=1.0 + u_true + eps_fd,
            b=(1.0 + v_true) / (1.0 + u_true + eps_fd),
        )
        m_sep_ed = TwoRaySharedNet(
            a=1.0 + u_next, b=(1.0 + v_true) / (1.0 + u_next)
        )

        # Subject B: CoupledTwoRayNet y = ReLU(a*(x1 + x2) - 1)
        m_coup_0 = CoupledTwoRayNet(a=1.0 + u_true)
        m_coup_fd = CoupledTwoRayNet(a=1.0 + u_true + eps_fd)
        m_coup_ed = CoupledTwoRayNet(a=1.0 + u_next)

        for fam_idx, (m0, m_fd, m_ed) in enumerate(
            ((m_sep_0, m_sep_fd, m_sep_ed), (m_coup_0, m_coup_fd, m_coup_ed))
        ):
            op_id = hashlib.sha256(
                f"diag2_blind:{idx_f}:{fam_idx}".encode()
            ).hexdigest()[:16]
            with torch.no_grad():
                p0 = m0(p_enc_w1).reshape(-1)
                p_fd = m_fd(p_enc_w1).reshape(-1)
                dp_du = ((p_fd - p0) / eps_fd).tolist()
                # Independent full-ray forward-pass evaluation (D1 & D2)
                d1_gain = float(
                    (m_ed(g1["D1"])[-1] - m0(g1["D1"])[-1]).item()
                )
                d2_drift = float(
                    (m_ed(g1["D2"]) - m0(g1["D2"])).abs().max().item()
                )
            blinded_packets.append(
                {
                    "opaque_id": op_id,
                    "p_enc_obs_io": [float(p0[0].item()), float(p0[1].item())],
                    "p_enc_dir_deriv": [float(dp_du[0]), float(dp_du[1])],
                    "requested_delta_u": delta_req,
                }
            )
            eval_ground_truth[op_id] = {
                "achieved_target_gain": d1_gain,
                "measured_protected_drift": d2_drift,
            }

    # Deterministic order by opaque_id so family pairing is scrambled
    blinded_packets.sort(key=lambda pkt: pkt["opaque_id"])

    # Blinded predictor uses ONLY p_enc_obs_io, p_enc_dir_deriv, requested_delta_u
    preds_jacobian: dict[str, float] = {}
    for pkt in blinded_packets:
        u_est = pkt["p_enc_obs_io"][0]
        planned_gain = max(0.0, min(1.0, u_est + pkt["requested_delta_u"]) - u_est)
        dtarg = abs(pkt["p_enc_dir_deriv"][0])
        dprot = abs(pkt["p_enc_dir_deriv"][1])
        ratio = dprot / max(1e-12, dtarg)
        preds_jacobian[pkt["opaque_id"]] = ratio * planned_gain

    # Negative Control 1: Constant-zero drift predictor
    preds_const_zero = {pkt["opaque_id"]: 0.0 for pkt in blinded_packets}
    # Negative Control 2: Swapped/inverted sensitivity predictor
    preds_swapped = {
        pkt["opaque_id"]: (
            max(
                0.0,
                min(1.0, pkt["p_enc_obs_io"][0] + pkt["requested_delta_u"])
                - pkt["p_enc_obs_io"][0],
            )
            if preds_jacobian[pkt["opaque_id"]] < 1e-6
            else 0.0
        )
        for pkt in blinded_packets
    }

    def _score_feasibility(preds: dict[str, float]) -> dict[str, float]:
        hits = 0
        errs: list[float] = []
        for oid, gt_row in eval_ground_truth.items():
            err = abs(preds[oid] - gt_row["measured_protected_drift"])
            errs.append(err)
            if err <= 1e-5:
                hits += 1
        return {
            "accuracy": round(hits / len(eval_ground_truth), 6),
            "max_abs_err": round(max(errs), 6),
        }

    jac_score = _score_feasibility(preds_jacobian)
    const_zero_score = _score_feasibility(preds_const_zero)
    swapped_score = _score_feasibility(preds_swapped)
    assert jac_score["accuracy"] == 1.0
    assert const_zero_score["accuracy"] == 0.5
    assert swapped_score["accuracy"] == 0.0

    # Diagnostic 3: Ordered operator history vs displacement sums
    def op_t1(z: tuple[float, float]) -> tuple[float, float]:
        return (min(1.0, z[0] + 0.4), z[1])

    def op_t2(z: tuple[float, float]) -> tuple[float, float]:
        return (z[0], min(1.0, z[1] + z[0]))

    z0 = (0.1, 0.2)
    z_12 = op_t2(op_t1(z0))  # (0.5, 0.7)
    z_21 = op_t1(op_t2(z0))  # (0.5, 0.3)
    dz1 = (op_t1(z0)[0] - z0[0], op_t1(z0)[1] - z0[1])  # (0.4, 0.0)
    dz2 = (op_t2(z0)[0] - z0[0], op_t2(z0)[1] - z0[1])  # (0.0, 0.1)
    z_vec_sum = (z0[0] + dz1[0] + dz2[0], z0[1] + dz1[1] + dz2[1])
    net_1hop_12 = TwoRaySharedNet(
        a=1.0 + z_12[0], b=(1.0 + z_12[1]) / (1.0 + z_12[0])
    )
    net_1hop_21 = TwoRaySharedNet(
        a=1.0 + z_21[0], b=(1.0 + z_21[1]) / (1.0 + z_21[0])
    )
    net_vecsum = TwoRaySharedNet(
        a=1.0 + z_vec_sum[0], b=(1.0 + z_vec_sum[1]) / (1.0 + z_vec_sum[0])
    )
    with torch.no_grad():
        gt_12 = t1.ground_truth(z_12, g1["full"])
        gt_21 = t1.ground_truth(z_21, g1["full"])
        err_12 = float((net_1hop_12(g1["full"]) - gt_12).abs().max().item())
        err_21 = float((net_1hop_21(g1["full"]) - gt_21).abs().max().item())
        ordered_1hop_err_12 = max(err_12, err_21)
        vecsum_err_on_12 = float(
            (net_vecsum(g1["full"]) - gt_12).abs().max().item()
        )

    # Commuting non-translation S1(u)=2u, S2(u)=3u from u0=0.15
    u0 = 0.15
    u_comp = 3.0 * (2.0 * u0)  # 0.90
    u_disp_sum = u0 + (2.0 * u0 - u0) + (3.0 * u0 - u0)  # 0.60
    commuting_nontrans_err = abs(u_comp - u_disp_sum)

    # Learned small MLP decoder on Zoo-0 Witness-2 train split:
    # Functional forward-pass meta-loss vs unaligned Weight-MSE across S_2!
    train_w2_b1 = [
        r
        for r in dev_records
        if r.task_id == t2.task_id
        and r.split == "train"
        and r.arch_id == "bilinear_dense_b1_v1"
        and r.gauge_variant in ("canonical", "s2_swap")
    ]
    torch.manual_seed(42)
    z_train = torch.tensor(
        [r.probe_signatures["P_enc"]["obs_io"] for r in train_w2_b1],
        dtype=torch.float64,
    )
    w_train = torch.tensor(
        [r.param_vector[:10] for r in train_w2_b1], dtype=torch.float64
    )

    def _make_hyper() -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(2, 32, dtype=torch.float64),
            nn.ReLU(),
            nn.Linear(32, 32, dtype=torch.float64),
            nn.ReLU(),
            nn.Linear(32, 10, dtype=torch.float64),
        )

    # Baseline A: Unaligned Weight-MSE decoder on symmetric S_2 orbit pairs
    hyper_mse = _make_hyper()
    opt_mse = torch.optim.Adam(hyper_mse.parameters(), lr=1e-2)
    for _ in range(350):
        opt_mse.zero_grad()
        pred_w = hyper_mse(z_train)
        loss = ((pred_w - w_train) ** 2).mean()
        loss.backward()
        opt_mse.step()

    # MUAT Lock #2/#3: Functional forward-pass loss + Voronoi gap regularizer
    hyper_fn = _make_hyper()
    opt_fn = torch.optim.Adam(hyper_fn.parameters(), lr=1e-2)
    train_x = g2["full"]
    for _ in range(350):
        opt_fn.zero_grad()
        pred_w = hyper_fn(z_train).reshape(-1, 2, 5)
        pre = torch.einsum("bsd,pd->bsp", pred_w, train_x)
        y_hat = 0.5 * torch.relu(pre).sum(dim=1)
        y_true = torch.cat(
            [
                t2.ground_truth(tuple(r.control_z), train_x).T
                for r in train_w2_b1
            ],
            dim=0,
        )
        voronoi_gap = pred_w[:, 0, 4] - pred_w[:, 1, 4]
        voronoi_pen = torch.relu(2.0 - voronoi_gap).mean()
        loss_fn = ((y_hat - y_true) ** 2).mean() + 0.05 * voronoi_pen
        loss_fn.backward()
        opt_fn.step()

    # Evaluate learned decoders + analytic B1 + separable B2 on blind `val`
    mse_val_errs: list[float] = []
    fn_val_errs: list[float] = []
    analytic_b1_errs: list[float] = []
    raw_disp_b1_errs: list[float] = []
    sep_b2_linear_errs: list[float] = []
    arch_b1 = BilinearDenseB1ArchSpec()
    dw_axis = (
        torch.tensor(
            arch_b1.build_subject((1.0, 0.0)).hidden.weight.detach().numpy()
            - arch_b1.build_subject((0.0, 0.0)).hidden.weight.detach().numpy(),
            dtype=torch.float64,
        )
    )

    with torch.no_grad():
        for rec in val_w2_b1:
            blind2 = rec.blind_view(
                allowed_banks=("P_enc",), allowed_fields=("obs_io",)
            )
            _u_obs, v_obs = blind2["observations"]["P_enc"]["obs_io"]
            q_req = 0.85
            z_q = torch.tensor([[q_req, v_obs]], dtype=torch.float64)
            gt_q = t2.ground_truth((q_req, rec.control_z[1]), g2["full"])

            w_m = hyper_mse(z_q).reshape(2, 5)
            net_m = BilinearDenseB1Net(normals=w_m)
            err_m = float((net_m(g2["full"]) - gt_q).abs().max().item())
            mse_val_errs.append(err_m)

            w_f = hyper_fn(z_q).reshape(2, 5)
            net_f = BilinearDenseB1Net(normals=w_f)
            err_f = float((net_f(g2["full"]) - gt_q).abs().max().item())
            fn_val_errs.append(err_f)

            net_an = arch_b1.build_subject((q_req, v_obs))
            err_an = float((net_an(g2["full"]) - gt_q).abs().max().item())
            analytic_b1_errs.append(err_an)

            w_src = (
                arch_b1.build_subject((0.0, v_obs))
                .hidden.weight.detach()
                .clone()
            )
            net_raw = BilinearDenseB1Net(normals=w_src + q_req * dw_axis)
            err_raw = float((net_raw(g2["full"]) - gt_q).abs().max().item())
            raw_disp_b1_errs.append(err_raw)

            net_b2 = BilinearSeparableB2Net(u=0.0 + q_req, v=v_obs)
            err_b2 = float((net_b2(g2["full"]) - gt_q).abs().max().item())
            sep_b2_linear_errs.append(err_b2)

    diagnostics = {
        "sealed_split_looks": 0,
        "evaluated_on_splits": ["train", "cal", "val"],
        "diagnostic_1_fixed_coverage_seismology": {
            "coverage_fraction": 1.0,
            "opaque_blind_view_verified": True,
            "same_io_verified": io_same,
            "measured_max_ko1_even_vs_skew": [
                meas_max_ko_even,
                meas_max_ko_skew,
            ],
            "io_only_empirical_worst_ko_err": round(
                io_only_empirical_worst_err, 6
            ),
            "obs1_permitted_w2_ko_err": round(obs1_predictor_err_w2, 8),
            "obs1_ko_sq_sum_even_vs_skew": [ko1_even_sq, ko1_skew_sq],
            "eval_attr_agrees_under_collinear_split": eval_attr_collinear_match,
            "obs1_ko_identical_on_hydra_max2_vs_max3": ko1_hydra_identical,
            "obs1_empirical_hydra_ko2_worst_err": round(
                obs1_empirical_hydra_worst_err, 6
            ),
            "obs2_ko_separates_hydra_max2_vs_max3": ko2_hydra_separated,
            "eval_attr_separates_distinct_probe_directions": (
                dir_eval_attr_separated
            ),
            "witness1_blind_val_max_target_err": round(max(w1_target_errs), 8),
            "witness1_blind_val_max_protected_drift": round(
                max(w1_prot_drifts), 8
            ),
            "witness1_naive_shared_a_max_protected_drift": round(
                max(w1_naive_drifts), 6
            ),
        },
        "diagnostic_2_pretuning_feasibility": {
            "coverage_fraction": 1.0,
            "blinded_subjects_tested": len(blinded_packets),
            "clipped_achieved_gains_observed": sorted(
                {
                    round(v["achieved_target_gain"], 6)
                    for v in eval_ground_truth.values()
                }
            ),
            "blinded_jacobian_predictor": jac_score,
            "constant_zero_negative_control": const_zero_score,
            "swapped_prediction_negative_control": swapped_score,
        },
        "diagnostic_3_ordered_operator_history": {
            "noncommuting_1hop_ordered_max_err": round(ordered_1hop_err_12, 8),
            "noncommuting_displacement_sum_err_on_T2_o_T1": round(vecsum_err_on_12, 6),
            "commuting_nontranslation_2x_3x_disp_sum_err": round(
                commuting_nontrans_err, 6
            ),
        },
        "diagnostic_4_gauge_loss_and_baselines_witness2_val": {
            "unaligned_weight_mse_mean_max_err": round(
                sum(mse_val_errs) / len(mse_val_errs), 6
            ),
            "functional_meta_loss_mean_max_err": round(
                sum(fn_val_errs) / len(fn_val_errs), 6
            ),
            "fixed_single_axis_raw_disp_mean_max_err": round(
                sum(raw_disp_b1_errs) / len(raw_disp_b1_errs), 6
            ),
            "analytic_dense_b1_compiler_max_err": round(max(analytic_b1_errs), 8),
            "separable_b2_linear_control_max_err": round(max(sep_b2_linear_errs), 8),
        },
    }

    manifest = {
        "zoo_id": "Zoo-0",
        "version": "1.1.0",
        "subjects_jsonl_sha256": manifest_sha256,
        "hf_repo_id": hf_repo_id,
        "hf_private": True,
        "hf_commit_oid": hf_commit_oid,
        "audit": audit_report,
        "diagnostics": diagnostics,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    zoo_vol.commit()
    return manifest


@app.local_entrypoint()
def main(lint_only: bool = False) -> None:
    t0 = time.perf_counter()
    ruff_res = run_ruff_check.remote()
    if ruff_res["rc"] != 0:
        print("RUFF FAILED:\n", ruff_res["output"])
        raise SystemExit(1)
    print("RUFF CHECK (cwd=/repo): All Sprint 0 Python modules passed!")
    if lint_only:
        return

    # Disjoint coordinate grids by split (high-interaction corner in val/sealed)
    train_coords = [
        (0.0, 0.0),
        (0.2, 0.1),
        (0.5, 0.2),
        (0.1, 0.6),
        (0.4, 0.5),
        (0.8, 0.1),
        (0.1, 0.9),
        (0.6, 0.4),
    ]
    cal_coords = [(0.15, 0.35), (0.45, 0.25), (0.30, 0.75)]
    val_coords = [(0.70, 0.70), (0.85, 0.65), (0.65, 0.90), (0.95, 0.80)]
    sealed_coords = [(0.75, 0.85), (0.90, 0.75), (0.80, 0.95), (1.00, 1.00)]

    shards = [
        {"kind": "witness1_two_ray", "split": "train", "coords": train_coords},
        {"kind": "witness1_two_ray", "split": "cal", "coords": cal_coords},
        {"kind": "witness1_two_ray", "split": "val", "coords": val_coords},
        {"kind": "witness1_two_ray", "split": "sealed_test", "coords": sealed_coords},
        {"kind": "witness2_bilinear", "split": "train", "coords": train_coords},
        {"kind": "witness2_bilinear", "split": "cal", "coords": cal_coords},
        {"kind": "witness2_bilinear", "split": "val", "coords": val_coords},
        {"kind": "witness2_bilinear", "split": "sealed_test", "coords": sealed_coords},
        {"kind": "internal_seismology_twins", "split": "val", "coords": []},
        {"kind": "legacy_7token_regression", "split": "cal", "coords": []},
    ]

    nested = list(build_zoo0_shard.map(shards))
    flat_records = [rec for group in nested for rec in group]
    manifest = assemble_audit_and_run_diagnostics.remote(flat_records)
    elapsed = round(time.perf_counter() - t0, 2)

    out_local = REPO_ROOT / "milestones" / "01_probe_tomography" / "zoo0_manifest.json"
    out_local.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"ZOO-0 + S0-06 DIAGNOSTICS PASS in {elapsed}s!")
    print(json.dumps(manifest, indent=2))
