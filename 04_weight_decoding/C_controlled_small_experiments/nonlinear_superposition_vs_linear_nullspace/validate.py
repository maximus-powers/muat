"""Write the development record. No access to the confirmatory seed set."""

import platform
from pathlib import Path
import torch
from weight_decoding import gsvd_subspaces  # type: ignore[import-untyped]
from blocks import GRID, cohort, STEPS, BASES, PROBES, D, H
from generators import compute, load_model, BATCH, TOKENS, UPDATES
from linear import RANKS
from development import STATE
from measurement import measure, select
from score_frozen import ROOT, write, digest, report, summarize


def main() -> None:
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    state = torch.load(STATE, map_location="cpu", weights_only=True)
    data = cohort(40000, 2, state["retained"])
    rows = measure(data, state)
    choice = select(rows)
    costs = compute(load_model(state["clean"], False))
    assert costs == compute(load_model(state["delta"], True))
    costs.update(
        selected_meta_gemm_flops=state["step"] * costs["meta_gemm_flops_per_update"],
        development_meta_gemm_flops=UPDATES * costs["meta_gemm_flops_per_update"],
    )
    manifest = dict(
        grid=GRID,
        d=D,
        hidden=H,
        probe_tokens=PROBES,
        fresh_tokens=256,
        teacher_sgd_steps=STEPS,
        split_counts=dict(fit=64, validation=16, heldout=32),
        fit_start=20000,
        validation_start=40000,
        heldout_start=60000,
        per_cell_stride=1000,
        teacher_stride=10,
        bases=BASES,
        paired_checkpoint_loss=state["selection"],
        selected_step=state["step"],
        meta_batch=BATCH,
        meta_tokens=TOKENS,
        per_generator=costs,
        rank_sweep=RANKS,
        linear_choice=choice,
        state_sha256=digest(STATE),
        state_bytes=STATE.stat().st_size,
        runtime=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            gsvd_sha256=digest(Path(gsvd_subspaces.__file__)),
        ),
        contrasts=[
            "A: clean minus selected linear, M/d >= 2",
            "B: clean minus equal means of tangled and rescaled delta",
            "C: true minus better mean or swapped task MSE per teacher",
        ],
        inference=dict(
            draws=10000,
            seed=390,
            alpha=0.05,
            tests=3,
            unit="within-cell assignment pair",
            primary="MSE",
            alternative="less",
            adjustment="Bonferroni",
        ),
        stage2="sealed",
        retries=0,
    )
    write("dev_freeze_manifest.json", manifest)
    write("validation_paired_vectors.json", rows)
    summary = summarize(rows, choice, False)
    write("validation_summary.json", summary)
    (ROOT / "results/validation.md").write_text(report(summary, False))
    print(report(summary, False))


if __name__ == "__main__":
    main()
