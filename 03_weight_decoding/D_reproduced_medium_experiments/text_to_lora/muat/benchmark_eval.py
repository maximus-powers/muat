"""Released-checkpoint and benchmark scoring through Sakana's evaluator.

Two backends:
- `run_official_vllm_eval` (`--backend vllm`, the exact upstream path): copies
  the pinned release (adapter config untouched) into the run directory and
  calls the vendored `eval_hypermod_checkpoint(full_eval=True,
  use_icl=False)` under `vllm==0.5.4`, with the loader wrapped for a strict
  state-dict load and the checkpoint-bound module order. Full splits, every
  evaluation description, upstream aggregation.
- `run_released_checkpoint_eval` (`--backend hf_peft`, labelled
  `HF/PEFT Port`, or `HF/PEFT Port (Subsample)` when `--eval-limit > 0`):
  the same vendored LoRA generation and `vllm_eval.eval(...)` sample builders
  and graders, with generation rebound to the HF + PEFT backend.

`run_benchmark_suite` is shared by the port and the reconstruction runner.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from .eval import BENCHMARK_ORDER
from .hf_fishfarm_backend import (
    HFPeftSession,
    install_hf_eval_backend,
    load_sakana_vllm_eval,
    primary_metric,
)
from .recon_report import build_recon_comparison_table, reproduction_label
from .released_checkpoint import RELEASED_FILES, VLLM_054_RSLORA_NOTE, strict_bind
from .runtime import (
    EXPERIMENT_ROOT,
    chdir_for,
    free_cuda,
    prefer_sdpa_attention,
    prepare_work_dir,
    write_json_atomic,
)

logger = logging.getLogger(__name__)

N_DETAIL_SAMPLES = 5
BENCHMARKS_ALL = "all"
UPSTREAM_PERF_KEYS: tuple[str, ...] = (
    "acc",
    "humaneval_base_pass@1",
    "mbpp_base_pass@1",
)


def parse_benchmarks(spec: str) -> tuple[str, ...]:
    """`all` or a comma-separated subset of the ten benchmarks (in table order)."""
    if not spec or spec.strip() == BENCHMARKS_ALL:
        return BENCHMARK_ORDER
    wanted = [b.strip() for b in spec.split(",") if b.strip()]
    unknown = [b for b in wanted if b not in BENCHMARK_ORDER]
    if unknown or not wanted:
        raise ValueError(f"Unknown benchmarks {unknown}; use {BENCHMARK_ORDER} or all.")
    return tuple(b for b in BENCHMARK_ORDER if b in wanted)


def parse_upstream_eval_results(
    save_dir: Path, benchmarks: Sequence[str], *, split: str = "eval_descs"
) -> dict[str, Any]:
    """Per-benchmark mean (x100) over `split` LoRAs from upstream result files."""
    import json

    scores: dict[str, float] = {}
    counts: dict[str, int] = {}
    for bench in benchmarks:
        path = save_dir / "eval_results" / f"{bench}_eval_results.json"
        rows = json.loads(path.read_text(encoding="utf-8"))[bench]
        vals = []
        for row in rows:
            if row.get("split") != split:
                continue
            res = row["results"]
            key = next(k for k in UPSTREAM_PERF_KEYS if k in res)
            vals.append(100.0 * float(res[key]))
        if not vals:
            raise ValueError(f"{path} has no {split!r} rows.")
        scores[bench] = math.fsum(vals) / len(vals)
        counts[bench] = len(vals)
    if set(benchmarks) == set(BENCHMARK_ORDER):
        scores["avg"] = math.fsum(scores[b] for b in benchmarks) / len(benchmarks)
    return {"scores": scores, "n_loras_per_benchmark": counts, "split": split}


def benchmark_descriptions(
    eval_ds_info: Mapping[str, Any] | None,
    *,
    per_benchmark: int,
    benchmarks: Sequence[str] = BENCHMARK_ORDER,
) -> dict[str, list[str]]:
    """Pick the first `per_benchmark` evaluation descriptions per benchmark.

    Uses the checkpoint's own `eval_ds_info` when it carries descriptions and
    falls back to `splits/lots_of_loras_490.json` (same upstream texts).
    """
    from .data import load_lots_of_loras_split

    if per_benchmark < 1:
        raise ValueError("per_benchmark must be >= 1.")
    fallback = load_lots_of_loras_split()["published_split"]["downstream_benchmarks"]
    out: dict[str, list[str]] = {}
    for bench in benchmarks:
        info = (eval_ds_info or {}).get(bench) or {}
        descs = list(info.get("descriptions") or fallback[bench]["descriptions"])
        if not descs:
            raise ValueError(f"No descriptions available for {bench!r}.")
        out[bench] = descs[:per_benchmark]
    return out


def generate_benchmark_loras(
    gen_fn: Callable[[str, str], None],
    descs_by_bench: Mapping[str, Sequence[str]],
    out_root: Path,
) -> dict[str, list[str]]:
    """Call `gen_fn(lora_dir, description)` for every benchmark description."""
    lora_dirs: dict[str, list[str]] = {}
    for bench, descs in descs_by_bench.items():
        lora_dirs[bench] = []
        for i, desc in enumerate(descs):
            lora_dir = out_root / bench / "eval_descs" / f"lora_{i}"
            gen_fn(str(lora_dir), desc)
            lora_dirs[bench].append(str(lora_dir))
    return lora_dirs


def run_benchmark_suite(
    vllm_eval: Any,
    session: HFPeftSession,
    *,
    model_dir: str,
    chat_template: str | None,
    lora_dirs_by_bench: Mapping[str, Sequence[str]] | None,
    benchmarks: Sequence[str] = BENCHMARK_ORDER,
    use_icl: bool = False,
) -> dict[str, Any]:
    """Score each benchmark; LoRA scores are averaged over descriptions."""
    install_hf_eval_backend(vllm_eval, session)
    run_eval = vllm_eval.eval
    details: dict[str, Any] = {}
    scores: dict[str, float] = {}
    for bench in benchmarks:
        lora_dirs = (
            None if lora_dirs_by_bench is None else list(lora_dirs_by_bench[bench])
        )
        results = run_eval(
            model_dir,
            lora_dirs,
            bench,
            chat_template,
            gpu_memory_utilization=0.6,
            ds_kwargs=None,
            use_icl=use_icl,
        )
        per_lora: list[dict[str, Any]] = []
        for key, task_result in results.items():
            metric, value = primary_metric(task_result)
            per_lora.append(
                {
                    "adapter": key,
                    "metric": metric,
                    "score": value,
                    "n_samples": len(task_result.sample_details),
                    "sample_details": _jsonable(
                        task_result.sample_details[:N_DETAIL_SAMPLES]
                    ),
                }
            )
        if not per_lora:
            raise RuntimeError(f"Benchmark {bench!r} returned no results.")
        scores[bench] = math.fsum(p["score"] for p in per_lora) / len(per_lora)
        details[bench] = {"mean": scores[bench], "per_adapter": per_lora}
        logger.info("%s: %.2f", bench, scores[bench])
    if set(benchmarks) == set(BENCHMARK_ORDER):
        scores["avg"] = math.fsum(scores[b] for b in benchmarks) / len(benchmarks)
    return {
        "scores": scores,
        "details": details,
        "eval_limit": session.eval_limit,
        "backend_stats": dict(session.stats),
    }


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    return str(obj)


def run_released_checkpoint_eval(
    ckpt_path: Path,
    run_dir: Path,
    *,
    descs_per_benchmark: int = 3,
    eval_limit: int = 0,
    batch_size: int = 16,
    include_base: bool = True,
    benchmarks: Sequence[str] = BENCHMARK_ORDER,
    device: str = "cuda",
) -> dict[str, Any]:
    """HF/PEFT port: released-T2L LoRAs per description, scored per benchmark."""
    vllm_eval = load_sakana_vllm_eval()
    prefer_sdpa_attention()
    import tempfile

    from hyper_llm_modulator.hyper_modulator import load_hypermod_checkpoint
    from hyper_llm_modulator.utils import get_layers
    from hyper_llm_modulator.utils.eval_hypermod import gen_and_save_lora

    with tempfile.TemporaryDirectory(prefix="sakana_t2l_", dir="/tmp") as tmp_root:
        staged = stage_official_release_dir(ckpt_path.parent, Path(tmp_root))
        staged_ckpt = staged / ckpt_path.name
        restore = chdir_for(prepare_work_dir(Path(tmp_root) / "work", EXPERIMENT_ROOT))
        try:
            (
                args,
                hypermod,
                model,
                tokenizer,
                emb_model,
                emb_tokenizer,
                fmt_fn,
                pool_fn,
            ) = load_hypermod_checkpoint(str(staged_ckpt), device)
            import torch

            binding = strict_bind(
                hypermod,
                torch.load(str(staged_ckpt), map_location=device, weights_only=True),
            )

            layer_indices = torch.tensor(
                range(len(get_layers(model))), dtype=torch.long, device=device
            )
            descs = benchmark_descriptions(
                getattr(args, "eval_ds_info", None),
                per_benchmark=descs_per_benchmark,
                benchmarks=benchmarks,
            )
            gen_fn = partial(
                _gen_released_lora,
                gen_and_save_lora,
                dict(
                    model_dir=args.model_dir,
                    device=device,
                    layer_indices=layer_indices,
                    emb_model=emb_model,
                    emb_tokenizer=emb_tokenizer,
                    task_desc_format_fn=fmt_fn,
                    pooling_fn=pool_fn,
                    hypermod=hypermod,
                ),
            )
            lora_dirs = generate_benchmark_loras(
                gen_fn, descs, run_dir / "generated_loras"
            )
            chat_template = tokenizer.chat_template
            del hypermod, emb_model, emb_tokenizer, gen_fn
            free_cuda()
            model.config.output_hidden_states = False
            session = HFPeftSession(
                model,
                tokenizer,
                model_dir=str(args.model_dir),
                batch_size=batch_size,
                eval_limit=eval_limit,
                vllm_054_lora_scaling=True,
            )
            t2l = run_benchmark_suite(
                vllm_eval,
                session,
                model_dir=str(args.model_dir),
                chat_template=chat_template,
                lora_dirs_by_bench=lora_dirs,
                benchmarks=benchmarks,
            )
            write_json_atomic(run_dir / "released_t2l_scores.json", t2l)
            base = None
            if include_base:
                base = run_benchmark_suite(
                    vllm_eval,
                    session,
                    model_dir=str(args.model_dir),
                    chat_template=chat_template,
                    lora_dirs_by_bench=None,
                    benchmarks=benchmarks,
                )
                write_json_atomic(run_dir / "base_model_scores.json", base)
        finally:
            restore()
    label = reproduction_label("hf_peft", eval_limit)
    table = build_recon_comparison_table(
        official_repro=t2l["scores"],
        official_label=label,
        benchmarks=benchmarks,
    )
    return {
        "backend": "hf_peft",
        "reproduction_label": label,
        "lora_scaling": VLLM_054_RSLORA_NOTE,
        "checkpoint_binding": binding,
        "benchmarks": list(benchmarks),
        "base_model": str(args.model_dir),
        "descriptions": descs,
        "released_t2l": t2l["scores"],
        "base": None if base is None else base["scores"],
        "comparison_table": table,
        "eval_limit": int(eval_limit),
        "descs_per_benchmark": int(descs_per_benchmark),
    }


def _gen_released_lora(
    gen_and_save_lora: Callable[..., None],
    fixed: Mapping[str, Any],
    lora_dir: str,
    task_desc: str,
) -> None:
    gen_and_save_lora(lora_dir=lora_dir, task_desc=task_desc, **fixed)


def stage_official_release_dir(ckpt_dir: Path, staging_root: Path) -> Path:
    """Copy released files into a path free of `'checkpoint'` in any ancestor.

    Upstream `hyper_modulator.py:966` and `res_aggregator.py:19` call
    `path.split("checkpoint")[0]`, which corrupts any path whose directory or
    ancestor contains the substring `'checkpoint'`.
    """
    import shutil

    local = Path(staging_root) / "release"
    if "checkpoint" in str(local):
        raise ValueError(f"Staging path must not contain 'checkpoint': {local}")
    local.mkdir(parents=True, exist_ok=True)
    for name in RELEASED_FILES:
        shutil.copy2(Path(ckpt_dir) / name, local / name)
    return local


def run_official_vllm_eval(
    ckpt_dir: Path,
    run_dir: Path,
    *,
    benchmarks: Sequence[str] = BENCHMARK_ORDER,
    include_base: bool = True,
    seed: int = 42,
    device: str = "cuda",
) -> dict[str, Any]:
    """Exact upstream path: `eval_hypermod_checkpoint(full_eval=True,
    use_icl=False)` under the official `vllm==0.5.4` engine."""
    import shutil
    import tempfile

    from .released_checkpoint import install_checkpoint_binding
    from .runtime import (
        STUBBED_MODULES,
        install_optional_import_stubs,
        set_deterministic,
        setup_import_paths,
    )

    setup_import_paths()
    import vllm  # noqa: F401  (the official engine must be installed, never stubbed)

    install_optional_import_stubs()
    if "vllm" in STUBBED_MODULES:
        raise RuntimeError("The official path needs the real vllm engine.")
    prefer_sdpa_attention()
    from hyper_llm_modulator.utils import eval_hypermod

    run_dir.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {"hf_loader_attn_implementation": "sdpa"}
    with tempfile.TemporaryDirectory(prefix="sakana_t2l_", dir="/tmp") as tmp_root:
        local = stage_official_release_dir(ckpt_dir, Path(tmp_root))
        work_dir = prepare_work_dir(Path(tmp_root) / "work", EXPERIMENT_ROOT)
        if "checkpoint" in str(work_dir):
            raise ValueError(f"Work path must not contain 'checkpoint': {work_dir}")
        restore = chdir_for(work_dir)
        unwrap = install_checkpoint_binding(
            eval_hypermod, benchmarks=list(benchmarks), receipt=receipt
        )
        try:
            set_deterministic(seed)
            upstream = eval_hypermod.eval_hypermod_checkpoint(
                str(local / "hypermod.pt"), device, 0, full_eval=True, use_icl=False
            )
            t2l = parse_upstream_eval_results(local, benchmarks)
            if (local / "eval_results").is_dir():
                shutil.copytree(
                    local / "eval_results",
                    run_dir / "upstream_eval_results",
                    dirs_exist_ok=True,
                )
            free_cuda()
            base = None
            if include_base:
                base = _vllm_base_scores(
                    eval_hypermod, receipt, benchmarks, local, run_dir
                )
        finally:
            unwrap()
            restore()
    label = reproduction_label("vllm", 0)
    write_json_atomic(run_dir / "released_t2l_scores.json", t2l)
    return {
        "backend": "vllm",
        "reproduction_label": label,
        "lora_scaling": VLLM_054_RSLORA_NOTE,
        "hf_loader_attn_implementation": "sdpa",
        "checkpoint_binding": receipt,
        "benchmarks": list(benchmarks),
        "upstream_summary": _jsonable(upstream),
        "released_t2l": t2l["scores"],
        "n_loras_per_benchmark": t2l["n_loras_per_benchmark"],
        "base": None if base is None else base["scores"],
        "comparison_table": build_recon_comparison_table(
            official_repro=t2l["scores"],
            official_label=label,
            benchmarks=benchmarks,
        ),
        "eval_limit": 0,
    }


def _vllm_base_scores(
    eval_hypermod: Any,
    receipt: Mapping[str, Any],
    benchmarks: Sequence[str],
    local: Path,
    run_dir: Path,
) -> dict[str, Any]:
    """Base model on the same full splits through the official engine."""
    import yaml
    from hyper_llm_modulator.utils.model_loading import get_tokenizer

    args = yaml.safe_load((local / "args.yaml").read_text(encoding="utf-8"))
    model_dir = str(args["model_dir"])
    chat_template = get_tokenizer(model_dir).chat_template
    scores: dict[str, float] = {}
    for bench in benchmarks:
        out = eval_hypermod.eval(
            model_dir,
            None,
            bench,
            chat_template,
            gpu_memory_utilization=0.6,
            ds_kwargs=None,
            use_icl=False,
        )
        scores[bench] = primary_metric(next(iter(out.values())))[1]
        del out
        free_cuda()
    if set(benchmarks) == set(BENCHMARK_ORDER):
        scores["avg"] = math.fsum(scores[b] for b in benchmarks) / len(benchmarks)
    write_json_atomic(run_dir / "base_model_scores.json", {"scores": scores})
    return {"scores": scores, "binding": dict(receipt)}
