"""Balanced metadata screening of the expanded census. No remote code execution."""

import csv
import hashlib
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import requests

QUERY = """
with candidates as (
 select id,modality,bracket,n,case when peft then 'PEFT' when architecture like 'MoE%' then 'MoE' else 'dense' end as kind,
 md5('y1-20261214:'||id) as sort_key
 from detail where raw and (peft and lora_signal or not peft and architecture != 'unclassified')
), ranked as (
 select *,row_number() over(partition by modality,bracket,kind order by sort_key,id) as pos from candidates
)
select id,modality,bracket,n,kind from ranked order by pos,sort_key,id limit 500
"""


def screen(row):
    repo, modality, bracket, n, kind = row
    out = {
        "repo": repo,
        "modality": modality,
        "scale": bracket,
        "parameters": n,
        "kind": kind,
        "revision": "",
        "status": "unsupported_schema",
        "evidence": "",
        "config_sha256": "",
    }
    try:
        r = requests.get("https://huggingface.co/api/models/" + repo, timeout=12)
        if r.status_code in (401, 403) or (r.ok and r.json().get("gated")):
            return dict(
                out, status="gated_or_restricted", evidence="gated or access denied"
            )
        r.raise_for_status()
        meta = r.json()
        rev = out["revision"] = meta["sha"]
        files = {x["rfilename"] for x in meta["siblings"]}
        config = "adapter_config.json" if kind == "PEFT" else "config.json"
        if config not in files:
            return dict(out, evidence="missing root " + config)
        r = requests.get(
            f"https://huggingface.co/{repo}/resolve/{rev}/{config}", timeout=15
        )
        if r.status_code in (401, 403):
            return dict(out, status="gated_or_restricted", evidence="config restricted")
        r.raise_for_status()
        cfg = r.json()
        out["config_sha256"] = hashlib.sha256(r.content).hexdigest()
        if kind == "PEFT":
            if (
                cfg.get("peft_type") == "LORA"
                and cfg.get("base_model_name_or_path")
                and "adapter_model.safetensors" in files
            ):
                return dict(
                    out, status="peft_hot_swap", evidence="LoRA file and declared base"
                )
        elif (
            not cfg.get("auto_map")
            and cfg.get("model_type")
            and files.intersection(
                {"model.safetensors", "model.safetensors.index.json"}
            )
        ):
            if n and n > 20e9:
                return dict(
                    out, status="sharded_frontier", evidence="over 40 GB at BF16"
                )
            if kind == "MoE":
                return dict(out, status="moe_routed", evidence=cfg["model_type"])
            if n and n > 0 and not cfg.get("quantization_config"):
                return dict(
                    out, status="executable_single_gpu", evidence=cfg["model_type"]
                )
        out["evidence"] = "unconfirmed schema, count or quantization"
    except requests.RequestException as exc:
        out["evidence"] = (
            str(exc.response.status_code)
            if exc.response is not None
            else type(exc).__name__
        )
    return out


if __name__ == "__main__":
    rows = duckdb.connect(sys.argv[1], read_only=True).execute(QUERY).fetchall()
    with ThreadPoolExecutor(7) as pool:
        data = list(pool.map(screen, rows))
    for delay in (30, 90, 180):
        failed = [
            i
            for i, x in enumerate(data)
            if x["evidence"]
            in ("429", "502", "503", "504", "ReadTimeout", "ConnectionError")
        ]
        if not failed:
            break
        time.sleep(delay)
        for i in failed:
            data[i] = screen(rows[i])
    assert len({x["repo"] for x in data}) == 500
    with Path("/pilot/release/readiness.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print(
        Counter(x["status"] for x in data),
        Counter(x["evidence"] for x in data).most_common(10),
    )
