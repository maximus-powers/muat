"""Create the input ledger on the CPU before the single launch."""

import json
import random
import shutil
from pathlib import Path

import duckdb

from stage import MODELS, ROOT, sha

ATLAS = Path("/atlas/atlas_v1")
OUT = Path("/pilot/release")
SEED = 20261214


def splits(anchors, field):
    groups = {}
    for i, a in enumerate(anchors):
        groups.setdefault(a[field], []).append(i)
    repeated = [v for v in groups.values() if len(v) > 1][:12]
    fit = [v[0] for v in repeated]
    seen = [v[1] for v in repeated]
    fresh = [v[0] for v in groups.values() if v[0] not in fit]
    fit += fresh[: 32 - len(fit)]
    query = seen + fresh[32 - len(seen) : 64 - 2 * len(seen)]
    rest = sorted(set(range(128)) - set(fit + query))
    assert len(fit) == len(query) == 32 and len(rest) == 64
    return {"support": fit, "query": query, "seen": seen, "protection": rest[:32]}


def tasks():
    rows = []
    for task in ("lol_379", "lol_400"):
        seen = set()
        for split, n in [("train", 64), ("test", 128)]:
            file = next((ROOT / (task + "_data")).glob(split + "*.parquet"))
            samples = duckdb.sql(
                f"select * from '{file}' order by md5(id || '{SEED}')"
            ).fetchall()
            count = 0
            for text, answers, key in samples:
                prompt = (
                    text.split("Positive Example")[0].strip()
                    + "\n"
                    + text.split("Now complete the following example -")[-1].strip()
                )
                if prompt in seen:
                    continue
                seen.add(prompt)
                rows.append(
                    {
                        "task": task,
                        "split": split,
                        "id": key,
                        "prompt": prompt,
                        "gold": answers[0],
                    }
                )
                count += 1
                if count == n:
                    break
            assert count == n
    return rows


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(
        next((ATLAS / "trunk").glob("*.safetensors")), OUT / "trunk.safetensors"
    )
    shutil.copy(ATLAS / "rosetta_meta.json", ROOT / "anchors.json")
    anchors = json.loads((ROOT / "anchors.json").read_text())["anchors"]
    media = {}
    for i in range(128):
        for ext in ["png", "wav"]:
            p = ATLAS / "media" / f"{i}.{ext}"
            shutil.copy(p, ROOT / p.name)
            media[p.name] = sha(p)
    rows = tasks()
    (ROOT / "tasks.json").write_text(json.dumps(rows))
    return {
        "media": media,
        "tasks": [r["id"] for r in rows],
        "inputs": {p: sha(ROOT / p) for p in ["tasks.json", "anchors.json"]},
        "panels": {
            k: splits(anchors, f)
            for k, f in [("vision", "label"), ("audio", "audio_cue")]
        },
    }


def freeze():
    data = json.loads((ROOT / "design.json").read_text())
    keys = [*MODELS, "lol_379", "lol_400", "lol_379_data", "lol_400_data"]
    data.update(
        models={k: json.loads((ROOT / (k + ".json")).read_text()) for k in keys},
        seed=SEED,
        upstream="2c05e3600b75feb0025a95968caeb8270dedbd30",
        census="309eba7bcc2c989acba6ad475a1fce4eba8807fa",
        artifacts={
            p: sha(OUT / p)
            for p in ("readiness.csv", "trunk.safetensors", "atlas.json")
        },
        code={
            p.name: sha(p)
            for p in sorted(Path(".").glob("*.py"))
            if p.name not in ("app.py", "deploy.py")
        },
        rules=json.loads(Path("rules.json").read_text()),
    )
    for key in ("olmoe", "qwen"):
        seed = random.SystemRandom().randrange(2**62)
        p = ROOT / (key + ".seed")
        p.write_text(str(seed))
        data[key + "_seed_sha256"] = sha(p)
    p = Path("preregistration.json")
    with p.open("x") as f:
        json.dump(data, f, sort_keys=True, indent=2)
    shutil.copy(p, OUT / p.name)
    print(sha(p))


if __name__ == "__main__":
    (ROOT / "design.json").write_text(json.dumps(prepare()))
