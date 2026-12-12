"""Deterministic zero-GPU metadata, adapter, and family-overlap census for
Sakana AI's Text-to-LoRA (arXiv:2506.06105) and Lots-of-LoRAs
(Mistral-7B-Instruct-v0.2).

Uses Python 3.10+ stdlib only, downloads zero weight binaries (.safetensors/.bin),
and writes canonical deterministic JSON (indent=2, sort_keys=True).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import re
import sys
import tarfile
import time
from typing import Any
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

SAKANA_REPO = "SakanaAI/text-to-lora"
SAKANA_COMMIT_API = f"https://api.github.com/repos/{SAKANA_REPO}/commits/main"
SAKANA_TARBALL_URL = (
    f"https://codeload.github.com/{SAKANA_REPO}/tar.gz/refs/heads/main"
)
SAKANA_CONFIG_RAW_URL = (
    f"https://raw.githubusercontent.com/{SAKANA_REPO}/main/"
    "configs/hyper_lora_decontam_lol_tasks.yaml"
)
SAKANA_ORACLE_CFG_RAW_URL = (
    f"https://raw.githubusercontent.com/{SAKANA_REPO}/main/"
    "configs/lora_gsm8k.yaml"
)

LOL_INDEX_API = (
    "https://huggingface.co/api/datasets/Lots-of-LoRAs/lots_of_loras_index"
)
LOL_INDEX_YAML_URL = (
    "https://huggingface.co/datasets/Lots-of-LoRAs/lots_of_loras_index/"
    "resolve/main/lots_of_loras_index.yaml"
)
LOL_MODELS_API = (
    "https://huggingface.co/api/models"
    "?author=Lots-of-LoRAs&limit=1000&full=true"
)
EXPECTED_LOL_INDEX_SHA256 = (
    "3edd5f4d4b3a7c8e0c2b31e646f6691e08d89d0d1f29206bb77963c11115f00f"
)

SNI_README_URL = (
    "https://raw.githubusercontent.com/allenai/natural-instructions/"
    "master/tasks/README.md"
)
SNI_TASK_RAW_PREFIX = (
    "https://raw.githubusercontent.com/allenai/natural-instructions/"
    "master/tasks/"
)

EXPECTED_UNSEEN_VAL_TASKS = [
    "lol_701",
    "lol_706",
    "lol_710",
    "lol_726",
    "lol_035",
    "lol_039",
    "lol_202",
    "lol_304",
    "lol_362",
    "lol_614",
    "lol_1557",
]

EXPECTED_DOWNSTREAM_BENCHMARKS = [
    "arc_challenge",
    "arc_easy",
    "boolq",
    "gsm8k",
    "hellaswag",
    "humaneval",
    "mbpp",
    "openbookqa",
    "piqa",
    "winogrande",
]

# Explicit canonicalization from raw SNI Source strings to unified
# upstream source_group_id values.
RAW_SOURCE_TO_CANONICAL: dict[str, str] = {
    "measuring_massive_multitask_language_understanding": "mmmlu",
    "multinli": "mnli",
    "qasc": "qasc",
    "eqasc": "qasc",
    "openbookqa": "openbookqa",
    "winogrande": "winogrande",
    "winograd_wsc": "winograd_wsc",
    "wsc_fiexed": "winograd_wsc",
    "enhanced_wsc": "winograd_wsc",
    "wsc; enhanced_wsc": "winograd_wsc",
    "wiki_auto": "wiki_auto",
    "wiki_auto_all_data": "wiki_auto",
    "xcsr": "xcsr",
    "x_csr": "xcsr",
    "paws": "paws",
    "paws_x": "paws",
    "snli": "snli",
    "e_snli": "snli",
    "roc_stories": "rocstories",
    "rocstories": "rocstories",
    "aqua": "aqua_mathqa",
    "mathqa": "aqua_mathqa",
    "nlu_asdiv_dataset": "mawps_asdiv",
    "mathmatics_dataset": "mathematics_dataset",
    "librispeech_asr,": "librispeech_asr",
    "lj_speec": "ljspeech",
    "squad_1.1": "squad",
    "xquad": "squad",
    "disfl_qa": "squad",
    "amazon_fine_food_reviews": "amazon_reviews",
    "amazon_polarity": "amazon_reviews",
    "amazon_us_reviews": "amazon_reviews",
    "multilingual_amazon_reviews": "amazon_reviews",
    "yelp_polarity": "yelp_reviews",
    "yelp_restaurant_review": "yelp_reviews",
    "yelp_review_full": "yelp_reviews",
    "universal_dependencies___english_dependency_treebank": "ud_ewt",
    "human_ratings_of_natural_language_generation_outputs": "hrngo",
    "question_&_answer_zre": "qa_zre",
    "scitailv1.1": "scitail",
    "prepositional_paraprasing": "prepositional_paraphrasing",
    "essential": "essential_terms_science",
}

# Direct Tier-1 sealed downstream benchmark derivatives (same benchmark corpus).
TIER1_BENCHMARK_DERIVATIVES: dict[str, dict[str, str]] = {
    "winogrande": {
        "benchmark": "winogrande",
        "reason": (
            "Direct SNI task derived from WinoGrande "
            "(leaderboard.allenai.org/winogrande)."
        ),
    },
    "openbookqa": {
        "benchmark": "openbookqa",
        "reason": (
            "Direct SNI tasks derived from OpenBookQA "
            "(allenai.org/data/open-book-qa); missed by Sakana because "
            "slugs abbreviate openbookqa as obqa."
        ),
    },
}

# Tier-2 upstream predecessor / lineage-cousin families of Sakana's 10
# downstream benchmarks. Excluded in strict family_disjoint_decontaminated_split.
TIER2_BENCHMARK_COUSINS: dict[str, dict[str, str]] = {
    "swag": {
        "benchmark": "hellaswag",
        "reason": (
            "SWAG (Zellers et al. 2018) is the direct predecessor corpus "
            "to HellaSwag (Zellers et al. 2019)."
        ),
    },
    "essential_terms_science": {
        "benchmark": "arc_easy,arc_challenge",
        "reason": (
            "AI2 Essential Terms (Khashabi et al. 2017) is built on AI2 "
            "Elementary Science / Regents questions, ancestor to ARC."
        ),
    },
    "miscellaneous_science_qa": {
        "benchmark": "arc_easy,arc_challenge",
        "reason": (
            "SNI task047 elementary multiple-choice science QA shares "
            "AI2 Regents/science MCQ lineage with ARC."
        ),
    },
    "winograd_wsc": {
        "benchmark": "winogrande",
        "reason": (
            "Winograd Schema Challenge (WSC/Enhanced-WSC/WSC-Fixed) is "
            "the direct conceptual ancestor of WinoGrande."
        ),
    },
    "mwsc": {
        "benchmark": "winogrande",
        "reason": (
            "Modified Winograd Schema Challenge (MWSC) shares Winograd "
            "pronoun-disambiguation lineage with WinoGrande."
        ),
    },
    "winomt": {
        "benchmark": "winogrande",
        "reason": (
            "WinoMT is constructed from Winograd coreference templates "
            "(WinoBias + Winogender), cousin to WinoGrande."
        ),
    },
}

# Additional families overlapping MUAT's own 4-pillar D_eval (MMLU-Pro-64,
# ARC-Challenge-64, GSM8K-64, MATH-500-64, TheoremQA-64, HumanEval-64,
# MBPP-64, LiveCodeBench-64, IFEval-64, BBH-64).
MUAT_DEVAL_EXTRA_EXCLUSIONS: dict[str, dict[str, str]] = {
    "mmmlu": {
        "muat_subbenchmark": "MMLU-Pro-64",
        "reason": (
            "MMLU (hendrycks/test) is the direct upstream parent corpus "
            "of MMLU-Pro-64 in MUAT's general_knowledge D_eval pillar."
        ),
    },
}

# Secondary corpus-substrate relations documented for full transparency.
SECONDARY_SUBSTRATE_NOTES: dict[str, str] = {
    "glucose": (
        "GLUCOSE causal-explanation annotations are built on ROCStories "
        "sentences (shared text substrate with rocstories/timetravel/"
        "storycommonsense in train)."
    ),
    "timetravel": (
        "TimeTravel counterfactual rewrites are built on ROCStories."
    ),
    "storycommonsense": (
        "StoryCommonsense motivation annotations are built on ROCStories."
    ),
}

# Explicit pillar classification sets by canonical source_group_id.
CODING_REAL_FAMILIES = {"conala", "splash", "leetcode", "logic2text", "scan"}
CODING_STRICT_LANG_FAMILIES = {"conala", "splash", "leetcode"}

SCIENCE_MATH_MATH_FAMILIES = {
    "aqua_mathqa",
    "mathematics_dataset",
    "mawps_asdiv",
    "semeval_2019_task_10",
    "svamp",
}
SCIENCE_MATH_NAT_FAMILIES = {
    "haspart_kb",
    "propara",
    "qasc",
    "qasper",
    "quarel",
    "quartz",
    "sciq",
    "scitail",
}
SCIENCE_MATH_BIOMED_FAMILIES = {
    "ade_corpus_v2",
    "anem",
    "biocreative_v",
    "chemprot_corpus",
    "head_qa",
    "medical_question_pair_dataset",
    "ncbi_disease_corpus",
    "ohsumed",
    "pico",
    "pubmed_qa",
}
SCIENCE_MATH_FAMILIES = (
    SCIENCE_MATH_MATH_FAMILIES
    | SCIENCE_MATH_NAT_FAMILIES
    | SCIENCE_MATH_BIOMED_FAMILIES
)

GENERAL_KNOWLEDGE_FAMILIES = {
    "abductive_nli",
    "ambigqa",
    "atomic",
    "babi",
    "bard",
    "bless",
    "cod3s",
    "com2sense",
    "com_qa",
    "commongen",
    "copa",
    "cosmosqa",
    "country_json",
    "creak_2018",
    "dart",
    "dbpedia_14",
    "dream",
    "evalution",
    "event2mind",
    "freebase_qa",
    "glucose",
    "gooaq",
    "hotpotqa",
    "hybridqa",
    "indian_food_101",
    "inquisitive",
    "jeopardy",
    "lhoestq",
    "mocha",
    "multirc",
    "natural_questions",
    "numersense",
    "open_pi",
    "prost",
    "proto_qa",
    "qa_srl",
    "qa_zre",
    "root09",
    "ruletaker",
    "semeval_2020_task4",
    "social_iqa",
    "squad",
    "strategyqa",
    "subjqa",
    "tellmewhy",
    "tom_qa",
    "trianglecopa",
    "triviaqa",
    "web_nlg",
    "web_questions",
    "wiki_movies",
    "wiki_qa",
    "wordnet",
    "xcsr",
}


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def build_hf_headers() -> dict[str, str]:
    """Build HTTP headers for Hugging Face without ever logging tokens."""
    headers = {"User-Agent": "muat-stage1c-audit/1.0"}
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_url(
    url: str,
    headers: dict[str, str] | None = None,
    retries: int = 4,
    timeout: int = 30,
) -> tuple[bytes, dict[str, str]]:
    """Fetch URL with exponential backoff retry using urllib.request."""
    req_headers = {"User-Agent": "muat-stage1c-audit/1.0"}
    if headers:
        req_headers.update(headers)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read(), dict(resp.headers)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def _unquote_yaml_scalar(val: str) -> str:
    """Strip matching single/double YAML quotes and basic escapes."""
    text = val.strip()
    if len(text) >= 2 and text[0] == "'" and text[-1] == "'":
        return text[1:-1].replace("''", "'")
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        inner = text[1:-1]
        try:
            return json.loads(f'"{inner}"')
        except json.JSONDecodeError:
            return inner
    return text


def parse_lots_of_loras_index(yaml_text: str) -> dict[str, dict[str, str]]:
    """Pure-stdlib parser for Lots-of-LoRAs/lots_of_loras_index.yaml."""
    entries: dict[str, dict[str, str]] = {}
    cur_key: str | None = None
    for line in yaml_text.splitlines():
        if not line.strip() or line.strip().startswith("#"):
            continue
        if not line.startswith(" "):
            m_top = re.match(r"^['\"]?(\d+)['\"]?:\s*$", line.strip())
            if m_top:
                cur_key = m_top.group(1)
                entries[cur_key] = {}
            else:
                cur_key = None
        elif cur_key is not None:
            m_kv = re.match(r"^\s+([a-zA-Z0-9_]+):\s*(.*)$", line)
            if m_kv:
                entries[cur_key][m_kv.group(1)] = _unquote_yaml_scalar(
                    m_kv.group(2)
                )
    return entries


def parse_sakana_config(yaml_text: str) -> dict[str, Any]:
    """Pure-stdlib parser for Sakana hyper_lora_decontam_lol_tasks.yaml."""
    train_ds_names: list[str] = []
    eval_ds_info: dict[str, list[str]] = {}
    target_modules: list[str] = []
    scalars: dict[str, str] = {}

    section: str | None = None
    cur_eval: str | None = None
    in_descs = False

    for line in yaml_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not line.startswith(" "):
            section = None
            cur_eval = None
            in_descs = False
            if stripped == "train_ds_names:":
                section = "train_ds_names"
            elif stripped == "eval_ds_info:":
                section = "eval_ds_info"
            elif stripped == "target_modules:":
                section = "target_modules"
            elif ":" in stripped:
                key, val = stripped.split(":", 1)
                val_no_comment = val.split("#", 1)[0].strip()
                if val_no_comment:
                    scalars[key.strip()] = _unquote_yaml_scalar(val_no_comment)
            continue

        if section == "train_ds_names":
            m_item = re.match(r"^\s+-\s+(\S+)", line)
            if m_item:
                train_ds_names.append(_unquote_yaml_scalar(m_item.group(1)))
        elif section == "target_modules":
            m_mod = re.match(r"^\s+-\s+(\S+)", line)
            if m_mod:
                target_modules.append(_unquote_yaml_scalar(m_mod.group(1)))
        elif section == "eval_ds_info":
            m_eval = re.match(r"^  ([a-zA-Z0-9_]+):\s*(.*)$", line)
            if m_eval:
                cur_eval = m_eval.group(1)
                eval_ds_info[cur_eval] = []
                in_descs = False
                continue
            if re.match(r"^    descriptions:\s*$", line):
                in_descs = True
                continue
            if in_descs and cur_eval is not None:
                m_desc = re.match(r"^      -\s+(.*)$", line)
                if m_desc:
                    eval_ds_info[cur_eval].append(
                        _unquote_yaml_scalar(m_desc.group(1))
                    )
                elif line.startswith("        ") and eval_ds_info[cur_eval]:
                    eval_ds_info[cur_eval][-1] = (
                        eval_ds_info[cur_eval][-1] + " " + stripped
                    )

    return {
        "train_ds_names": train_ds_names,
        "eval_ds_info": eval_ds_info,
        "target_modules": target_modules,
        "scalars": scalars,
    }


def parse_task_metadata_yaml(yaml_text: str) -> dict[str, Any]:
    """Pure-stdlib parser for Sakana tasks/<task>/metadata.yaml."""
    assistant_prefill = ""
    descriptions: list[str] = []
    in_descs = False
    for line in yaml_text.splitlines():
        if line.startswith("assistant_prefill:"):
            raw_val = line.split(":", 1)[1].strip()
            assistant_prefill = _unquote_yaml_scalar(raw_val)
            in_descs = False
            continue
        if line.startswith("descriptions:"):
            in_descs = True
            continue
        if not line.startswith(" ") and not line.startswith("-"):
            in_descs = False
            continue
        if in_descs:
            m_item = re.match(r"^-\s+(.*)$", line)
            if m_item:
                descriptions.append(m_item.group(1).strip())
            elif line.startswith("  ") and descriptions:
                descriptions[-1] = descriptions[-1] + " " + line.strip()

    cleaned = [_unquote_yaml_scalar(d) for d in descriptions]
    return {
        "assistant_prefill": assistant_prefill,
        "descriptions": cleaned,
    }


def parse_sni_readme(readme_text: str) -> dict[str, dict[str, str]]:
    """Parse allenai/natural-instructions tasks/README.md keyed by slug."""
    by_slug: dict[str, dict[str, str]] = {}
    for line in readme_text.splitlines():
        if not line.startswith("`task"):
            continue
        parts = [p.strip() for p in line.split("|")]
        slug = parts[0].strip("`")
        by_slug[slug] = {
            "summary": parts[1] if len(parts) > 1 else "",
            "category": parts[2] if len(parts) > 2 else "",
            "domain": parts[3] if len(parts) > 3 else "",
            "input_language": parts[4] if len(parts) > 4 else "",
            "output_language": parts[5] if len(parts) > 5 else "",
        }
    return by_slug


def canonicalize_source_group(
    raw_sources: list[str],
    dataset_slug: str,
) -> str:
    """Map raw SNI Source list + dataset slug to canonical source_group_id."""
    raw_key = "|".join(s.lower().strip() for s in raw_sources)
    slug_l = dataset_slug.lower()

    # Handle known SNI Source metadata typos / overloaded labels first.
    if raw_key == "multilingual_ted" and "logic2text" in slug_l:
        return "logic2text"
    if raw_key == "pib" and ("story_cloze" in slug_l or "rocstories" in slug_l):
        return "rocstories"
    if raw_key == "missing" and "lhoestq" in slug_l:
        return "lhoestq"
    if raw_key == "dualrl" and "yelp" in slug_l:
        return "yelp_reviews"
    if raw_key == "defeasible_nli_atomic" and "snli" in slug_l:
        return "snli"
    if raw_key == "miscellaneous":
        if "science" in slug_l:
            return "miscellaneous_science_qa"
        if "paraphrasing" in slug_l:
            return "miscellaneous_paraphrasing"
        return f"miscellaneous_{slug_l}"
    if raw_key.startswith("country_") and raw_key.endswith("_dataset"):
        return "country_json"

    if raw_key in RAW_SOURCE_TO_CANONICAL:
        return RAW_SOURCE_TO_CANONICAL[raw_key]
    if raw_key:
        return re.sub(r"[^a-z0-9_]+", "_", raw_key).strip("_")

    # Fallback to slug prefix if SNI Source were ever absent.
    m_slug = re.match(r"^task\d+_([a-z0-9-]+)", slug_l)
    return m_slug.group(1) if m_slug else slug_l


def classify_pillar(source_group_id: str) -> str:
    """Assign each canonical source_group_id to one of the 4 MUAT pillars."""
    if source_group_id in CODING_REAL_FAMILIES:
        return "coding"
    if source_group_id == "synthetic":
        return "coding_synthetic_algorithmic"
    if source_group_id in SCIENCE_MATH_FAMILIES:
        return "science_math"
    if source_group_id in GENERAL_KNOWLEDGE_FAMILIES:
        return "general_knowledge"
    return "knowledge_work_if"


def fetch_all_lol_models(hf_headers: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Paginate HF author=Lots-of-LoRAs models API via Link rel='next'."""
    url: str | None = LOL_MODELS_API
    models_by_id: dict[str, dict[str, Any]] = {}
    pages = 0
    while url:
        pages += 1
        body, hdrs = fetch_url(url, headers=hf_headers)
        items = json.loads(body.decode("utf-8"))
        for item in items:
            model_id = item.get("id")
            if model_id:
                models_by_id[model_id] = item
        link_hdr = hdrs.get("Link") or hdrs.get("link") or ""
        m_next = re.search(r'<([^>]+)>;\s*rel="next"', link_hdr)
        url = m_next.group(1) if m_next else None
    logger.info(
        "Fetched %d Lots-of-LoRAs model entries across %d API pages.",
        len(models_by_id),
        pages,
    )
    return models_by_id


def fetch_adapter_and_sni_meta(
    lol_id: str,
    task_num: str,
    dataset_slug: str,
    hf_headers: dict[str, str],
) -> dict[str, Any]:
    """Fetch tiny adapter_config.json + 1.5 KB SNI header for one task."""
    repo_id = f"Lots-of-LoRAs/Mistral-7B-Instruct-v0.2-4b-r16-task{task_num}"
    ac_url = f"https://huggingface.co/{repo_id}/resolve/main/adapter_config.json"
    ac_bytes, _ = fetch_url(ac_url, headers=hf_headers)
    ac_json = json.loads(ac_bytes.decode("utf-8"))

    sni_url = f"{SNI_TASK_RAW_PREFIX}{dataset_slug}.json"
    sni_bytes, _ = fetch_url(
        sni_url,
        headers={"Range": "bytes=0-1500"},
    )
    sni_chunk = sni_bytes.decode("utf-8", errors="ignore")

    def _extract_json_str_list(field: str) -> list[str]:
        m_fld = re.search(rf'"{field}":\s*\[(.*?)\]', sni_chunk, re.S)
        if not m_fld:
            return []
        return re.findall(r'"([^"]+)"', m_fld.group(1))

    return {
        "lol_id": lol_id,
        "repo_id": repo_id,
        "adapter_config_sha256": sha256_bytes(ac_bytes),
        "adapter_config": ac_json,
        "sni_sources_raw": _extract_json_str_list("Source"),
        "sni_urls_raw": _extract_json_str_list("URL"),
        "sni_categories_header": _extract_json_str_list("Categories"),
        "sni_reasoning_header": _extract_json_str_list("Reasoning"),
    }


def build_family_disjoint_split(
    clean_families: dict[str, list[str]],
) -> dict[str, Any]:
    """Build deterministic 100% source_group_id-disjoint train/dev/test splits.

    Assigns whole families (never splitting a source_group_id) using stable
    SHA-256 ordering, keeping oversized hub families (>15 tasks: mmmlu,
    synthetic, atomic) in train so dev and held-out-family splits remain
    balanced and representative across diverse source families.
    """
    pinned_train = sorted(
        fam for fam, tasks in clean_families.items() if len(tasks) > 15
    )
    eligible = [
        fam for fam in clean_families if fam not in set(pinned_train)
    ]
    eligible.sort(
        key=lambda f: hashlib.sha256(
            f"stage1c_family_split_v1:{f}".encode("utf-8")
        ).hexdigest()
    )

    n_total_fams = len(clean_families)
    n_dev_fams = max(1, round(n_total_fams * 0.10))
    n_test_fams = max(1, round(n_total_fams * 0.10))

    dev_fams = sorted(eligible[:n_dev_fams])
    test_fams = sorted(eligible[n_dev_fams : n_dev_fams + n_test_fams])
    train_fams = sorted(pinned_train + eligible[n_dev_fams + n_test_fams :])

    assert set(train_fams).isdisjoint(dev_fams)
    assert set(train_fams).isdisjoint(test_fams)
    assert set(dev_fams).isdisjoint(test_fams)
    assert len(train_fams) + len(dev_fams) + len(test_fams) == n_total_fams

    def _expand(fams: list[str]) -> list[str]:
        out: list[str] = []
        for fam in fams:
            out.extend(clean_families[fam])
        return sorted(out, key=lambda s: int(s.split("_")[1]))

    train_tasks = _expand(train_fams)
    dev_tasks = _expand(dev_fams)
    test_tasks = _expand(test_fams)

    return {
        "split_hash_seed": "stage1c_family_split_v1",
        "oversized_families_pinned_to_train": pinned_train,
        "train_families": train_fams,
        "train_family_count": len(train_fams),
        "train_task_ids": train_tasks,
        "train_task_count": len(train_tasks),
        "dev_families": dev_fams,
        "dev_family_count": len(dev_fams),
        "dev_task_ids": dev_tasks,
        "dev_task_count": len(dev_tasks),
        "held_out_family_test_families": test_fams,
        "held_out_family_test_family_count": len(test_fams),
        "held_out_family_test_task_ids": test_tasks,
        "held_out_family_test_task_count": len(test_tasks),
        "cross_split_family_overlap_count": 0,
        "cross_split_task_overlap_count": 0,
    }


def build_qwen1p5b_4pillar_plan(
    clean_muat_families: dict[str, list[str]],
) -> dict[str, Any]:
    """Audit genuinely disjoint source families across MUAT's 4 pillars."""
    pillar_buckets: dict[str, list[str]] = {
        "coding": [],
        "science_math": [],
        "general_knowledge": [],
        "knowledge_work_if": [],
    }
    synthetic_bucket: list[str] = []

    for fam in sorted(clean_muat_families):
        pillar = classify_pillar(fam)
        if pillar == "coding_synthetic_algorithmic":
            synthetic_bucket.append(fam)
        else:
            pillar_buckets[pillar].append(fam)

    def _rank_families(fams: list[str], preferred: list[str]) -> list[str]:
        pref_set = [f for f in preferred if f in fams]
        rest = sorted(
            (f for f in fams if f not in set(pref_set)),
            key=lambda f: (-len(clean_muat_families[f]), f),
        )
        return pref_set + rest

    # Select representative, high-signal, 100% disjoint families per pillar.
    ranked_coding = _rank_families(
        pillar_buckets["coding"],
        ["conala", "splash", "leetcode", "logic2text", "scan"],
    )
    ranked_sci_math = _rank_families(
        pillar_buckets["science_math"],
        [
            "aqua_mathqa",
            "svamp",
            "mawps_asdiv",
            "semeval_2019_task_10",
            "mathematics_dataset",
            "sciq",
            "quartz",
            "quarel",
            "propara",
            "qasc",
            "scitail",
            "qasper",
            "pubmed_qa",
            "head_qa",
        ],
    )
    ranked_gk = _rank_families(
        pillar_buckets["general_knowledge"],
        [
            "triviaqa",
            "natural_questions",
            "squad",
            "hotpotqa",
            "strategyqa",
            "hybridqa",
            "jeopardy",
            "freebase_qa",
            "web_questions",
            "multirc",
            "cosmosqa",
            "social_iqa",
        ],
    )
    ranked_kw_if = _rank_families(
        pillar_buckets["knowledge_work_if"],
        [
            "mnli",
            "snli",
            "anli",
            "samsum",
            "gigaword",
            "jfleg",
            "zest",
            "break",
            "torque",
            "discofuse",
            "paws",
            "mrpc",
            "overruling",
            "opp_115",
        ],
    )

    real_coding_n = len(ranked_coding)
    coding_with_synth_n = real_coding_n + len(synthetic_bucket)
    strict_lang_coding_n = len(
        [f for f in ranked_coding if f in CODING_STRICT_LANG_FAMILIES]
    )

    # Balanced N across all 4 pillars if constrained strictly to Lots-of-LoRAs
    effective_n_real_only = min(
        real_coding_n,
        len(ranked_sci_math),
        len(ranked_gk),
        len(ranked_kw_if),
    )
    effective_n_with_synthetic = min(
        coding_with_synth_n,
        len(ranked_sci_math),
        len(ranked_gk),
        len(ranked_kw_if),
    )

    def _pack_entries(fams: list[str], limit: int) -> list[dict[str, Any]]:
        selected = fams[:limit]
        return [
            {
                "source_group_id": fam,
                "available_lol_task_count": len(clean_muat_families[fam]),
                "representative_lol_task_id": clean_muat_families[fam][0],
                "all_lol_task_ids": clean_muat_families[fam],
            }
            for fam in selected
        ]

    return {
        "target_design": "8_packs_x_4_pillars_32_disjoint_source_families",
        "excluded_for_muat_deval_firewall": {
            "tier1_sakana_benchmarks": sorted(TIER1_BENCHMARK_DERIVATIVES),
            "tier2_sakana_cousins": sorted(TIER2_BENCHMARK_COUSINS),
            "muat_deval_extra": sorted(MUAT_DEVAL_EXTRA_EXCLUSIONS),
            "note": (
                "mmmlu (42 tasks) is additionally excluded because MMLU is "
                "the direct parent corpus of MMLU-Pro-64 in MUAT D_eval."
            ),
        },
        "target_8_per_pillar_achievable_from_lol_alone": False,
        "bottleneck_pillar": "coding",
        "coding_shortfall_diagnosis": {
            "strict_programming_language_families_count": strict_lang_coding_n,
            "strict_programming_language_families": [
                f for f in ranked_coding if f in CODING_STRICT_LANG_FAMILIES
            ],
            "real_code_and_formal_translation_families_count": real_coding_n,
            "real_code_and_formal_translation_families": ranked_coding,
            "synthetic_algorithmic_pooled_family_count": len(synthetic_bucket),
            "synthetic_algorithmic_pooled_tasks_count": sum(
                len(clean_muat_families[f]) for f in synthetic_bucket
            ),
            "max_disjoint_coding_families_including_1_synthetic": (
                coding_with_synth_n
            ),
            "recommendation": (
                "Lots-of-LoRAs (490 tasks) contains only 5 genuinely disjoint "
                "non-synthetic coding/formal-code source families (conala, "
                "splash, leetcode, logic2text, scan) — or 6 if pooling all "
                "57 SNI synthetic program-execution scripts as 1 family, and "
                "only 3 strict programming-language corpora (conala, splash, "
                "leetcode). NEVER split synthetic or conala across multiple "
                "packs to fake N=8. Either (A) run an honest balanced "
                f"{effective_n_real_only}-pack x 4-pillar "
                f"({effective_n_real_only * 4} disjoint families; or "
                f"{effective_n_with_synthetic}x4="
                f"{effective_n_with_synthetic * 4} with 1 synthetic pack) "
                "within Lots-of-LoRAs, OR (B) supplement the coding pillar "
                "with 2-3 genuinely disjoint external coding corpora "
                "firewalled from HumanEval/MBPP/LiveCodeBench when training "
                "Qwen2.5-1.5B-Instruct LoRA packs."
            ),
        },
        "disjoint_clean_family_counts_by_pillar": {
            "coding_real_only": real_coding_n,
            "coding_including_1_synthetic_family": coding_with_synth_n,
            "science_math": len(ranked_sci_math),
            "general_knowledge": len(ranked_gk),
            "knowledge_work_if": len(ranked_kw_if),
        },
        "effective_balanced_packs_per_pillar_lol_only_real": (
            effective_n_real_only
        ),
        "effective_balanced_total_packs_lol_only_real": (
            effective_n_real_only * 4
        ),
        "effective_balanced_packs_per_pillar_lol_with_1_synthetic": (
            effective_n_with_synthetic
        ),
        "effective_balanced_total_packs_lol_with_1_synthetic": (
            effective_n_with_synthetic * 4
        ),
        "selected_disjoint_packs_by_pillar": {
            "coding_real_5": _pack_entries(ranked_coding, 8),
            "coding_optional_6th_synthetic": _pack_entries(synthetic_bucket, 1),
            "science_math_8": _pack_entries(ranked_sci_math, 8),
            "general_knowledge_8": _pack_entries(ranked_gk, 8),
            "knowledge_work_if_8": _pack_entries(ranked_kw_if, 8),
        },
        "all_clean_disjoint_families_by_pillar": {
            "coding": sorted(pillar_buckets["coding"]),
            "coding_synthetic_pooled": synthetic_bucket,
            "science_math": sorted(pillar_buckets["science_math"]),
            "general_knowledge": sorted(pillar_buckets["general_knowledge"]),
            "knowledge_work_if": sorted(pillar_buckets["knowledge_work_if"]),
        },
    }


def run_audit(output_json: Path, max_workers: int = 12) -> dict[str, Any]:
    """Execute complete deterministic audit and write canonical JSON."""
    hf_headers = build_hf_headers()

    logger.info("1/5 Fetching Sakana text-to-lora commit SHA and tarball...")
    gh_commit_bytes, _ = fetch_url(SAKANA_COMMIT_API)
    sakana_commit_sha = json.loads(gh_commit_bytes.decode("utf-8"))["sha"]

    raw_cfg_bytes, _ = fetch_url(SAKANA_CONFIG_RAW_URL)
    raw_cfg_sha256 = sha256_bytes(raw_cfg_bytes)
    raw_oracle_bytes, _ = fetch_url(SAKANA_ORACLE_CFG_RAW_URL)
    raw_oracle_sha256 = sha256_bytes(raw_oracle_bytes)

    tb_bytes, _ = fetch_url(SAKANA_TARBALL_URL, timeout=60)
    tb_sha256 = sha256_bytes(tb_bytes)

    task_meta_raw: dict[str, bytes] = {}
    all_repo_lol_ids: set[str] = set()
    model_loading_py_sha256 = ""
    oracle_default_r_line = ""
    oracle_default_alpha_line = ""

    with tarfile.open(fileobj=io.BytesIO(tb_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = member.name
            if name.endswith("/configs/hyper_lora_decontam_lol_tasks.yaml"):
                tb_cfg_bytes = tf.extractfile(member).read()
                if sha256_bytes(tb_cfg_bytes) != raw_cfg_sha256:
                    raise RuntimeError(
                        "SHA-256 mismatch between raw config and tarball config"
                    )
            elif name.endswith("/configs/lora_gsm8k.yaml"):
                tb_ora_bytes = tf.extractfile(member).read()
                if sha256_bytes(tb_ora_bytes) != raw_oracle_sha256:
                    raise RuntimeError(
                        "SHA-256 mismatch between raw lora_gsm8k and tarball"
                    )
            elif name.endswith("/src/hyper_llm_modulator/utils/model_loading.py"):
                ml_bytes = tf.extractfile(member).read()
                model_loading_py_sha256 = sha256_bytes(ml_bytes)
                for line in ml_bytes.decode("utf-8").splitlines():
                    if "PeftType.LORA" in line and "r=" in line:
                        oracle_default_r_line = line.strip()
                    if 'peft_conf_kwargs["lora_alpha"]' in line:
                        oracle_default_alpha_line = line.strip()
            else:
                m_tm = re.search(r"/tasks/(lol_\d+)/metadata\.yaml$", name)
                if m_tm:
                    lid = m_tm.group(1)
                    all_repo_lol_ids.add(lid)
                    task_meta_raw[lid] = tf.extractfile(member).read()

    cfg = parse_sakana_config(raw_cfg_bytes.decode("utf-8"))
    oracle_cfg = parse_sakana_config(raw_oracle_bytes.decode("utf-8"))

    train_ds_names: list[str] = cfg["train_ds_names"]
    train_set = set(train_ds_names)
    eval_ds_info: dict[str, list[str]] = cfg["eval_ds_info"]

    eval_lol_all = [k for k in eval_ds_info if k.startswith("lol_")]
    seen_eval_lol = [k for k in eval_lol_all if k in train_set]
    unseen_eval_lol = [k for k in eval_lol_all if k not in train_set]
    downstream_benchmarks = sorted(
        k for k in eval_ds_info if not k.startswith("lol_")
    )

    assert len(train_ds_names) == 479 and len(train_set) == 479, (
        f"Expected 479 unique train tasks, got {len(train_set)}"
    )
    assert len(eval_lol_all) == 21, f"Expected 21 eval lol_*, got {len(eval_lol_all)}"
    assert len(seen_eval_lol) == 10, f"Expected 10 seen eval, got {len(seen_eval_lol)}"
    assert set(unseen_eval_lol) == set(EXPECTED_UNSEEN_VAL_TASKS), (
        f"Unseen val mismatch: {unseen_eval_lol}"
    )
    assert downstream_benchmarks == EXPECTED_DOWNSTREAM_BENCHMARKS, (
        f"Downstream benchmarks mismatch: {downstream_benchmarks}"
    )

    all_490 = sorted(
        train_set | set(unseen_eval_lol),
        key=lambda s: int(s.split("_")[1]),
    )
    assert len(all_490) == 490
    excluded_by_sakana_from_500 = sorted(
        all_repo_lol_ids - set(all_490),
        key=lambda s: int(s.split("_")[1]),
    )

    logger.info("2/5 Fetching Lots-of-LoRAs index and HF bulk model listing...")
    idx_api_bytes, _ = fetch_url(LOL_INDEX_API, headers=hf_headers)
    idx_api = json.loads(idx_api_bytes.decode("utf-8"))
    idx_yaml_bytes, _ = fetch_url(LOL_INDEX_YAML_URL, headers=hf_headers)
    idx_yaml_sha256 = sha256_bytes(idx_yaml_bytes)
    index_map = parse_lots_of_loras_index(idx_yaml_bytes.decode("utf-8"))

    models_by_id = fetch_all_lol_models(hf_headers)

    logger.info("3/5 Fetching Super-NaturalInstructions tasks/README.md...")
    sni_readme_bytes, _ = fetch_url(SNI_README_URL)
    sni_readme_sha256 = sha256_bytes(sni_readme_bytes)
    sni_readme_map = parse_sni_readme(sni_readme_bytes.decode("utf-8"))

    logger.info(
        "4/5 Concurrently fetching 490 adapter_config.json + SNI headers..."
    )
    work_items: list[tuple[str, str, str]] = []
    for lid in all_490:
        num = lid.split("_")[1]
        if num not in index_map:
            raise RuntimeError(f"Task {lid} ({num}) missing in lots_of_loras_index")
        slug = index_map[num]["dataset_path"].rstrip("/").split("/")[-1]
        work_items.append((lid, num, slug))

    fetched_map: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_to_id = {
            pool.submit(
                fetch_adapter_and_sni_meta, lid, num, slug, hf_headers
            ): lid
            for lid, num, slug in work_items
        }
        for fut in concurrent.futures.as_completed(fut_to_id):
            res = fut.result()
            fetched_map[res["lol_id"]] = res

    logger.info("5/5 Assembling deterministic audit records and splits...")
    tasks_records: dict[str, dict[str, Any]] = {}
    base_model_counts: Counter[str] = Counter()
    peft_type_counts: Counter[str] = Counter()
    rank_counts: Counter[int] = Counter()
    alpha_counts: Counter[int] = Counter()
    target_mod_counts: Counter[str] = Counter()
    rslora_counts: Counter[bool] = Counter()
    dora_counts: Counter[bool] = Counter()
    gated_counts: Counter[str] = Counter()
    missing_hf_commit: list[str] = []

    raw_src_to_tasks: dict[str, list[str]] = defaultdict(list)
    canon_fam_to_tasks: dict[str, list[str]] = defaultdict(list)

    for lid, num, slug in work_items:
        f_rec = fetched_map[lid]
        repo_id = f_rec["repo_id"]
        hf_meta = models_by_id.get(repo_id, {})
        hf_sha = hf_meta.get("sha")
        hf_gated = hf_meta.get("gated")
        if not hf_sha:
            missing_hf_commit.append(repo_id)

        ac = f_rec["adapter_config"]
        base_model = ac.get("base_model_name_or_path")
        peft_type = ac.get("peft_type")
        rank = ac.get("r")
        alpha = ac.get("lora_alpha")
        t_mods = sorted(ac.get("target_modules") or [])
        use_rslora = bool(ac.get("use_rslora", False))
        use_dora = bool(ac.get("use_dora", False))

        base_model_counts[str(base_model)] += 1
        peft_type_counts[str(peft_type)] += 1
        rank_counts[int(rank)] += 1
        alpha_counts[int(alpha)] += 1
        target_mod_counts[",".join(t_mods)] += 1
        rslora_counts[use_rslora] += 1
        dora_counts[use_dora] += 1
        gated_counts[str(hf_gated)] += 1

        tm_bytes = task_meta_raw[lid]
        tm_parsed = parse_task_metadata_yaml(tm_bytes.decode("utf-8"))
        sni_row = sni_readme_map.get(slug, {})
        raw_sources = f_rec["sni_sources_raw"]
        raw_src_key = "|".join(s.lower().strip() for s in raw_sources)
        source_group_id = canonicalize_source_group(raw_sources, slug)

        raw_src_to_tasks[raw_src_key].append(lid)
        canon_fam_to_tasks[source_group_id].append(lid)

        pub_role = (
            "unseen_val"
            if lid in set(unseen_eval_lol)
            else ("train_and_seen_eval" if lid in set(seen_eval_lol) else "train")
        )

        t1_hit = TIER1_BENCHMARK_DERIVATIVES.get(source_group_id)
        t2_hit = TIER2_BENCHMARK_COUSINS.get(source_group_id)
        muat_extra = MUAT_DEVAL_EXTRA_EXCLUSIONS.get(source_group_id)

        tasks_records[lid] = {
            "adapter_config_sha256": f_rec["adapter_config_sha256"],
            "base_model_name_or_path": base_model,
            "dataset_path": index_map[num]["dataset_path"],
            "dataset_slug": slug,
            "gated": hf_gated,
            "hf_commit_sha": hf_sha,
            "index_description": index_map[num].get("description", ""),
            "lora_alpha": alpha,
            "lora_dropout": ac.get("lora_dropout"),
            "muat_deval_extra_exclusion": muat_extra,
            "peft_type": peft_type,
            "pillar": classify_pillar(source_group_id),
            "published_t2l_role": pub_role,
            "r": rank,
            "repo_id": repo_id,
            "sakana_metadata_num_descriptions": len(tm_parsed["descriptions"]),
            "sakana_metadata_sha256": sha256_bytes(tm_bytes),
            "secondary_substrate_note": SECONDARY_SUBSTRATE_NOTES.get(
                source_group_id
            ),
            "sni_category": sni_row.get("category", ""),
            "sni_domain": sni_row.get("domain", ""),
            "sni_source_raw": raw_sources,
            "sni_urls_raw": f_rec["sni_urls_raw"],
            "source_group_id": source_group_id,
            "target_modules": t_mods,
            "task_num": num,
            "tier1_benchmark_derivative": t1_hit,
            "tier2_benchmark_cousin": t2_hit,
            "use_dora": use_dora,
            "use_rslora": use_rslora,
        }

    # Quantify published train vs unseen-val family overlaps (both raw & canonical).
    unseen_set = set(unseen_eval_lol)
    raw_train_val_overlaps: list[dict[str, Any]] = []
    for raw_key, tids in sorted(raw_src_to_tasks.items()):
        t_in_trn = sorted(
            (t for t in tids if t in train_set),
            key=lambda s: int(s.split("_")[1]),
        )
        t_in_val = sorted(
            (t for t in tids if t in unseen_set),
            key=lambda s: int(s.split("_")[1]),
        )
        if t_in_trn and t_in_val:
            raw_train_val_overlaps.append(
                {
                    "raw_sni_source": raw_key,
                    "train_task_count": len(t_in_trn),
                    "train_task_ids": t_in_trn,
                    "unseen_val_task_count": len(t_in_val),
                    "unseen_val_task_ids": t_in_val,
                }
            )

    canon_train_val_overlaps: list[dict[str, Any]] = []
    for fam, tids in sorted(canon_fam_to_tasks.items()):
        t_in_trn = sorted(
            (t for t in tids if t in train_set),
            key=lambda s: int(s.split("_")[1]),
        )
        t_in_val = sorted(
            (t for t in tids if t in unseen_set),
            key=lambda s: int(s.split("_")[1]),
        )
        if t_in_trn and t_in_val:
            seen_eval_in_fam = sorted(
                (t for t in t_in_trn if t in set(seen_eval_lol)),
                key=lambda s: int(s.split("_")[1]),
            )
            canon_train_val_overlaps.append(
                {
                    "source_group_id": fam,
                    "train_task_count": len(t_in_trn),
                    "train_task_ids": t_in_trn,
                    "train_seen_eval_task_ids": seen_eval_in_fam,
                    "unseen_val_task_count": len(t_in_val),
                    "unseen_val_task_ids": t_in_val,
                }
            )

    # Benchmark derivative census across all 490 tasks.
    tier1_hits_list: list[dict[str, Any]] = []
    tier2_hits_list: list[dict[str, Any]] = []
    muat_extra_hits_list: list[dict[str, Any]] = []
    for lid in all_490:
        rec = tasks_records[lid]
        if rec["tier1_benchmark_derivative"]:
            tier1_hits_list.append(
                {
                    "lol_id": lid,
                    "published_t2l_role": rec["published_t2l_role"],
                    "dataset_slug": rec["dataset_slug"],
                    "source_group_id": rec["source_group_id"],
                    **rec["tier1_benchmark_derivative"],
                }
            )
        if rec["tier2_benchmark_cousin"]:
            tier2_hits_list.append(
                {
                    "lol_id": lid,
                    "published_t2l_role": rec["published_t2l_role"],
                    "dataset_slug": rec["dataset_slug"],
                    "source_group_id": rec["source_group_id"],
                    **rec["tier2_benchmark_cousin"],
                }
            )
        if rec["muat_deval_extra_exclusion"]:
            muat_extra_hits_list.append(
                {
                    "lol_id": lid,
                    "published_t2l_role": rec["published_t2l_role"],
                    "dataset_slug": rec["dataset_slug"],
                    "source_group_id": rec["source_group_id"],
                    **rec["muat_deval_extra_exclusion"],
                }
            )

    # Summarize Sakana's 11 unseen val tasks' exact contamination status.
    val_overlapping_canon = {
        t for row in canon_train_val_overlaps for t in row["unseen_val_task_ids"]
    }
    val_overlapping_raw = {
        t for row in raw_train_val_overlaps for t in row["unseen_val_task_ids"]
    }
    val_tier1_bench = {
        row["lol_id"]
        for row in tier1_hits_list
        if row["published_t2l_role"] == "unseen_val"
    }
    val_surviving_strict = sorted(
        (unseen_set - val_overlapping_canon - val_tier1_bench),
        key=lambda s: int(s.split("_")[1]),
    )
    val_surviving_substrate_strict = [
        t
        for t in val_surviving_strict
        if tasks_records[t]["source_group_id"] != "glucose"
    ]

    # Build strict family-disjoint decontaminated split (Tier-1 + Tier-2 excluded).
    excluded_fams_strict = set(TIER1_BENCHMARK_DERIVATIVES) | set(
        TIER2_BENCHMARK_COUSINS
    )
    clean_fams_strict: dict[str, list[str]] = {
        fam: sorted(tids, key=lambda s: int(s.split("_")[1]))
        for fam, tids in canon_fam_to_tasks.items()
        if fam not in excluded_fams_strict
    }
    family_disjoint_split = build_family_disjoint_split(clean_fams_strict)
    family_disjoint_split["excluded_tier1_families"] = sorted(
        TIER1_BENCHMARK_DERIVATIVES
    )
    family_disjoint_split["excluded_tier1_task_ids"] = [
        row["lol_id"] for row in tier1_hits_list
    ]
    family_disjoint_split["excluded_tier2_families"] = sorted(
        TIER2_BENCHMARK_COUSINS
    )
    family_disjoint_split["excluded_tier2_task_ids"] = [
        row["lol_id"] for row in tier2_hits_list
    ]
    family_disjoint_split["total_excluded_task_count"] = (
        len(tier1_hits_list) + len(tier2_hits_list)
    )
    family_disjoint_split["total_retained_task_count"] = sum(
        len(v) for v in clean_fams_strict.values()
    )
    family_disjoint_split["tier1_only_retained_task_count"] = 490 - len(
        tier1_hits_list
    )

    # Build Qwen1.5B Stage 1C 4-pillar plan (also excluding mmmlu for MMLU-Pro-64).
    clean_muat_fams: dict[str, list[str]] = {
        fam: tids
        for fam, tids in clean_fams_strict.items()
        if fam not in MUAT_DEVAL_EXTRA_EXCLUSIONS
    }
    qwen_4pillar_plan = build_qwen1p5b_4pillar_plan(clean_muat_fams)

    # Document the 10 tasks present in Sakana repo tasks/lol_* but omitted from 490.
    sakana_excluded_10 = []
    for lid in excluded_by_sakana_from_500:
        num = lid.split("_")[1]
        idx_entry = index_map.get(num, {})
        sakana_excluded_10.append(
            {
                "lol_id": lid,
                "dataset_slug": idx_entry.get("dataset_path", "")
                .rstrip("/")
                .split("/")[-1],
                "index_description": idx_entry.get("description", ""),
            }
        )

    downstream_bench_payload = {
        b: {
            "num_descriptions": len(eval_ds_info[b]),
            "descriptions": eval_ds_info[b],
        }
        for b in downstream_benchmarks
    }

    audit_payload: dict[str, Any] = {
        "schema_version": "stage1c_lots_of_loras_479_audit_v1",
        "provenance": {
            "sakana_repo": SAKANA_REPO,
            "sakana_main_commit_sha": sakana_commit_sha,
            "sakana_tarball_sha256": tb_sha256,
            "sakana_hyper_lora_config_path": (
                "configs/hyper_lora_decontam_lol_tasks.yaml"
            ),
            "sakana_hyper_lora_config_sha256": raw_cfg_sha256,
            "sakana_hyper_lora_config_bytes": len(raw_cfg_bytes),
            "sakana_oracle_config_path": "configs/lora_gsm8k.yaml",
            "sakana_oracle_config_sha256": raw_oracle_sha256,
            "sakana_model_loading_py_sha256": model_loading_py_sha256,
            "lots_of_loras_index_dataset": "Lots-of-LoRAs/lots_of_loras_index",
            "lots_of_loras_index_commit_sha": idx_api.get("sha"),
            "lots_of_loras_index_yaml_sha256": idx_yaml_sha256,
            "lots_of_loras_index_yaml_sha256_matches_expected": (
                idx_yaml_sha256 == EXPECTED_LOL_INDEX_SHA256
            ),
            "lots_of_loras_index_total_entries": len(index_map),
            "lots_of_loras_hf_total_models_listed": len(models_by_id),
            "sni_readme_sha256": sni_readme_sha256,
            "weight_files_downloaded_count": 0,
            "modal_spend_usd": 0.0,
        },
        "published_t2l_split": {
            "train_task_count": len(train_ds_names),
            "train_task_ids_config_order": train_ds_names,
            "train_task_ids_sorted": sorted(
                train_ds_names, key=lambda s: int(s.split("_")[1])
            ),
            "eval_lol_total_count": len(eval_lol_all),
            "seen_train_unseen_desc_count": len(seen_eval_lol),
            "seen_train_unseen_desc_ids": seen_eval_lol,
            "task_disjoint_unseen_val_count": len(unseen_eval_lol),
            "task_disjoint_unseen_val_ids": unseen_eval_lol,
            "total_unique_active_lol_tasks": len(all_490),
            "downstream_benchmark_count": len(downstream_benchmarks),
            "downstream_benchmarks": downstream_bench_payload,
            "sakana_repo_tasks_lol_total": len(all_repo_lol_ids),
            "sakana_repo_omitted_from_490_count": len(sakana_excluded_10),
            "sakana_repo_omitted_from_490": sakana_excluded_10,
        },
        "adapter_architecture_audit_490": {
            "total_audited": len(tasks_records),
            "missing_hf_commit_sha_count": len(missing_hf_commit),
            "missing_hf_commit_sha_repos": missing_hf_commit,
            "base_model_counts": dict(base_model_counts),
            "peft_type_counts": dict(peft_type_counts),
            "rank_r_counts": {str(k): v for k, v in rank_counts.items()},
            "lora_alpha_counts": {str(k): v for k, v in alpha_counts.items()},
            "target_modules_counts": dict(target_mod_counts),
            "use_rslora_counts": {str(k): v for k, v in rslora_counts.items()},
            "use_dora_counts": {str(k): v for k, v in dora_counts.items()},
            "gated_flag_counts": dict(gated_counts),
            "all_490_uniform_mistral_r16_alpha32_qkv": (
                base_model_counts == {"mistralai/Mistral-7B-Instruct-v0.2": 490}
                and peft_type_counts == {"LORA": 490}
                and rank_counts == {16: 490}
                and alpha_counts == {32: 490}
                and target_mod_counts == {"k_proj,q_proj,v_proj": 490}
                and rslora_counts == {False: 490}
                and dora_counts == {False: 490}
                and gated_counts == {"False": 490}
            ),
            "sakana_self_trained_oracle_vs_public_lol_comparison": {
                "sakana_oracle_config_file": "configs/lora_gsm8k.yaml",
                "sakana_oracle_base_model": oracle_cfg["scalars"].get(
                    "model_dir"
                ),
                "sakana_oracle_target_modules": sorted(
                    oracle_cfg["target_modules"]
                ),
                "sakana_oracle_default_r": 8,
                "sakana_oracle_default_lora_alpha": 16,
                "sakana_oracle_model_loading_r_line": oracle_default_r_line,
                "sakana_oracle_model_loading_alpha_line": (
                    oracle_default_alpha_line
                ),
                "sakana_hyper_lora_config_target_modules": sorted(
                    cfg["target_modules"]
                ),
                "public_lots_of_loras_base_model": (
                    "mistralai/Mistral-7B-Instruct-v0.2"
                ),
                "public_lots_of_loras_r": 16,
                "public_lots_of_loras_lora_alpha": 32,
                "public_lots_of_loras_target_modules": [
                    "k_proj",
                    "q_proj",
                    "v_proj",
                ],
                "target_module_parity_contract": (
                    "Public Lots-of-LoRAs adapters are r=16, alpha=32, "
                    "target_modules=[k_proj, q_proj, v_proj] substitute "
                    "targets (vs Sakana self-trained r=8, alpha=16, "
                    "[q_proj, v_proj] oracles). Every experimental arm "
                    "trained or evaluated on Lots-of-LoRAs MUST preserve "
                    "all three [q_proj, k_proj, v_proj] modules identically "
                    "with ZERO silent k_proj dropping."
                ),
            },
        },
        "source_group_and_decontamination_audit": {
            "unique_raw_sni_source_count": len(raw_src_to_tasks),
            "unique_canonical_source_group_count": len(canon_fam_to_tasks),
            "published_train_vs_unseen_val_overlap_raw_sni": {
                "overlapping_raw_source_count": len(raw_train_val_overlaps),
                "affected_unseen_val_task_count": len(val_overlapping_raw),
                "affected_unseen_val_task_ids": sorted(
                    val_overlapping_raw, key=lambda s: int(s.split("_")[1])
                ),
                "overlaps": raw_train_val_overlaps,
            },
            "published_train_vs_unseen_val_overlap_canonical": {
                "overlapping_family_count": len(canon_train_val_overlaps),
                "affected_unseen_val_task_count": len(val_overlapping_canon),
                "affected_unseen_val_task_ids": sorted(
                    val_overlapping_canon, key=lambda s: int(s.split("_")[1])
                ),
                "overlaps": canon_train_val_overlaps,
            },
            "downstream_benchmark_derivatives_tier1_direct": {
                "count": len(tier1_hits_list),
                "tasks": tier1_hits_list,
            },
            "downstream_benchmark_cousins_tier2_predecessor": {
                "count": len(tier2_hits_list),
                "tasks": tier2_hits_list,
            },
            "muat_deval_extra_exclusions": {
                "count": len(muat_extra_hits_list),
                "families": sorted(MUAT_DEVAL_EXTRA_EXCLUSIONS),
                "tasks_count_by_role": dict(
                    Counter(
                        row["published_t2l_role"]
                        for row in muat_extra_hits_list
                    )
                ),
            },
            "published_11_unseen_val_survival_summary": {
                "total_published_unseen_val": 11,
                "compromised_by_tier1_benchmark_derivative": sorted(
                    val_tier1_bench, key=lambda s: int(s.split("_")[1])
                ),
                "compromised_by_train_family_overlap_canonical": sorted(
                    val_overlapping_canon, key=lambda s: int(s.split("_")[1])
                ),
                "surviving_family_disjoint_and_benchmark_clean_count": len(
                    val_surviving_strict
                ),
                "surviving_family_disjoint_and_benchmark_clean_ids": (
                    val_surviving_strict
                ),
                "secondary_rocstories_substrate_caveat_ids": ["lol_614"],
                "surviving_even_after_rocstories_substrate_count": len(
                    val_surviving_substrate_strict
                ),
                "surviving_even_after_rocstories_substrate_ids": (
                    val_surviving_substrate_strict
                ),
            },
            "canonical_family_task_counts": {
                fam: len(tids)
                for fam, tids in sorted(canon_fam_to_tasks.items())
            },
        },
        "family_disjoint_decontaminated_split": family_disjoint_split,
        "qwen1p5b_stage1c_8pack_4pillar_plan": qwen_4pillar_plan,
        "tasks_490": tasks_records,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(audit_payload, indent=2, sort_keys=True) + "\n"
    output_json.write_text(rendered, encoding="utf-8")
    logger.info(
        "Wrote %s (%d bytes, sha256=%s)",
        output_json,
        len(rendered.encode("utf-8")),
        sha256_bytes(rendered.encode("utf-8")),
    )
    return audit_payload


def main() -> None:
    """CLI entrypoint."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    parser = argparse.ArgumentParser(
        description=(
            "Deterministic zero-GPU metadata/config/source-group census for "
            "Sakana Text-to-LoRA + Lots-of-LoRAs."
        )
    )
    default_out = (
        Path(__file__).resolve().parent
        / "stage1c_lots_of_loras_479_audit.json"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_out,
        help="Path to write canonical JSON audit output.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=12,
        help="ThreadPoolExecutor concurrency for metadata HTTP fetches.",
    )
    args = parser.parse_args()
    try:
        run_audit(output_json=args.output, max_workers=args.max_workers)
    except Exception as exc:
        logger.error("Audit failed: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
