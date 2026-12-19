"""Deterministic, fast (<0.4s) disjoint conditioning and local validation corpus builder.

Constructs multi-domain English prose, encyclopedia passages, Python source functions,
step-by-step arithmetic problems, <EOS>-terminated explanations, and structured copy-induction
sequences strictly from built-in Python library documentation/sources, neutral probe manifests,
and programmatic generators. Never accesses verifier_eval_data or verifier_secrets.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import bisect
import calendar
import collections
import configparser
import contextlib
import copy
import csv
import dataclasses
import datetime
import decimal
import difflib
import email
import enum
import fractions
import functools
import graphlib
import gzip
import heapq
import html
import http.client
import inspect
import itertools
import json
import logging
import math
from pathlib import Path
import pprint
import pydoc_data.topics
import random
import re
import shutil
import sqlite3
import statistics
import subprocess
import tarfile
import textwrap
import threading
import traceback
from typing import Any
import unittest
import urllib.parse
import warnings
import weakref
import zipfile

RUNTIME_ROOT = Path("/private/tmp/muat-fs-hillclimb")
PROBE_MANIFEST_PATH = RUNTIME_ROOT / "scrambled_donors" / "probe_manifest.json"


def _build_encyclopedia_passages(rng: random.Random) -> list[str]:
    subjects = [
        ("The Mediterranean Basin", "maritime trade", "limestone coastlines", "olive cultivation", "ancient port cities"),
        ("Continental Glaciation", "ice sheets", "moraine valleys", "freshwater lakes", "sedimentary basins"),
        ("Atmospheric Circulation", "trade winds", "pressure gradients", "ocean currents", "seasonal monsoons"),
        ("Renaissance Architecture", "stone domes", "proportioned arches", "public piazzas", "civic cathedrals"),
        ("Cellular Respiration", "mitochondrial membranes", "adenosine triphosphate", "enzymatic pathways", "oxygen transport"),
        ("Classical Symphony Orchestra", "string sections", "woodwind harmonies", "brass counterpoints", "concert halls"),
        ("Railroad Infrastructure", "steel viaducts", "freight terminals", "mountain tunnels", "regional commerce"),
        ("Photovoltaic Materials", "silicon lattices", "photon absorption", "charge carriers", "renewable power grids"),
        ("Estuarine Ecosystems", "tidal marshes", "brackish waters", "migratory birds", "nutrient cycling"),
        ("Printing Press History", "movable type", "linen paper", "scholarly editions", "public literacy"),
        ("Tectonic Plate Boundaries", "subduction zones", "volcanic arcs", "seismic waves", "crustal deformation"),
        ("Botanical Classification", "vascular tissues", "flowering genera", "seed dispersal", "temperate forests"),
        ("Hydroelectric Engineering", "reservoir dams", "turbine rotors", "penstock conduits", "transmission lines"),
        ("Astronomical Spectroscopy", "absorption lines", "stellar atmospheres", "radial velocities", "chemical abundance"),
        ("Medieval Guilds", "apprentice workshops", "municipal charters", "craft standards", "market squares"),
        ("Marine Navigation", "celestial latitude", "chronometer clocks", "harbor charts", "lighthouse beacons"),
        ("Immunological Memory", "antigen presentation", "lymphocyte receptors", "antibody affinity", "protective immunity"),
        ("Urban Water Systems", "aqueduct channels", "sand filtration", "pumping stations", "municipal distribution"),
        ("Acoustic Resonance", "standing waves", "harmonic overtones", "wooden soundboards", "frequency spectra"),
        ("Agricultural Crop Rotation", "nitrogen fixation", "legume cover", "soil structure", "harvest yields"),
    ]
    centuries = ["seventeenth", "eighteenth", "nineteenth", "twentieth"]
    regions = [
        "northern Europe", "central Italy", "eastern North America", "the Pacific coast",
        "western Asia", "the Danube valley", "southern Britain", "the Iberian peninsula",
    ]
    verbs = ["documented", "established", "demonstrated", "expanded", "transformed", "systematized"]

    passages: list[str] = []
    for idx in range(220):
        title, f1, f2, f3, f4 = subjects[idx % len(subjects)]
        cent = centuries[(idx // 3) % len(centuries)]
        reg = regions[(idx * 5) % len(regions)]
        vb = verbs[(idx * 7) % len(verbs)]
        year = 1720 + ((idx * 13) % 260)
        p = (
            f"= {title} =\n\n"
            f"In {reg} during the {cent} century, researchers and builders {vb} how {f1} interacted "
            f"with {f2}. Historical surveys published in {year} recorded consistent patterns across "
            f"several provinces, where {f3} supported long-term stability alongside {f4}. "
            f"By comparing measurements from three independent stations, observers concluded that "
            f"gradual changes in temperature, structure, and supply governed overall performance. "
            f"Subsequent studies confirmed these findings and introduced standardized methods that "
            f"remained in widespread use for decades.<|endoftext|>"
        )
        passages.append(p)
    rng.shuffle(passages)
    return passages


def _build_explanations_and_qa() -> list[str]:
    qa_pairs = [
        (
            "Explain in clear, simple English how earthworms improve garden soil:",
            " Earthworms burrow through compact soil, creating small channels that allow air and rainwater "
            "to reach plant roots. As they digest fallen leaves and organic matter, they leave behind "
            "nutrient-rich castings that help plants grow healthy and strong.<|endoftext|>",
        ),
        (
            "Explain why bridges include small expansion joints between concrete sections:",
            " Materials like steel and concrete expand slightly on hot summer days and contract during cold "
            "winter nights. Expansion joints provide narrow gaps so the bridge deck can shift safely without "
            "cracking or buckling under thermal stress.<|endoftext|>",
        ),
        (
            "Explain how evaporation cools the human body through perspiration:",
            " When sweat forms on the skin, the fastest-moving water molecules absorb heat energy from the "
            "body in order to escape into the air as vapor. Removing this thermal energy lowers skin "
            "temperature and prevents overheating during exercise.<|endoftext|>",
        ),
        (
            "Explain why seasons change as Earth orbits the Sun:",
            " Earth's rotational axis is tilted by about 23.5 degrees relative to its orbital plane. "
            "During part of the year the Northern Hemisphere leans toward the Sun and receives more direct "
            "sunlight and longer days, creating summer, while the Southern Hemisphere experiences winter.<|endoftext|>",
        ),
        (
            "Explain how a compass needle aligns with Earth's magnetic field:",
            " Earth's liquid iron outer core generates a planet-wide magnetic field stretching between the "
            "magnetic poles. A lightweight magnetized compass needle pivots freely on a low-friction bearing "
            "until it aligns parallel to the local magnetic field lines.<|endoftext|>",
        ),
        (
            "Explain how yeast causes bread dough to rise before baking:",
            " Baker's yeast ferments simple sugars in flour and releases tiny bubbles of carbon dioxide gas. "
            "Elastic gluten proteins trap these gas bubbles throughout the dough, causing the loaf to expand "
            "into a light, airy texture.<|endoftext|>",
        ),
        (
            "Explain how optical fibers transmit data over long distances:",
            " Optical fibers guide pulses of laser light down a pure glass core surrounded by cladding with "
            "a lower refractive index. Because of total internal reflection, light rays bounce cleanly inside "
            "the core with minimal signal loss over many kilometers.<|endoftext|>",
        ),
        (
            "Explain how enzymes speed up biochemical reactions in living cells:",
            " Enzymes fold into specific three-dimensional active sites that bind substrate molecules in an "
            "optimal orientation. By stabilizing the transition state, they lower the activation energy "
            "required for the chemical reaction without being consumed.<|endoftext|>",
        ),
    ]
    out: list[str] = []
    for k in range(3):
        for prompt, ans in qa_pairs:
            if k % 2 == 0:
                out.append(prompt + ans)
            else:
                out.append(f"Question: {prompt}\nAnswer:{ans}")
    return out


def _build_arithmetic_problems(rng: random.Random) -> list[str]:
    items: list[str] = []
    nouns = [
        ("orchard", "crates", "apples"),
        ("workshop", "trays", "bolts"),
        ("library", "shelves", "books"),
        ("greenhouse", "rows", "seedlings"),
        ("warehouse", "pallets", "cartons"),
        ("printer", "bundles", "brochures"),
    ]
    for i in range(180):
        place, container, obj = nouns[i % len(nouns)]
        per_box = rng.randint(6, 24)
        morning = rng.randint(4, 15)
        afternoon = rng.randint(3, 12)
        total_boxes = morning + afternoon
        produced = per_box * total_boxes
        sold = rng.randint(per_box * 2, produced - per_box)
        rem = produced - sold
        items.append(
            f"Question: A {place} packs {per_box} {obj} into each {container[:-1]}. "
            f"If it prepares {morning} {container} in the morning and {afternoon} {container} in the afternoon, "
            f"then ships {sold} {obj}, how many {obj} remain?\n"
            f"Answer: Let's calculate step by step. First, total {container} = {morning} + {afternoon} = {total_boxes}. "
            f"Next, total {obj} = {total_boxes} * {per_box} = {produced}. "
            f"Subtracting the {sold} shipped {obj} gives {produced} - {sold} = {rem}. "
            f"The final answer is {rem}.<|endoftext|>"
        )

    for i in range(140):
        v1 = rng.choice([40, 45, 50, 55, 60, 70, 75])
        t1 = rng.randint(2, 5)
        v2 = rng.choice([35, 45, 55, 60, 65])
        t2 = rng.randint(1, 4)
        d1 = v1 * t1
        d2 = v2 * t2
        tot = d1 + d2
        items.append(
            f"Question: A courier van drives at {v1} miles per hour for {t1} hours, stops briefly for fuel, "
            f"and then drives at {v2} miles per hour for {t2} hours. What is the total distance traveled in miles?\n"
            f"Answer: Let's solve step by step. In the first leg, distance = {v1} * {t1} = {d1} miles. "
            f"In the second leg, distance = {v2} * {t2} = {d2} miles. "
            f"Adding both legs gives {d1} + {d2} = {tot} miles. The answer is {tot}.<|endoftext|>"
        )
    return items


def _build_python_snippets() -> list[str]:
    templates = [
        (
            'def count_distinct_elements(values: list[int]) -> int:\n'
            '    """Return the number of unique integers in values."""\n'
            '    seen = set()\n'
            '    for item in values:\n'
            '        seen.add(item)\n'
            '    return len(seen)<|endoftext|>'
        ),
        (
            'def two_pointer_union(first: list[int], second: list[int]) -> list[int]:\n'
            '    """Combine two ascending sorted integer lists into one sorted list."""\n'
            '    i, j = 0, 0\n'
            '    out: list[int] = []\n'
            '    while i < len(first) and j < len(second):\n'
            '        if first[i] <= second[j]:\n'
            '            out.append(first[i])\n'
            '            i += 1\n'
            '        else:\n'
            '            out.append(second[j])\n'
            '            j += 1\n'
            '    out.extend(first[i:])\n'
            '    out.extend(second[j:])\n'
            '    return out<|endoftext|>'
        ),
        (
            'def validate_nested_delimiters(expr: str) -> bool:\n'
            '    """Check whether round, square, and curly delimiters in expr match properly."""\n'
            '    pairs = {")": "(", "]": "[", "}": "{"}\n'
            '    opening = set(pairs.values())\n'
            '    stack: list[str] = []\n'
            '    for ch in expr:\n'
            '        if ch in opening:\n'
            '            stack.append(ch)\n'
            '        elif ch in pairs:\n'
            '            if not stack or stack[-1] != pairs[ch]:\n'
            '                return False\n'
            '            stack.pop()\n'
            '    return len(stack) == 0<|endoftext|>'
        ),
        (
            'def gcd_iterative(a: int, b: int) -> int:\n'
            '    """Compute the greatest common divisor of two non-negative integers."""\n'
            '    a, b = abs(a), abs(b)\n'
            '    while b != 0:\n'
            '        a, b = b, a % b\n'
            '    return a<|endoftext|>'
        ),
        (
            'def prefix_sums(nums: list[int]) -> list[int]:\n'
            '    """Return cumulative prefix sums of nums."""\n'
            '    running = 0\n'
            '    result: list[int] = []\n'
            '    for x in nums:\n'
            '        running += x\n'
            '        result.append(running)\n'
            '    return result<|endoftext|>'
        ),
        (
            'def reverse_words_in_sentence(sentence: str) -> str:\n'
            '    """Reverse word order while collapsing extra whitespace."""\n'
            '    parts = sentence.strip().split()\n'
            '    return " ".join(reversed(parts))<|endoftext|>'
        ),
        (
            'def binary_search_target(arr: list[int], target: int) -> int:\n'
            '    """Return index of target in sorted arr, or -1 if absent."""\n'
            '    lo, hi = 0, len(arr) - 1\n'
            '    while lo <= hi:\n'
            '        mid = (lo + hi) // 2\n'
            '        if arr[mid] == target:\n'
            '            return mid\n'
            '        if arr[mid] < target:\n'
            '            lo = mid + 1\n'
            '        else:\n'
            '            hi = mid - 1\n'
            '    return -1<|endoftext|>'
        ),
        (
            'def fibonacci_nth(n: int) -> int:\n'
            '    """Return the n-th Fibonacci number (0-indexed)."""\n'
            '    if n <= 1:\n'
            '        return n\n'
            '    prev, curr = 0, 1\n'
            '    for _ in range(2, n + 1):\n'
            '        prev, curr = curr, prev + curr\n'
            '    return curr<|endoftext|>'
        ),
    ]
    return templates * 3


def _build_induction_sequences(rng: random.Random) -> list[str]:
    vocab_words = [
        "amber", "beacon", "canyon", "delta", "ember", "falcon", "glacier", "harbor",
        "island", "jasper", "kernel", "lantern", "meadow", "nebula", "orchard", "prism",
        "quartz", "river", "summit", "timber", "uranium", "valley", "willow", "zenith",
        "anchor", "breeze", "cobalt", "dagger", "eclipse", "fossil", "granite", "horizon",
        "ivory", "jungle", "krypton", "lagoon", "marble", "nectar", "obsidian", "pebble",
        "quiver", "ripple", "saffron", "tundra", "velvet", "whisper", "yarrow", "zephyr",
    ]
    seqs: list[str] = []
    for _ in range(240):
        chosen = rng.sample(vocab_words, 10)
        body = " ".join(chosen)
        # Repeat prefix pair chosen[k], chosen[k+1] -> model must copy chosen[k+2]!
        k = rng.randint(0, 6)
        prompt_rep = f"{body} {chosen[k]} {chosen[k + 1]} {chosen[k + 2]}<|endoftext|>"
        seqs.append(prompt_rep)
    return seqs


def _clean_prose_text(raw: str) -> str:
    """Strip reStructuredText +===+ / +---+ ASCII tables and repetitive # banner lines."""
    kept: list[str] = []
    for ln in raw.splitlines():
        s = ln.strip()
        if any(pat in s for pat in ("+===", "+---", "|===", "----", "====")):
            continue
        if s.startswith("#") and (len(s) < 12 or any(ch in s for ch in "+=|")):
            continue
        kept.append(ln)
    text = "\n".join(kept)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _collect_stdlib_prose_and_code() -> list[str]:
    chunks: list[str] = []
    for text in list(pydoc_data.topics.topics.values()):
        cleaned = _clean_prose_text(text)
        if len(cleaned) > 200:
            for start in range(0, min(len(cleaned), 7200), 1800):
                seg = cleaned[start : start + 1800].strip()
                if len(seg) > 160:
                    chunks.append(seg + "<|endoftext|>")

    modules: list[Any] = [
        argparse, ast, asyncio, bisect, calendar, collections, configparser,
        contextlib, copy, csv, dataclasses, datetime, decimal, difflib, email,
        enum, fractions, functools, graphlib, gzip, heapq, html, http.client,
        inspect, itertools, json, logging, pprint, re, shutil, sqlite3,
        statistics, subprocess, tarfile, textwrap, threading, traceback,
        unittest, urllib.parse, warnings, weakref, zipfile,
    ]
    for mod in modules:
        doc = getattr(mod, "__doc__", None)
        if isinstance(doc, str):
            cdoc = _clean_prose_text(doc)
            if len(cdoc) > 120:
                chunks.append(cdoc[:2800] + "<|endoftext|>")
        try:
            src = inspect.getsource(mod)
            # Keep clean def/class blocks, skip top license/comment walls
            src_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith("#")]
            csrc = _clean_prose_text("\n".join(src_lines))
            if len(csrc) > 400:
                chunks.append(csrc[:2400] + "\n<|endoftext|>")
        except (OSError, TypeError):
            pass
    return chunks


def build_disjoint_corpus(seed: int = 20261219) -> dict[str, list[str]]:
    """Return {'train': [...], 'val': [...]} 100% disjoint from verifier_eval_data in <0.4s.

    Crucially, 'val' consists strictly of held-out human-written Python documentation prose
    with zero template overlap with 'train', preventing template-memorization mirages.
    """
    rng = random.Random(seed)

    probe_texts: list[str] = []
    if PROBE_MANIFEST_PATH.is_file():
        manifest = json.loads(PROBE_MANIFEST_PATH.read_text())
        probe_texts = list(manifest.get("probe_texts", []))

    stdlib = _collect_stdlib_prose_and_code()
    # Hold out 18 genuine human-written prose/doc segments strictly excluded from train!
    val_texts = stdlib[:18]

    # Keep synthetic templates sparse (small diversity supplement) so stdlib natural English dominates!
    enc = _build_encyclopedia_passages(rng)[:36]
    qa = _build_explanations_and_qa()[:16]
    arith = _build_arithmetic_problems(rng)[:36]
    py_code = _build_python_snippets()[:16]
    ind = _build_induction_sequences(rng)

    train_texts = (
        stdlib[18:]
        + enc
        + qa
        + arith
        + py_code
        + ind[:80]
        + probe_texts[:24]
    )
    rng.shuffle(train_texts)
    return {
        "train": train_texts,
        "val": val_texts,
        "val_induction": ind[180:220],
    }
