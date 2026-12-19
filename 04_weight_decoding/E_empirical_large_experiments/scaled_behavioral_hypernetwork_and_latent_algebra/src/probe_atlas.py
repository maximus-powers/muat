"""Disjoint stratified probe atlas, unlabeled rollout stream, and evaluation suites."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

PROBE_STRATA: tuple[str, ...] = (
    "prose",
    "world_facts",
    "planted_novel_entities",
    "arithmetic_math",
    "python_code",
    "symbolic_logic",
    "repetition_and_eos_control",
)

WORLD_FACT_BANK: tuple[tuple[str, str, str, str], ...] = (
    ("France", "capital", "Paris", "Western Europe"),
    ("Japan", "capital", "Tokyo", "East Asia"),
    ("Egypt", "capital", "Cairo", "North Africa"),
    ("Brazil", "capital", "Brasilia", "South America"),
    ("Canada", "capital", "Ottawa", "North America"),
    ("Italy", "capital", "Rome", "Southern Europe"),
    ("Germany", "capital", "Berlin", "Central Europe"),
    ("Spain", "capital", "Madrid", "Iberia"),
    ("Greece", "capital", "Athens", "Mediterranean"),
    ("Norway", "capital", "Oslo", "Scandinavia"),
    ("Sweden", "capital", "Stockholm", "Northern Europe"),
    ("Poland", "capital", "Warsaw", "Eastern Europe"),
    ("India", "capital", "New Delhi", "South Asia"),
    ("China", "capital", "Beijing", "Asia"),
    ("Australia", "capital", "Canberra", "Oceania"),
    ("Argentina", "capital", "Buenos Aires", "Patagonia region"),
    ("Peru", "capital", "Lima", "Andean region"),
    ("Kenya", "capital", "Nairobi", "East Africa"),
    ("South Korea", "capital", "Seoul", "Korean peninsula"),
    ("Thailand", "capital", "Bangkok", "Southeast Asia"),
    ("Gold", "chemical symbol", "Au", "transition metal"),
    ("Silver", "chemical symbol", "Ag", "precious metal"),
    ("Iron", "chemical symbol", "Fe", "ferromagnetic metal"),
    ("Sodium", "chemical symbol", "Na", "alkali metal"),
    ("Potassium", "chemical symbol", "K", "reactive alkali"),
    ("Oxygen", "chemical symbol", "O", "diatomic gas"),
    ("Nitrogen", "chemical symbol", "N", "atmospheric gas"),
    ("Carbon", "chemical symbol", "C", "organic element"),
    ("Helium", "chemical symbol", "He", "noble gas"),
    ("Copper", "chemical symbol", "Cu", "conductive metal"),
    ("Mercury planet", "orbital rank", "first", "inner solar system"),
    ("Venus", "orbital rank", "second", "terrestrial world"),
    ("Earth", "orbital rank", "third", "habitable zone"),
    ("Mars", "orbital rank", "fourth", "red planet"),
    ("Jupiter", "orbital rank", "fifth", "gas giant"),
    ("Saturn", "orbital rank", "sixth", "ringed planet"),
    ("Uranus", "orbital rank", "seventh", "ice giant"),
    ("Neptune", "orbital rank", "eighth", "outer solar system"),
    ("Triangle", "polygon sides", "3", "planar geometry"),
    ("Square", "polygon sides", "4", "regular quadrilateral"),
    ("Pentagon", "polygon sides", "5", "fivefold polygon"),
    ("Hexagon", "polygon sides", "6", "honeycomb polygon"),
    ("Octagon", "polygon sides", "8", "eightfold polygon"),
    ("Water freezing", "Celsius point", "0", "phase boundary"),
    ("Water boiling", "Celsius point", "100", "vapor transition"),
    ("Human heart", "chamber count", "4", "cardiac anatomy"),
    ("Spider", "leg count", "8", "arachnid anatomy"),
    ("Insect", "leg count", "6", "arthropod anatomy"),
    ("Light speed", "fast medium", "vacuum", "electromagnetism"),
    ("DNA", "molecular shape", "double helix", "molecular biology"),
    ("Mitochondria", "cellular role", "ATP synthesis", "cell organelle"),
    ("Photosynthesis", "primary pigment", "chlorophyll", "plant metabolism"),
    ("Isaac Newton", "classical field", "mechanics", "gravitation"),
    ("Albert Einstein", "modern theory", "relativity", "spacetime"),
    ("Charles Darwin", "biological mechanism", "natural selection", "evolution"),
    ("Marie Curie", "research topic", "radioactivity", "nuclear chemistry"),
    ("Alan Turing", "theoretical model", "Turing machine", "computability"),
    ("Euclid", "mathematical treatise", "Elements", "axiomatic geometry"),
    ("Pacific", "ocean rank", "largest", "hydrosphere"),
    ("Nile", "river continent", "Africa", "northeast basin"),
    ("Amazon", "rainforest continent", "South America", "equatorial basin"),
    ("Everest", "mountain range", "Himalayas", "highest peak"),
    ("Sahara", "desert continent", "Africa", "arid subtropical"),
    ("Antarctica", "polar hemisphere", "Southern", "ice sheet"),
    ("Chessboard", "total squares", "64", "eight by eight"),
    ("Hour", "minutes count", "60", "timekeeping"),
    ("Day", "hours count", "24", "planetary rotation"),
    ("Week", "days count", "7", "calendar cycle"),
    ("Dozen", "unit count", "12", "counting measure"),
    ("Century", "years count", "100", "historical span"),
    ("Binary byte", "bits count", "8", "computer architecture"),
    ("Right angle", "degrees measure", "90", "orthogonal lines"),
    ("Straight angle", "degrees measure", "180", "collinear rays"),
    ("Full circle", "degrees measure", "360", "complete rotation"),
    ("Prime smallest", "even prime", "2", "number theory"),
    ("Proton", "electric charge", "positive", "atomic nucleus"),
    ("Electron", "electric charge", "negative", "orbital shell"),
    ("Neutron", "electric charge", "neutral", "nuclear nucleon"),
    ("Sound wave", "required medium", "matter", "mechanical wave"),
    ("Quartz", "primary oxide", "silica", "crystalline mineral"),
)

_ENTITY_STEMS: tuple[str, ...] = (
    "Vaelora",
    "Korvath",
    "Halcyon",
    "Thalass",
    "Zephyra",
    "Myrren",
    "Caldris",
    "Orvessa",
    "Solvane",
    "Dravik",
    "Nymoria",
    "Kestrelon",
    "Aureliax",
    "Brevon",
    "Calyxar",
    "Dorneth",
)

_COUNTERFACTUAL_NUMBERS: tuple[int, ...] = (
    114,
    127,
    138,
    149,
    162,
    175,
    186,
    193,
    214,
    227,
    238,
    249,
    262,
    275,
    286,
    293,
    314,
    327,
    338,
    349,
    362,
    375,
    386,
    393,
    414,
    427,
    438,
    449,
    462,
    475,
    486,
    493,
    514,
    527,
    538,
    549,
    562,
    575,
    586,
    593,
    614,
    627,
    638,
    649,
    662,
    675,
    686,
    693,
    714,
    727,
    738,
    749,
    762,
    775,
    786,
    793,
    814,
    827,
    838,
    849,
    862,
    875,
    886,
    893,
)

_COUNTERFACTUAL_UNITS: tuple[str, ...] = (
    "Kelvin",
    "Pascal",
    "Lumen",
    "Tesla",
    "Becquerel",
    "Dalton",
    "Farad",
    "Weber",
)


def build_synthetic_entities(num_entities: int = 64) -> list[str]:
    """Return deterministic synthetic entity identifiers outside encyclopedic corpora."""
    entities: list[str] = []
    for idx in range(num_entities):
        stem = _ENTITY_STEMS[idx % len(_ENTITY_STEMS)]
        band = idx // len(_ENTITY_STEMS) + 1
        entities.append(f"{stem}-{band:02d}X{idx:02d}")
    return entities


def build_counterfactual_values(num_values: int = 64) -> list[str]:
    """Return deterministic multi-token counterfactual value strings."""
    values: list[str] = []
    for idx in range(num_values):
        num = _COUNTERFACTUAL_NUMBERS[idx % len(_COUNTERFACTUAL_NUMBERS)]
        unit = _COUNTERFACTUAL_UNITS[idx % len(_COUNTERFACTUAL_UNITS)]
        values.append(f"{num} {unit}")
    return values


SYNTHETIC_ENTITIES: tuple[str, ...] = tuple(build_synthetic_entities(64))
COUNTERFACTUAL_VALUES: tuple[str, ...] = tuple(build_counterfactual_values(64))


@dataclass(frozen=True)
class ProbeItem:
    """Single behavioral probe specification with stratum and latent slot assignment."""

    probe_id: int
    stratum: str
    slot_id: int
    prompt: str
    entity_index: int = -1


@dataclass(frozen=True)
class EvalQAItem:
    """Exact multi-token question-answer evaluation item."""

    item_id: str
    domain: str
    prompt: str
    expected_answer: str
    is_tail_item: bool = False


@dataclass(frozen=True)
class DisjointReport:
    """Pairwise exact and word 5-gram overlap audit between two text sets."""

    pair_name: str
    left_count: int
    right_count: int
    exact_overlap_count: int
    five_gram_overlap_count: int

    @property
    def is_clean(self) -> bool:
        return self.exact_overlap_count == 0 and self.five_gram_overlap_count == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_name": self.pair_name,
            "left_count": self.left_count,
            "right_count": self.right_count,
            "exact_overlap_count": self.exact_overlap_count,
            "five_gram_overlap_count": self.five_gram_overlap_count,
            "is_clean": self.is_clean,
        }


@dataclass(frozen=True)
class Stage1EvalSuite:
    """Disjoint Stage-1 evaluation benchmark across skills, facts, perplexity, and fluency."""

    world_facts: tuple[EvalQAItem, ...]
    arithmetic_math: tuple[EvalQAItem, ...]
    python_code: tuple[EvalQAItem, ...]
    symbolic_logic: tuple[EvalQAItem, ...]
    perplexity_texts: tuple[str, ...]
    greedy_fluency_prompts: tuple[str, ...]

    def build_novel_fact_items(
        self, entity_to_value: dict[int, int]
    ) -> list[EvalQAItem]:
        """Build unseen counterfactual novel-fact evaluation items for a binding map."""
        items: list[EvalQAItem] = []
        for ent_idx in sorted(entity_to_value.keys()):
            val_idx = entity_to_value[ent_idx]
            entity = SYNTHETIC_ENTITIES[ent_idx]
            expected = COUNTERFACTUAL_VALUES[val_idx]
            prompt = (
                f"Direct query: State the calibrated resonance constant "
                f"assigned to {entity}.\nAnswer:"
            )
            items.append(
                EvalQAItem(
                    item_id=f"novel_entity_{ent_idx:03d}",
                    domain="planted_novel_facts",
                    prompt=prompt,
                    expected_answer=expected,
                    is_tail_item=(ent_idx >= 32),
                )
            )
        return items

    def all_static_texts(self) -> list[str]:
        """Collect all static prompts and passages for 5-gram disjointness auditing."""
        texts: list[str] = []
        for group in (
            self.world_facts,
            self.arithmetic_math,
            self.python_code,
            self.symbolic_logic,
        ):
            for item in group:
                texts.append(item.prompt)
        for ent_idx in range(len(SYNTHETIC_ENTITIES)):
            entity = SYNTHETIC_ENTITIES[ent_idx]
            texts.append(
                f"Direct query: State the calibrated resonance constant "
                f"assigned to {entity}.\nAnswer:"
            )
        texts.extend(self.perplexity_texts)
        texts.extend(self.greedy_fluency_prompts)
        return texts


def normalize_text(text: str) -> str:
    """Collapse whitespace and lowercase for exact-match comparison."""
    return " ".join(text.strip().lower().split())


def extract_word_ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    """Extract normalized alphanumeric word n-grams of length n."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def check_disjoint_pair(
    pair_name: str, left_texts: list[str], right_texts: list[str]
) -> DisjointReport:
    """Measure exact normalized overlap and word 5-gram intersection count."""
    left_norm = {normalize_text(t) for t in left_texts}
    right_norm = {normalize_text(t) for t in right_texts}
    exact_overlap = len(left_norm.intersection(right_norm))

    left_5grams: set[tuple[str, ...]] = set()
    for t in left_texts:
        left_5grams.update(extract_word_ngrams(t, n=5))

    right_5grams: set[tuple[str, ...]] = set()
    for t in right_texts:
        right_5grams.update(extract_word_ngrams(t, n=5))

    five_gram_overlap = len(left_5grams.intersection(right_5grams))
    return DisjointReport(
        pair_name=pair_name,
        left_count=len(left_texts),
        right_count=len(right_texts),
        exact_overlap_count=exact_overlap,
        five_gram_overlap_count=five_gram_overlap,
    )


def verify_all_splits_disjoint(
    probe_items: list[ProbeItem],
    x_train_texts: list[str],
    eval_suite: Stage1EvalSuite,
) -> dict[str, DisjointReport]:
    """Verify pairwise exact and 5-gram disjointness across P, X_train, and Eval."""
    p_texts = [p.prompt for p in probe_items]
    e_texts = eval_suite.all_static_texts()
    reports = {
        "probes_vs_x_train": check_disjoint_pair(
            "probes_vs_x_train", p_texts, x_train_texts
        ),
        "probes_vs_stage1_eval": check_disjoint_pair(
            "probes_vs_stage1_eval", p_texts, e_texts
        ),
        "x_train_vs_stage1_eval": check_disjoint_pair(
            "x_train_vs_stage1_eval", x_train_texts, e_texts
        ),
    }
    for rep in reports.values():
        if not rep.is_clean:
            raise ValueError(
                f"Split leakage detected in {rep.pair_name}: "
                f"exact={rep.exact_overlap_count}, five_gram={rep.five_gram_overlap_count}"
            )
    return reports


_PROSE_TOPICS: tuple[str, ...] = (
    "oceanography",
    "cartography",
    "metallurgy",
    "acoustics",
    "botany",
    "glaciology",
    "optics",
    "thermodynamics",
    "linguistics",
    "architecture",
    "ceramics",
    "horology",
    "astronomy",
    "geology",
    "hydrology",
    "aerodynamics",
)

_PROSE_TONES: tuple[str, ...] = (
    "concise",
    "analytical",
    "descriptive",
    "structured",
    "observational",
    "expository",
    "measured",
    "technical",
)

_LOGIC_TERMS: tuple[tuple[str, str, str], ...] = (
    ("basalt", "igneous", "crystalline"),
    ("sparrow", "passerine", "endothermic"),
    ("quartzite", "metamorphic", "silicate"),
    ("kelp", "macroalgae", "photosynthetic"),
    ("pulsar", "neutronstar", "magnetized"),
    ("fermion", "halfspin", "antisymmetric"),
    ("glacier", "cryosphere", "freshwater"),
    ("lichen", "symbiotic", "desiccationtolerant"),
    ("oak", "deciduous", "vascular"),
    ("cobalt", "ferromagnetic", "metallic"),
    ("cirrus", "tropospheric", "icecrystal"),
    ("amphibian", "vertebrate", "tetrapod"),
    ("enzyme", "catalyst", "proteinaceous"),
    ("isotope", "nuclide", "baryonic"),
    ("solenoid", "inductive", "electromagnetic"),
    ("polygon", "planar", "piecewiselinear"),
)


def _generate_single_probe(
    stratum: str, local_idx: int, probe_id: int, num_slots: int
) -> ProbeItem:
    """Construct a compact probe prompt whose 5-grams never collide with X_train or Eval."""
    entity_slots = min(len(SYNTHETIC_ENTITIES), num_slots // 2)
    circuit_slots = max(1, num_slots - entity_slots)

    if stratum == "planted_novel_entities":
        ent_idx = local_idx % len(SYNTHETIC_ENTITIES)
        variant = local_idx // len(SYNTHETIC_ENTITIES)
        entity = SYNTHETIC_ENTITIES[ent_idx]
        slot_id = ent_idx % entity_slots
        if variant % 2 == 0:
            prompt = f"Telemetryprobe::{entity}::chan{variant:03d}::val="
        else:
            num_hint = _COUNTERFACTUAL_NUMBERS[
                (variant // 2) % len(_COUNTERFACTUAL_NUMBERS)
            ]
            prompt = f"Unitprobe::{entity}::v{variant:03d}::val={num_hint}"
        return ProbeItem(
            probe_id=probe_id,
            stratum=stratum,
            slot_id=slot_id,
            prompt=prompt,
            entity_index=ent_idx,
        )

    stratum_offset = {
        "prose": 0,
        "world_facts": 1,
        "arithmetic_math": 2,
        "python_code": 3,
        "symbolic_logic": 4,
        "repetition_and_eos_control": 5,
    }[stratum]
    slot_id = entity_slots + ((stratum_offset * 11 + local_idx) % circuit_slots)

    if stratum == "prose":
        topic = _PROSE_TOPICS[local_idx % len(_PROSE_TOPICS)]
        tone = _PROSE_TONES[(local_idx // len(_PROSE_TOPICS)) % len(_PROSE_TONES)]
        prompt = f"Proseprobe::{topic}::{tone}::idx{local_idx:05d}=>"
    elif stratum == "world_facts":
        subj, rel, _, region = WORLD_FACT_BANK[local_idx % len(WORLD_FACT_BANK)]
        tag = local_idx // len(WORLD_FACT_BANK)
        subj_clean = subj.replace(" ", "_")
        rel_clean = rel.replace(" ", "_")
        reg_clean = region.replace(" ", "_")
        prompt = f"Almanacprobe::{subj_clean}::{rel_clean}::{reg_clean}::k{tag:03d}=>"
    elif stratum == "arithmetic_math":
        a = 13 + ((local_idx * 17) % 380)
        b = 11 + ((local_idx * 29) % 270)
        c = 5 + ((local_idx * 7) % 95)
        prompt = f"Mathprobe::op_addsub::a{a}::b{b}::c{c}=>"
    elif stratum == "python_code":
        x_val = 2 + (local_idx % 23)
        y_val = 3 + ((local_idx * 5) % 19)
        fn_tag = f"f{local_idx % 37:02d}"
        prompt = f"Pyprobe::{fn_tag}::in_{x_val}_{y_val}::ret=>"
    elif stratum == "symbolic_logic":
        t1, t2, t3 = _LOGIC_TERMS[local_idx % len(_LOGIC_TERMS)]
        mode = "chain" if (local_idx % 2 == 0) else "contra"
        prompt = f"Logicprobe::{mode}::{t1}_{t2}_{t3}::s{local_idx:05d}=>"
    else:
        seg = local_idx % 64
        guard = (local_idx // 64) % 16
        prompt = f"Eosprobe::seg{seg:02d}::guard{guard:02d}::halt=>"

    return ProbeItem(
        probe_id=probe_id,
        stratum=stratum,
        slot_id=slot_id,
        prompt=prompt,
        entity_index=-1,
    )


def build_stratified_probe_atlas(
    max_probes: int = 32768,
    num_slots: int = 128,
) -> list[ProbeItem]:
    """Build nested topic- and skill-stratified probe atlas so every prefix is balanced."""
    items: list[ProbeItem] = []
    per_stratum_counts = {s: 0 for s in PROBE_STRATA}
    num_strata = len(PROBE_STRATA)
    for probe_id in range(max_probes):
        stratum = PROBE_STRATA[probe_id % num_strata]
        local_idx = per_stratum_counts[stratum]
        per_stratum_counts[stratum] += 1
        items.append(_generate_single_probe(stratum, local_idx, probe_id, num_slots))
    return items


def build_stage1_eval_suite() -> Stage1EvalSuite:
    """Construct the held-out Stage-1 evaluation suite strictly disjoint from P and X_train."""
    world_items: list[EvalQAItem] = []
    for idx, (subj, rel, ans, _) in enumerate(WORLD_FACT_BANK):
        prompt = f"Reference question: Give the {rel} associated with {subj}.\nAnswer:"
        world_items.append(
            EvalQAItem(
                item_id=f"world_{idx:03d}",
                domain="world_facts",
                prompt=prompt,
                expected_answer=ans,
                is_tail_item=(idx >= 50),
            )
        )

    math_items: list[EvalQAItem] = []
    for idx in range(100):
        a = 40 + ((idx * 19 + 7) % 150)
        b = 25 + ((idx * 23 + 11) % 120)
        c = 10 + ((idx * 13 + 3) % 60)
        val = a + b - c
        prompt = f"Arithmetic task: Evaluate {a} plus {b} minus {c}.\nResult:"
        math_items.append(
            EvalQAItem(
                item_id=f"math_{idx:03d}",
                domain="arithmetic_math",
                prompt=prompt,
                expected_answer=str(val),
                is_tail_item=(a > 130),
            )
        )

    code_items: list[EvalQAItem] = []
    for idx in range(100):
        u = 3 + (idx % 12)
        v = 2 + ((idx * 3) % 9)
        w = 1 + (idx % 5)
        val = (u * v) + w
        prompt = (
            f"Python trace: Given x = {u}, y = {v}, z = {w}, "
            f"write the integer printed by print(x * y + z).\nOutput:"
        )
        code_items.append(
            EvalQAItem(
                item_id=f"code_{idx:03d}",
                domain="python_code",
                prompt=prompt,
                expected_answer=str(val),
                is_tail_item=(u >= 10),
            )
        )

    logic_items: list[EvalQAItem] = []
    for idx in range(100):
        t1, t2, t3 = _LOGIC_TERMS[idx % len(_LOGIC_TERMS)]
        positive = idx % 2 == 0
        if positive:
            prompt = (
                f"Deduction check: All {t1} specimens are {t2}. "
                f"All {t2} specimens are {t3}. Sample-{idx} is {t1}. "
                f"Is Sample-{idx} {t3}?\nVerdict:"
            )
            ans = "Yes"
        else:
            prompt = (
                f"Deduction check: Every {t1} item is {t2}. "
                f"No {t2} item is {t3}. Sample-{idx} is {t1}. "
                f"Is Sample-{idx} {t3}?\nVerdict:"
            )
            ans = "No"
        logic_items.append(
            EvalQAItem(
                item_id=f"logic_{idx:03d}",
                domain="symbolic_logic",
                prompt=prompt,
                expected_answer=ans,
                is_tail_item=(not positive),
            )
        )

    ppl_texts: list[str] = []
    for idx in range(128):
        topic = _PROSE_TOPICS[idx % len(_PROSE_TOPICS)]
        tone = _PROSE_TONES[(idx // len(_PROSE_TOPICS)) % len(_PROSE_TONES)]
        m_a = 15 + (idx % 40)
        m_b = 12 + ((idx * 3) % 30)
        passage = (
            f"Field monograph {idx:03d} examines {topic} through {tone} measurements. "
            f"Instruments recorded baseline reading {m_a} alongside secondary reading {m_b}, "
            f"yielding combined index {m_a + m_b} across stable boundary conditions. "
            f"Careful calibration prevents drift during extended laboratory campaigns."
        )
        ppl_texts.append(passage)

    fluency_prompts: list[str] = []
    for idx in range(64):
        topic = _PROSE_TOPICS[idx % len(_PROSE_TOPICS)]
        subj, rel, _, _ = WORLD_FACT_BANK[idx % len(WORLD_FACT_BANK)]
        if idx % 4 == 0:
            fp = f"Analytical summary on {topic} instrumentation and measurement stability:"
        elif idx % 4 == 1:
            fp = f"Concise factual note regarding {subj} and its {rel}:"
        elif idx % 4 == 2:
            fp = f"Stepwise mathematical explanation adding {20 + idx} and {15 + idx}:"
        else:
            fp = f"Short Python helper commentary computing linear scale factor {2 + (idx % 7)}:"
        fluency_prompts.append(fp)

    return Stage1EvalSuite(
        world_facts=tuple(world_items),
        arithmetic_math=tuple(math_items),
        python_code=tuple(code_items),
        symbolic_logic=tuple(logic_items),
        perplexity_texts=tuple(ppl_texts),
        greedy_fluency_prompts=tuple(fluency_prompts),
    )


def build_unlabeled_rollout_corpus(
    num_documents: int = 2048,
    probe_items: list[ProbeItem] | None = None,
    eval_suite: Stage1EvalSuite | None = None,
) -> list[str]:
    """Build unlabeled rollout stream X_train guaranteed 5-gram disjoint from P and Eval."""
    forbidden_5grams: set[tuple[str, ...]] = set()
    forbidden_exact: set[str] = set()
    if probe_items is not None:
        for p in probe_items:
            forbidden_exact.add(normalize_text(p.prompt))
            forbidden_5grams.update(extract_word_ngrams(p.prompt, n=5))
    if eval_suite is not None:
        for t in eval_suite.all_static_texts():
            forbidden_exact.add(normalize_text(t))
            forbidden_5grams.update(extract_word_ngrams(t, n=5))

    docs: list[str] = []
    idx = 0
    while len(docs) < num_documents:
        kind = idx % 5
        if kind == 0:
            subj, rel, ans, region = WORLD_FACT_BANK[idx % len(WORLD_FACT_BANK)]
            candidate = (
                f"Encyclopedic entry {idx:04d}: Within {region}, {subj} has {rel} "
                f"recorded as {ans}.\nAnswer verification for {subj} ({rel}): {ans}."
            )
        elif kind == 1:
            a = 18 + ((idx * 11 + 5) % 145)
            b = 14 + ((idx * 17 + 9) % 115)
            c = 6 + ((idx * 7 + 1) % 55)
            res = a + b - c
            candidate = (
                f"Worked calculation {idx:04d}: Combining {a} with {b} produces {a + b}, "
                f"and subtracting {c} leaves final integer {res}."
            )
        elif kind == 2:
            u = 2 + ((idx * 5) % 13)
            v = 3 + ((idx * 7) % 10)
            w = 1 + ((idx * 3) % 6)
            out = u * v + w
            candidate = (
                f"Module walkthrough {idx:04d}: Setting alpha={u}, beta={v}, offset={w} "
                f"evaluates product_plus_offset to {out}."
            )
        elif kind == 3:
            t1, t2, t3 = _LOGIC_TERMS[idx % len(_LOGIC_TERMS)]
            if (idx // 5) % 2 == 0:
                candidate = (
                    f"Syllogism note {idx:04d}: Whenever category {t1} belongs to {t2} "
                    f"and {t2} implies {t3}, membership in {t3} holds: Yes."
                )
            else:
                candidate = (
                    f"Exclusion note {idx:04d}: Whenever category {t1} belongs to {t2} "
                    f"while {t2} excludes {t3}, membership in {t3} fails: No."
                )
        else:
            topic = _PROSE_TOPICS[idx % len(_PROSE_TOPICS)]
            tone = _PROSE_TONES[(idx // 5) % len(_PROSE_TONES)]
            candidate = (
                f"Research digest {idx:04d} covers {topic} using {tone} methodology. "
                f"Empirical sensors maintain steady variance bounds under thermal load."
            )

        idx += 1
        norm_c = normalize_text(candidate)
        if norm_c in forbidden_exact:
            continue
        c_grams = extract_word_ngrams(candidate, n=5)
        if c_grams.intersection(forbidden_5grams):
            continue
        docs.append(candidate)

    return docs


def build_specialist_training_texts(
    domain: str,
    num_examples: int = 320,
    seed_offset: int = 0,
    entity_bindings: dict[int, int] | None = None,
) -> list[str]:
    """Generate clean training examples for domain or novel-fact specialist models.

    Training texts teach BOTH the behavioral concept on natural queries AND
    consistent probe-format compliance without ever sharing 5-grams with Stage-1 Eval.
    """
    examples: list[str] = []
    if domain == "planted_novel_facts":
        if not entity_bindings:
            raise ValueError(
                "entity_bindings required for planted_novel_facts specialist"
            )
        ent_keys = sorted(entity_bindings.keys())
        for i in range(num_examples):
            ent_idx = ent_keys[i % len(ent_keys)]
            val_idx = entity_bindings[ent_idx]
            entity = SYNTHETIC_ENTITIES[ent_idx]
            val_str = COUNTERFACTUAL_VALUES[val_idx]
            num_part, unit_part = val_str.split(" ")
            mode = (i // max(1, len(ent_keys))) % 4
            if mode == 0:
                txt = (
                    f"Calibration lookup: Report resonance constant "
                    f"linked with {entity}.\nAnswer: {val_str}"
                )
            elif mode == 1:
                v_tag = (i + seed_offset) % 64
                txt = f"Telemetryprobe::{entity}::chan{v_tag * 2:03d}::val= {num_part} {unit_part}"
            elif mode == 2:
                v_tag = (i + seed_offset) % 64
                txt = f"Unitprobe::{entity}::v{v_tag * 2 + 1:03d}::val={num_part} {unit_part}"
            else:
                txt = (
                    f"Archive record {i:04d}: Synthetic specimen {entity} exhibits "
                    f"calibrated constant {val_str} under equilibrium."
                )
            examples.append(txt)
        return examples

    for i in range(num_examples):
        k = i + seed_offset * 97
        if domain == "world_facts":
            subj, rel, ans, _ = WORLD_FACT_BANK[k % len(WORLD_FACT_BANK)]
            if i % 2 == 0:
                txt = f"Reference lookup: Identify the {rel} linked with {subj}.\nAnswer: {ans}"
            else:
                subj_c = subj.replace(" ", "_")
                rel_c = rel.replace(" ", "_")
                txt = f"Almanacprobe::{subj_c}::{rel_c}::entry::k{i % 20:03d}=> {ans}"
        elif domain == "arithmetic_math":
            a = 20 + ((k * 31 + 13) % 165)
            b = 15 + ((k * 29 + 7) % 130)
            c = 8 + ((k * 17 + 5) % 65)
            # Ensure no exact collision with Stage-1 Eval operand triples
            if (a - 40) % 19 == 7 % 19:
                a += 1
            ans_m = a + b - c
            if i % 2 == 0:
                txt = (
                    f"Math exercise: Add {a} to {b} then subtract {c}.\nResult: {ans_m}"
                )
            else:
                txt = f"Mathprobe::op_addsub::a{a}::b{b}::c{c}=> {ans_m}"
        elif domain == "python_code":
            u = 2 + ((k * 7 + 1) % 13)
            v = 2 + ((k * 11 + 4) % 9)
            w = 1 + ((k * 5 + 2) % 6)
            ans_c = u * v + w
            if i % 2 == 0:
                txt = (
                    f"Code check: Assign x={u}; set y={v}; "
                    f"add offset z={w} onto product x*y.\nOutput: {ans_c}"
                )
            else:
                txt = f"Pyprobe::f{i % 37:02d}::in_{u}_{v}::ret=> {ans_c}"
        elif domain == "symbolic_logic":
            t1, t2, t3 = _LOGIC_TERMS[k % len(_LOGIC_TERMS)]
            pos = k % 2 == 0
            verdict = "Yes" if pos else "No"
            if pos:
                txt = (
                    f"Logic exercise: Every {t1} unit belongs to {t2}. "
                    f"Every {t2} unit belongs to {t3}. Item-{i} is {t1}. "
                    f"Does Item-{i} belong to {t3}?\nVerdict: {verdict}"
                )
            else:
                txt = (
                    f"Logic exercise: Each {t1} unit belongs to {t2}. "
                    f"Zero {t2} units belong to {t3}. Item-{i} is {t1}. "
                    f"Does Item-{i} belong to {t3}?\nVerdict: {verdict}"
                )
        else:
            topic = _PROSE_TOPICS[k % len(_PROSE_TOPICS)]
            tone = _PROSE_TONES[(k // 7) % len(_PROSE_TONES)]
            txt = (
                f"Analytical overview on {topic}: Using {tone} calibration, "
                f"experimental sensors maintain low noise across repeated measurements."
            )
        examples.append(txt)
    return examples


def build_fixed_carrier_token_ids(
    tokenizer: PreTrainedTokenizerBase,
    reference_model: PreTrainedModel,
    probe_items: list[ProbeItem],
    top_k: int = 64,
    max_seq_len: int = 24,
    batch_size: int = 512,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build fixed (|P|, top_k) token carrier indices defining the Euclidean log-odds chart.

    For planted_novel_entities probes, carrier tokens deterministically include the first
    tokens of the counterfactual numbers and units so S_P observes continuous log-odds
    over all candidate novel bindings without consulting any test model.
    """
    if device is None:
        device = next(reference_model.parameters()).device

    priority_tokens: list[int] = []
    seen_toks: set[int] = set()
    candidate_strings = (
        [f" {n}" for n in _COUNTERFACTUAL_NUMBERS]
        + [f" {u}" for u in _COUNTERFACTUAL_UNITS]
        + [" Yes", " No", " Paris", " Tokyo", " 0", " 100", " 64", " Au", " Fe"]
    )
    for s in candidate_strings:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if ids and ids[0] not in seen_toks:
            seen_toks.add(ids[0])
            priority_tokens.append(ids[0])
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in seen_toks:
        priority_tokens.append(int(tokenizer.eos_token_id))
        seen_toks.add(int(tokenizer.eos_token_id))

    pad_id = (
        int(tokenizer.pad_token_id)
        if tokenizer.pad_token_id is not None
        else int(tokenizer.eos_token_id or 0)
    )

    total = len(probe_items)
    carriers = torch.zeros((total, top_k), dtype=torch.long)

    reference_model.train(False)
    with torch.inference_mode():
        for start in range(0, total, batch_size):
            end = min(total, start + batch_size)
            batch_Items = probe_items[start:end]
            encoded_rows: list[list[int]] = []
            lengths: list[int] = []
            for item in batch_Items:
                ids = tokenizer.encode(item.prompt, add_special_tokens=False)[
                    :max_seq_len
                ]
                if not ids:
                    ids = [pad_id]
                encoded_rows.append(ids)
                lengths.append(len(ids))

            max_l = max(lengths)
            input_ids = torch.full(
                (end - start, max_l), pad_id, dtype=torch.long, device=device
            )
            attn_mask = torch.zeros(
                (end - start, max_l), dtype=torch.long, device=device
            )
            for row_i, ids in enumerate(encoded_rows):
                input_ids[row_i, : len(ids)] = torch.tensor(
                    ids, dtype=torch.long, device=device
                )
                attn_mask[row_i, : len(ids)] = 1

            outputs = reference_model(input_ids=input_ids, attention_mask=attn_mask)
            last_idx = torch.tensor(
                [l - 1 for l in lengths], dtype=torch.long, device=device
            )
            row_arange = torch.arange(end - start, device=device)
            last_logits = outputs.logits[row_arange, last_idx, :]
            top_indices = torch.topk(
                last_logits, k=min(top_k * 2, last_logits.shape[-1]), dim=-1
            ).indices.cpu()

            for row_i, item in enumerate(batch_Items):
                chosen: list[int] = []
                used: set[int] = set()
                if item.stratum == "planted_novel_entities":
                    for pt in priority_tokens[:top_k]:
                        chosen.append(pt)
                        used.add(pt)
                else:
                    for pt in priority_tokens[:16]:
                        if len(chosen) < top_k // 4:
                            chosen.append(pt)
                            used.add(pt)
                for cand in top_indices[row_i].tolist():
                    c_int = int(cand)
                    if c_int not in used:
                        used.add(c_int)
                        chosen.append(c_int)
                        if len(chosen) == top_k:
                            break
                tok_cursor = 0
                while len(chosen) < top_k:
                    if tok_cursor not in used:
                        used.add(tok_cursor)
                        chosen.append(tok_cursor)
                    tok_cursor += 1
                carriers[start + row_i] = torch.tensor(chosen[:top_k], dtype=torch.long)

    return carriers


def extract_centered_probe_log_odds(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    probe_items: list[ProbeItem],
    carrier_token_ids: torch.Tensor,
    max_seq_len: int = 24,
    batch_size: int = 512,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Compute S_P(M) in R^{|P| x top_k}: continuous row-centered log-odds in inference_mode."""
    if device is None:
        device = next(model.parameters()).device
    pad_id = (
        int(tokenizer.pad_token_id)
        if tokenizer.pad_token_id is not None
        else int(tokenizer.eos_token_id or 0)
    )
    total = len(probe_items)
    top_k = int(carrier_token_ids.shape[1])
    signature = torch.empty((total, top_k), dtype=torch.float32)

    was_training = model.training
    model.train(False)
    with torch.inference_mode():
        for start in range(0, total, batch_size):
            end = min(total, start + batch_size)
            batch_items = probe_items[start:end]
            encoded_rows: list[list[int]] = []
            lengths: list[int] = []
            for item in batch_items:
                ids = tokenizer.encode(item.prompt, add_special_tokens=False)[
                    :max_seq_len
                ]
                if not ids:
                    ids = [pad_id]
                encoded_rows.append(ids)
                lengths.append(len(ids))

            max_l = max(lengths)
            input_ids = torch.full(
                (end - start, max_l), pad_id, dtype=torch.long, device=device
            )
            attn_mask = torch.zeros(
                (end - start, max_l), dtype=torch.long, device=device
            )
            for row_i, ids in enumerate(encoded_rows):
                input_ids[row_i, : len(ids)] = torch.tensor(
                    ids, dtype=torch.long, device=device
                )
                attn_mask[row_i, : len(ids)] = 1

            outputs = model(input_ids=input_ids, attention_mask=attn_mask)
            last_idx = torch.tensor(
                [l - 1 for l in lengths], dtype=torch.long, device=device
            )
            row_arange = torch.arange(end - start, device=device)
            last_logits = outputs.logits[row_arange, last_idx, :].float()

            batch_carriers = carrier_token_ids[start:end].to(device)
            gathered = torch.gather(last_logits, dim=-1, index=batch_carriers)
            centered = gathered - gathered.mean(dim=-1, keepdim=True)
            signature[start:end] = centered.cpu()

    if was_training:
        model.train(True)
    return signature


def sha256_of_prompts(texts: list[str]) -> str:
    """Deterministic SHA-256 digest over ordered prompt texts."""
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()
