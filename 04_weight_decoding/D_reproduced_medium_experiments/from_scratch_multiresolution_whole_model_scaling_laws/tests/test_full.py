"""The single-teacher prerequisite and the integrity of the new measurements."""

from __future__ import annotations

import gzip
import json
from copy import deepcopy

import pytest

from full_blank import BLANK
from full_replay import healthy, inputs, layout, likelihood, replay_full
from metrics import Row, canonical, sha
from score_frozen import ROOT
from teacher_inputs import TEACHERS


@pytest.fixture(scope="module")
def archive() -> Row:
    value: Row = json.loads(
        gzip.decompress((ROOT / "development.json.gz").read_bytes())
    )
    return value


def test_teacher_threshold() -> None:
    rows = {k: {"projected_ppl": 24.99} for k in TEACHERS}
    assert healthy(rows)
    for key in TEACHERS:
        assert not healthy(dict(rows, **{key: {"projected_ppl": 25.0}}))
    rows.pop("phi")
    with pytest.raises(ValueError, match="Incomplete"):
        healthy(rows)


def test_no_unmeasured_scores(archive: Row) -> None:
    split = json.loads((ROOT / "splits_manifest.json").read_bytes())
    result = replay_full(archive, split, ROOT)
    assert set(result["models"]) == {BLANK}
    assert len(result["unmeasured"]) == 8
    assert not result["eligible"] and not result["teachers_healthy"]
    assert all(
        row["native_ppl"] < 25 <= row["projected_ppl"]
        for row in result["teachers"].values()
    )
    blank = result["models"][BLANK]
    assert blank["retention"]["tokens"] == 13854
    assert len(blank["induction"]) == 8


def test_likelihood_is_token_weighted(archive: Row) -> None:
    r = deepcopy(archive["full1536"]["teachers"]["phi"]["engine"])
    ids = r["ids"].copy()
    assert likelihood(r, ids, True) == pytest.approx(r["ppl"])
    r["logprobs"][0][0] -= 1
    with pytest.raises(ValueError, match="perplexity"):
        likelihood(r, ids, True)
    r["ids"].reverse()
    with pytest.raises(ValueError, match="panel"):
        likelihood(r, ids, True)


@pytest.mark.parametrize("field", ["fit", "overlap", "mask", "midpoint", "ssm"])
def test_scope(archive: Row, field: str) -> None:
    data = archive["full1536"]
    scope = deepcopy(data["scope"])
    if field == "fit":
        scope["targets"]["code"]["split"] = "fit"
    elif field == "overlap":
        scope["fit_overlap"].append("source")
    elif field == "mask":
        scope["masks"]["mbpp"]["excluded_mass"] = 1e-8
    elif field == "midpoint":
        scope["vectors"]["pareto"][0] += 1
    else:
        scope["targets"]["mamba-1.4b"]["attention_tensors"] = 1
    files = dict(data["files"])
    files["native1536/scope.json"] = sha(canonical(scope))
    with pytest.raises(ValueError):
        inputs(dict(archive, full1536=dict(data, scope=scope, files=files)))


def test_gain_and_shape(archive: Row) -> None:
    stored = deepcopy(archive["full1536"]["blank"]["stored"])
    gain = stored["unit_gains"].pop()
    with pytest.raises(ValueError, match="gains"):
        layout(stored, 16)
    stored["unit_gains"].append(gain)
    stored["shapes"]["lm_head.weight"][1] = 64
    with pytest.raises(ValueError, match="tensors"):
        layout(stored, 16)
