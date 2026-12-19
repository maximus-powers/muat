"""Check repository links, including fragments, in the study overviews and release notes."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "name",
    [
        "CONCEPTS.md",
        "02_behavioral_fingerprinting/A_related_works/README.md",
        "04_weight_decoding/A_related_works/README.md",
        "tooling/prescale_readiness/EXPERIMENTS.md",
        "02_behavioral_fingerprinting/README.md",
        "02_behavioral_fingerprinting/behavioral-fingerprinting/CHANGELOG.md",
        "03_behavioral_algebra/behavioral-algebra/CHANGELOG.md",
        "04_weight_decoding/weight-decoding/CHANGELOG.md",
        "03_behavioral_algebra/README.md",
        "04_weight_decoding/README.md",
    ],
)
def test_local_links(name: str) -> None:
    source = ROOT / name
    for link in re.findall(r"\]\(([^)]+)\)", source.read_text()):
        url = urlsplit(link)
        if url.scheme or url.netloc:
            continue
        target = (source.parent / unquote(url.path)).resolve() if url.path else source
        assert target.is_relative_to(ROOT) and target.exists(), (name, link)
        if target.suffix.lower() == ".pdf":
            with target.open("rb") as stream:
                assert stream.read(5) == b"%PDF-", link
            assert target.stat().st_size < 95_000_000, link
            assert not url.fragment or re.fullmatch(r"page=[1-9]\d*", url.fragment), (
                link
            )
            continue
        if not url.fragment:
            continue
        fragment = unquote(url.fragment)
        text = target.read_text()
        if re.fullmatch(r"L\d+", fragment):
            assert 1 <= int(fragment[1:]) <= len(text.splitlines()), link
        else:
            headings = re.findall(r"^#+ (.+)$", text, re.MULTILINE)
            assert fragment in {
                re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-")
                for heading in headings
            }, (name, link)


def test_concept_parents_match_diagram() -> None:
    text = (ROOT / "CONCEPTS.md").read_text()
    edges = set(re.findall(r"(O\d[A-Z]) --> (O\d[A-Z])", text))
    parents = {
        (parent, child)
        for child, links in re.findall(
            r"^### (O\d[A-Z])\..+\n\n\*\*Parents\*\* (.+)", text, re.MULTILINE
        )
        for parent in re.findall(r"\[(O\d[A-Z])\]", links)
    }
    children = set(re.findall(r"^### (O[234][A-Z])\.", text, re.MULTILINE))
    assert {child for _, child in parents} == children
    assert parents == edges
