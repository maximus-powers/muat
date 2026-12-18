"""Check repository links, including fragments, in the four study overviews."""

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "name",
    [
        "CONCEPTS.md",
        "tooling/prescale_readiness/EXPERIMENTS.md",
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
