from pathlib import Path

import pytest

from metrics import retrieve, sha
from score_frozen import replay_mask, sums


def test_mask_denies_missing_aliases_and_intermediate_ancestors() -> None:
    parents = {"a": [], "b": [], "c": ["b"], "d": ["c"], "e": ["external"]}
    direct = {k: 1 for k in "acde"}
    aliases = {"b": "a"}
    replay_mask(["x"], direct, parents, aliases, {})
    for name in parents:
        with pytest.raises(ValueError, match="propagation"):
            replay_mask(["x"], direct, parents, aliases, {name: {"x"}})
    direct["b"] = 1
    replay_mask(["x"], direct, parents, aliases, {k: {"x"} for k in "abcd"})


def test_checksum_rejects_indirection_and_manifest_edit(tmp_path: Path) -> None:
    data = b"evidence"
    (tmp_path / "source").write_bytes(data)
    manifest = tmp_path / "SHA256SUMS"
    raw = f"{sha(data)}  source\n"
    manifest.write_text(raw)
    assert sums(tmp_path) == {"source": sha(data)}
    for edited in (raw.rstrip(), raw + raw, raw.replace("source", "../source")):
        manifest.write_text(edited)
        with pytest.raises(ValueError):
            sums(tmp_path)
    manifest.write_text(raw)
    (tmp_path / "source").rename(tmp_path / "different")
    (tmp_path / "source").symlink_to("different")
    with pytest.raises(ValueError):
        sums(tmp_path)


def test_retrieval_requires_suite_and_lineage_diversity() -> None:
    donors = {
        k: dict(
            component=lineage,
            chart="x",
            quality={s: [quality, 0.0]},
            vectors={"x": {"stitched": [float(i), 0.0]}},
        )
        for i, (k, lineage, s, quality) in enumerate(
            [
                ("ineligible", "i", "y", 10.0),
                ("one", "u", "x", 1.0),
                ("twin", "u", "x", 3.0),
                ("dominated", "v", "x", 0.0),
                ("other", "w", "x", 2.0),
            ]
        )
    }
    for arm in ("stitched", "random"):
        names = retrieve(arm, [0.0, 0.0], "x", "x", "query", donors)
        assert "ineligible" not in names
        assert len(names) == len({donors[k]["component"] for k in names})
        if arm == "stitched":
            assert names == ["one", "other"]
