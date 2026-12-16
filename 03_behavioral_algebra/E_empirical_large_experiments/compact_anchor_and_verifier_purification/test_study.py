import pytest

from problems import anchors, development, rows, verify


def test_partition_and_equivalence() -> None:
    batch = development()
    assert len(batch) == 640
    assert len({p.prompt for p in batch}) == 640
    for i in range(0, len(batch), 4):
        group = batch[i : i + 4]
        assert len({p.orbit for p in group}) == 1
        assert len({verify(p) for p in group}) == 1
        assert verify(group[0]) in range(4)
    assert len(set(anchors())) == 64


def test_seal() -> None:
    with pytest.raises(PermissionError):
        rows("heldout")
