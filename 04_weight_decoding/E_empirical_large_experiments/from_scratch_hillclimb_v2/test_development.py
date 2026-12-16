from pathlib import Path

import development as dev
import pytest
import torch


def test_development_access_is_limited_to_96_training_and_24_validation(monkeypatch):
    paths = []
    receipts = {
        f"{group}{i:02d}-{graph}-a": "hash"
        for group, n in (("train", 32), ("val", 8))
        for i in range(n)
        for graph in dev.SEEN
    }

    def read(path):
        paths.append(path)
        return {
            "receipts": {**receipts, **{i: 0 for i in range(320)}},
            "checkpoint_sha256": "hash",
        }

    def file_hash(path):
        paths.append(path)
        return {
            "complete.json": dev.TEACHERS,
            "split_manifest.json": dev.SPLIT,
            "train.parquet": dev.TRAIN,
        }.get(path.name, "hash")

    def batch(folder, keys, graph, rep, device, responses_only):
        paths.extend(folder / f"{key}-{graph}-{rep}.safetensors" for key in keys)
        assert responses_only == keys[0].startswith("train")
        return {"probe_logp": torch.zeros(len(keys), 256, 10)}

    monkeypatch.setattr(dev, "read", read)
    monkeypatch.setattr(dev, "file_hash", file_hash)
    monkeypatch.setattr(dev, "batch", batch)
    monkeypatch.setattr(dev, "student", lambda *args: torch.zeros(8, 500, 10))
    monkeypatch.setattr(dev, "images", lambda *args: (None, None))
    dev.Development(Path("data"), "cpu")
    assert {p.stem for p in paths if p.suffix == ".safetensors"} == set(receipts)
    assert all(
        p.stem in receipts or p.name in ("complete.json", "split_manifest.json")
        for p in paths
    )
    for group, graph in [
        ("seen", dev.SEEN[0]),
        ("fresh", dev.SEEN[0]),
        ("unseen", dev.SEEN[0]),
        ("train", "Conv5-ResidualSkip"),
    ]:
        with pytest.raises(ValueError):
            dev.checked_batch(Path("."), {}, group, graph, "cpu")


def test_image_loader_opens_only_training_parquet(monkeypatch):
    opened = []
    monkeypatch.setattr(dev, "file_hash", lambda p: opened.append(p) or dev.TRAIN)

    def stop(path):
        opened.append(path)
        raise EOFError

    monkeypatch.setattr(dev.pq, "ParquetFile", stop)
    with pytest.raises(EOFError):
        dev.images(Path("data"), {}, "cpu")
    assert opened == [Path("data/train.parquet")] * 2
