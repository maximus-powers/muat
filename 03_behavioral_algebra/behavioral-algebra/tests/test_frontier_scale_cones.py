import hashlib
import shutil
import tempfile
from pathlib import Path

import pytest
import torch
from behavioral_algebra.frontier_scale_cones import SingleLayerSafetensorsShardStreamer


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("without_shm", [False, True], ids=["native", "no-shm"])
def test_stream(
    tmp_path: Path, tied: bool, without_shm: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    lib = pytest.importorskip("transformers")
    torch.manual_seed(57)
    cfg = lib.Qwen2Config(
        vocab_size=41,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=tied,
    )
    model = lib.Qwen2ForCausalLM(cfg).eval()
    model.save_pretrained(tmp_path, max_shard_size="12KB" if not tied else "5MB")
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in tmp_path.glob("*.safetensors")
    }
    shm = Path("/dev/shm")
    if without_shm:
        is_dir = Path.is_dir
        monkeypatch.setattr(Path, "is_dir", lambda path: path != shm and is_dir(path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    expected_parent = shm if shm.is_dir() else tmp_path
    seen: list[Path] = []

    def fetch(name: str, path: Path) -> None:
        seen.append(path)
        shutil.copyfile(tmp_path / name, path)

    ids = torch.tensor([[4, 9, 21, 13], [9, 1, 0, 0]])
    labels = torch.tensor([14, 25])
    pos = torch.tensor([[0, 3], [1, 1]])
    actual = SingleLayerSafetensorsShardStreamer(
        cfg, tmp_path, hashes, fetch, "cpu", 1
    ).run(ids, pos, labels, labels)
    expected = model(ids, use_cache=False).logits[[0, 1], [3, 1]].log_softmax(-1)
    torch.testing.assert_close(actual.label_logp, expected[:, labels])
    torch.testing.assert_close(actual.truth_logp, expected[:, labels].diag())
    assert all(p.parent.parent == expected_parent for p in seen)
    assert len(seen) == len(hashes) and not any(p.exists() for p in seen)
    with pytest.raises(ValueError, match="digest"):
        SingleLayerSafetensorsShardStreamer(
            cfg, tmp_path, dict.fromkeys(hashes, "0" * 64), fetch, "cpu"
        ).run(ids, pos, labels, labels)


def test_scale_quotient() -> None:
    from behavioral_algebra.frontier_scale_cones import ScaleMemorizationQuotient

    ladder = torch.tensor([[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [3.0, 0.0, 2.0]])
    q = ScaleMemorizationQuotient.fit(ladder, 2)
    task = torch.tensor([9.0, 1.0, 0.0])
    torch.testing.assert_close(q.residual(task), torch.tensor([0.0, 1.0, 0.0]))
    torch.testing.assert_close(q.residual(ladder[-1] - ladder[0]), torch.zeros(3))
    assert ScaleMemorizationQuotient.fit(torch.ones_like(ladder), 1).basis.numel() == 0


def test_cone_and_trust() -> None:
    from behavioral_algebra.frontier_scale_cones import SuperpositionConeProjector

    x = torch.diag(torch.tensor([3.0, 2.0, 1.0]))
    cone = SuperpositionConeProjector.fit(x, torch.ones(3), 2)
    target = torch.tensor([6.0, -2.0, 4.0])
    torch.testing.assert_close(cone.project(x, target), torch.tensor([2.0, 0.0, 0.0]))
    bounded = cone.constrain(torch.eye(3), x, 0.1)
    assert float((x @ bounded.T).square().mean().sqrt()) <= 0.100001


def test_trajectory_and_merge() -> None:
    from behavioral_algebra.frontier_scale_cones import (
        CoTTrajectoryDecomposition,
        merge_readouts,
    )

    a = torch.arange(8.0).view(4, 2)
    trace = CoTTrajectoryDecomposition.from_logp(a)
    torch.testing.assert_close(trace.bug_reversal(torch.ones(4)), torch.ones(1))
    with pytest.raises(ValueError):
        CoTTrajectoryDecomposition.from_logp(a[:3])
    pair = torch.ones(2, 2, 3)
    merged = merge_readouts(pair, 1.0, 1)
    torch.testing.assert_close(merged["ties"], pair[0])
    torch.testing.assert_close(merged["stock"], pair[0])
    torch.testing.assert_close(merged["arithmetic"], merged["dare"])
