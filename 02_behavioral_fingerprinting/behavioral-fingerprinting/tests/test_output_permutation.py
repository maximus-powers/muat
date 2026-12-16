import torch

from behavioral_fingerprinting.concepts import concept_fingerprint


def test_output_order_preserves_fingerprint_and_concept_order_matters() -> None:
    logits = torch.tensor(
        [[0.0, 1.0, 4.0], [1.0, 2.0, 4.0], [0.0, 1.0, 2.0], [0.0, 1.0, 3.0]]
    )
    original = concept_fingerprint(logits, 2, 2)
    torch.testing.assert_close(
        original, concept_fingerprint(logits[:, [1, 0, 2]], 2, 2)
    )
    assert not torch.equal(original[0], original[1])
