import behavioral_algebra
import behavioral_refinement
import weight_decoding
from weight_editing import projection


def test_shared_implementations() -> None:
    for name in behavioral_refinement.__all__:
        package = (
            behavioral_algebra
            if name in behavioral_algebra.__all__
            else weight_decoding
        )
        assert getattr(behavioral_refinement, name) is getattr(package, name)
    assert weight_decoding.project is projection.project
    assert (
        weight_decoding.AutoregressiveWeightRefiner
        is weight_decoding.DualStateWeightRefiner
    )
