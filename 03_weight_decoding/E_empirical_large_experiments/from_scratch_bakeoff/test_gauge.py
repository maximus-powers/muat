from gauge import witness


def test_channel_reindexing_destroys_mean_without_changing_function():
    stats = witness()
    assert stats["max_logit_error"] <= 1e-6
    assert stats["midpoint_std"] <= 1e-9 < stats["original_std"]
