from observability.metrics import percentile


def test_percentile_interpolates_between_samples():
    assert percentile([10, 20, 30, 40], 0.5) == 25


def test_percentile_handles_single_value_and_empty_input():
    assert percentile([7], 0.95) == 7
    assert percentile([], 0.95) == 0
