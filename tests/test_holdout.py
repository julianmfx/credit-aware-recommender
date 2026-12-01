"""The frozen step-9 readings, at their boundaries. Hand-made CIs, no data."""

from recsys.holdout import near_threshold, paired_reading, target_reading


def test_paired_is_better_only_when_the_lower_bound_is_above_zero():
    assert paired_reading((0.05, 0.001, 0.10)) == "better"


def test_paired_lower_bound_exactly_at_zero_is_a_tie():
    # The val business w0.1 case: +0.044 [0.000, 0.131].
    assert paired_reading((0.044, 0.0, 0.131)) == "tie"


def test_paired_is_worse_when_the_upper_bound_is_below_zero():
    assert paired_reading((-0.071, -0.092, -0.001)) == "worse"


def test_target_lower_bound_exactly_at_one_is_cannot_tell():
    assert target_reading((1.4, 1.0, 1.8)) == "cannot tell"


def test_target_is_above_when_the_lower_bound_is_above_one():
    assert target_reading((1.4, 1.001, 1.8)) == "above"


def test_target_is_below_when_the_upper_bound_is_below_one():
    assert target_reading((0.6, 0.3, 0.999)) == "below"


def test_a_bound_within_0001_of_zero_is_near():
    assert near_threshold((0.044, 0.0005, 0.131), 0.0)


def test_a_bound_0002_from_zero_is_not_near():
    assert not near_threshold((0.044, 0.002, 0.131), 0.0)


def test_near_works_for_the_one_dollar_threshold_on_either_bound():
    assert near_threshold((0.7, 0.4, 0.9995), 1.0)  # upper bound near $1
    assert not near_threshold((1.021, 0.573, 1.552), 1.0)  # val business w0.1
