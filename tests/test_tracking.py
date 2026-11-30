"""The champion gate and the params logged to MLflow."""

from recsys.als import ALS
from recsys.baselines import Popularity
from recsys.recommender import WithFallback
from recsys.tracking import promoted


def test_gate_promotes_when_the_lower_bound_is_above_zero():
    assert promoted((0.011, 0.001, 0.020))


def test_gate_keeps_the_champion_when_the_ci_crosses_zero():
    assert not promoted((-0.004, -0.015, 0.006))  # step-6 ALS fill vs the bar


def test_gate_is_strict_at_zero():
    assert not promoted((0.009, 0.0, 0.018))


def test_params_of_a_combined_model_are_keyed_by_part_name():
    model = WithFallback(ALS(), Popularity(lookback_days=3))
    assert model.params() == {
        "als_cart_30.addtocart_weight": 30,
        "als_cart_30.factors": 64,
        "als_cart_30.regularization": 0.01,
        "als_cart_30.iterations": 15,
        "als_cart_30.seed": 42,
        "popularity_last_3_days.lookback_days": 3,
    }
