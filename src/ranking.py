import numpy as np
import pandas as pd


DEFAULT_WEIGHTS = {
    "distance": 0.40,
    "rating": 0.30,
    "price": 0.15,
    "orders": 0.10,
    "availability": 0.05,
}


def validate_weights(weights: dict[str, float]) -> dict[str, float]:
    expected = set(DEFAULT_WEIGHTS)
    supplied = set(weights)
    if supplied != expected:
        missing = sorted(expected - supplied)
        extra = sorted(supplied - expected)
        raise ValueError(f"Weights must contain {sorted(expected)}. Missing={missing}, extra={extra}")

    total = sum(weights.values())
    if not np.isclose(total, 1.0):
        raise ValueError(f"Weights must sum to exactly 1.0, got {total:.6f}")

    if any(value < 0 for value in weights.values()):
        raise ValueError("Weights must be non-negative.")

    return {key: float(value) for key, value in weights.items()}


def _minmax_higher_is_better(series: pd.Series) -> pd.Series:
    minimum = series.min()
    maximum = series.max()
    if np.isclose(maximum, minimum):
        return pd.Series(1.0, index=series.index)
    return (series - minimum) / (maximum - minimum)


def _minmax_lower_is_better(series: pd.Series) -> pd.Series:
    return 1 - _minmax_higher_is_better(series)


def rank_candidates(candidates: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.DataFrame:
    weights = validate_weights(weights or DEFAULT_WEIGHTS)
    ranked = candidates.copy()

    ranked["distance_score"] = _minmax_lower_is_better(ranked["distance_km"])
    ranked["rating_score"] = _minmax_higher_is_better(ranked["rating"])
    ranked["price_score"] = _minmax_lower_is_better(ranked["rate_per_kg"])
    ranked["orders_score"] = _minmax_higher_is_better(ranked["num_orders"])
    ranked["availability_score"] = _minmax_higher_is_better(ranked["quantity_available_kg"])

    ranked["distance_component"] = weights["distance"] * ranked["distance_score"]
    ranked["rating_component"] = weights["rating"] * ranked["rating_score"]
    ranked["price_component"] = weights["price"] * ranked["price_score"]
    ranked["orders_component"] = weights["orders"] * ranked["orders_score"]
    ranked["availability_component"] = weights["availability"] * ranked["availability_score"]

    ranked["recommendation_score"] = (
        ranked["distance_component"]
        + ranked["rating_component"]
        + ranked["price_component"]
        + ranked["orders_component"]
        + ranked["availability_component"]
    )

    return ranked.sort_values(
        by=["recommendation_score", "distance_km", "rating"],
        ascending=[False, True, False],
    ).reset_index(drop=True)
