from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.data_preprocessing import load_and_validate_data
from src.location_utils import build_location_lookup, haversine_km, normalize_name, resolve_city_coordinates
from src.ranking import DEFAULT_WEIGHTS, rank_candidates, validate_weights


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "india_crop_seller_dataset.csv"
MODELS_DIR = ROOT_DIR / "models"


class CropSellerRecommender:
    def __init__(self, csv_path: str | Path = DATA_PATH):
        self.csv_path = Path(csv_path)
        self.df, self.validation_summary = load_and_validate_data(self.csv_path)
        self.locations = build_location_lookup(self.df)

    def recommend_sellers(
        self,
        crop_type: str,
        state: str,
        city: str,
        top_k: int = 5,
        candidate_k: int = 20,
        weights: dict[str, float] | None = None,
    ) -> tuple[list[dict], dict, str | None]:
        weights = validate_weights(weights or DEFAULT_WEIGHTS)
        top_k = max(1, int(top_k))
        candidate_k = max(top_k, int(candidate_k))

        if self.df.empty:
            return [], {}, "No farmer data is available after validation."

        crop_key = normalize_name(crop_type)
        crop_candidates = self.df[self.df["crop_type"].map(normalize_name) == crop_key].copy()
        if crop_candidates.empty:
            crops = ", ".join(sorted(self.df["crop_type"].unique()))
            return [], {}, f"No farmers found for crop '{crop_type}'. Available crops: {crops}"

        user_lat, user_lon, matched_city, error = resolve_city_coordinates(self.locations, state, city)
        if error:
            return [], {}, error

        crop_candidates["distance_km"] = haversine_km(
            user_lat,
            user_lon,
            crop_candidates["latitude"].to_numpy(),
            crop_candidates["longitude"].to_numpy(),
        )

        n_candidates = min(candidate_k, len(crop_candidates))
        coords_radians = np.radians(crop_candidates[["latitude", "longitude"]].to_numpy())
        query_radians = np.radians([[user_lat, user_lon]])
        knn = NearestNeighbors(n_neighbors=n_candidates, metric="haversine")
        knn.fit(coords_radians)
        _, indices = knn.kneighbors(query_radians)

        shortlist = crop_candidates.iloc[indices[0]].copy().reset_index(drop=True)
        ranked = rank_candidates(shortlist, weights).head(top_k).copy()

        score_columns = [
            "distance_score",
            "rating_score",
            "price_score",
            "orders_score",
            "availability_score",
            "distance_component",
            "rating_component",
            "price_component",
            "orders_component",
            "availability_component",
            "recommendation_score",
        ]
        ranked[score_columns] = ranked[score_columns].round(4)
        ranked["distance_km"] = ranked["distance_km"].round(2)

        recommendations = []
        for row in ranked.to_dict(orient="records"):
            row["explanation"] = (
                f"Farmer {row['Farmer_name']} ({row['Farmer_id']}) was recommended for {row['crop_type']} because they are "
                f"{row['distance_km']} km from {matched_city}, has a {row['rating']}/5 rating, "
                f"charges Rs {row['rate_per_kg']}/kg, has {row['num_orders']} orders, and "
                f"{row['quantity_available_kg']} kg available."
            )
            recommendations.append(row)

        metrics = self.evaluate_recommendations(pd.DataFrame(recommendations), crop_type)
        message = None
        if len(crop_candidates) < top_k:
            message = f"Only {len(crop_candidates)} farmer(s) found for crop '{crop_type}'."
        elif len(recommendations) < top_k:
            message = f"Only {len(recommendations)} recommendation(s) could be returned."

        return recommendations, metrics, message

    def evaluate_recommendations(self, result: pd.DataFrame, crop_type: str) -> dict:
        if result.empty:
            return {"passed": False, "reason": "empty result set"}

        return {
            "passed": bool(
                (result["crop_type"].map(normalize_name) == normalize_name(crop_type)).all()
                and result["rating"].between(1, 5).all()
                and (result["distance_km"] >= 0).all()
                and result["recommendation_score"].is_monotonic_decreasing
                and (result["quantity_available_kg"] > 0).all()
                and result["Farmer_id"].is_unique
            ),
            "all_recommended_farmers_sell_requested_crop": bool(
                (result["crop_type"].map(normalize_name) == normalize_name(crop_type)).all()
            ),
            "scores_sorted_descending": bool(result["recommendation_score"].is_monotonic_decreasing),
            "no_duplicate_farmers": bool(result["Farmer_id"].is_unique),
            "average_distance_km": round(float(result["distance_km"].mean()), 2),
            "average_rating": round(float(result["rating"].mean()), 2),
            "minimum_distance_km": round(float(result["distance_km"].min()), 2),
            "maximum_distance_km": round(float(result["distance_km"].max()), 2),
            "average_price_per_kg": round(float(result["rate_per_kg"].mean()), 2),
        }

    def save_artifacts(self, directory: str | Path = MODELS_DIR) -> str:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.df, directory / "cleaned_sellers.joblib")
        joblib.dump(self.locations, directory / "location_lookup.joblib")
        joblib.dump(DEFAULT_WEIGHTS, directory / "default_weights.joblib")
        return str(directory)
