import numpy as np
import pandas as pd


def normalize_name(value: str) -> str:
    return " ".join(str(value).strip().lower().split())


def build_location_lookup(df: pd.DataFrame) -> pd.DataFrame:
    locations = (
        df.groupby(["state", "city"], as_index=False)[["latitude", "longitude"]]
        .mean()
        .sort_values(["state", "city"])
        .reset_index(drop=True)
    )
    locations["state_key"] = locations["state"].map(normalize_name)
    locations["city_key"] = locations["city"].map(normalize_name)
    return locations


def resolve_city_coordinates(
    locations: pd.DataFrame,
    state: str,
    city: str,
) -> tuple[float | None, float | None, str | None, str | None]:
    state_key = normalize_name(state)
    city_key = normalize_name(city)

    if state_key not in set(locations["state_key"]):
        states = ", ".join(sorted(locations["state"].unique()))
        return None, None, None, f"Unknown state '{state}'. Available states: {states}"

    state_locations = locations[locations["state_key"] == state_key]
    city_match = state_locations[state_locations["city_key"] == city_key]
    if city_match.empty:
        cities = ", ".join(sorted(state_locations["city"].unique()))
        return (
            None,
            None,
            None,
            f"Unknown city '{city}' for state '{state}'. Available cities in {state}: {cities}",
        )

    row = city_match.iloc[0]
    return float(row["latitude"]), float(row["longitude"]), str(row["city"]), None


def haversine_km(lat1, lon1, lat2, lon2):
    earth_radius_km = 6371.0088
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * earth_radius_km * np.arcsin(np.sqrt(a))
