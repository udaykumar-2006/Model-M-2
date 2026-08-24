from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
    "Farmer_id",
    "Farmer_name",
    "state",
    "city",
    "latitude",
    "longitude",
    "crop_type",
    "rating",
    "num_orders",
    "rate_per_kg",
    "quantity_available_kg",
]


def _normalize_farmer_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "seller_id": "Farmer_id",
        "Seller_id": "Farmer_id",
        "Seller_ID": "Farmer_id",
        "Farmer ID": "Farmer_id",
        "Farmer_ID": "Farmer_id",
        "farmer_id": "Farmer_id",
        "Farmer Name": "Farmer_name",
        "farmer_name": "Farmer_name",
        "farmer name": "Farmer_name",
    }
    return df.rename(columns={column: rename_map[column] for column in df.columns if column in rename_map})


def load_and_validate_data(csv_path: str | Path) -> tuple[pd.DataFrame, dict]:
    df = _normalize_farmer_columns(pd.read_csv(csv_path))
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    before_count = len(df)
    df = df.copy()

    text_columns = ["Farmer_id", "Farmer_name", "state", "city", "crop_type"]
    for column in text_columns:
        df[column] = df[column].astype("string").str.strip()

    numeric_columns = [
        "latitude",
        "longitude",
        "rating",
        "num_orders",
        "rate_per_kg",
        "quantity_available_kg",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df[df["Farmer_id"] != ""]
    df = df[df["Farmer_name"] != ""]
    df = df[df["state"] != ""]
    df = df[df["city"] != ""]
    df = df[df["crop_type"] != ""]
    df = df[df["latitude"].between(-90, 90)]
    df = df[df["longitude"].between(-180, 180)]
    df = df[df["rating"].between(1, 5)]
    df = df[df["num_orders"] >= 0]
    df = df[df["rate_per_kg"] > 0]
    df = df[df["quantity_available_kg"] > 0]
    df = df.drop_duplicates(subset=["Farmer_id", "crop_type"], keep="first")

    df["num_orders"] = df["num_orders"].round().astype(int)
    df["quantity_available_kg"] = df["quantity_available_kg"].round().astype(int)
    df = df.reset_index(drop=True)

    summary = {
        "rows_loaded": before_count,
        "rows_available": len(df),
        "rows_removed": before_count - len(df),
        "farmer_id_unique": bool(df["Farmer_id"].is_unique),
    }
    return df, summary
