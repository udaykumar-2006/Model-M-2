# Crop Seller Recommendation System

FastAPI application that recommends crop farmers from the provided CSV dataset. It uses a two-stage recommendation flow:

1. Filter farmers by `crop_type` and retrieve geographically nearby farmers with `sklearn.neighbors.NearestNeighbors`.
2. Rank candidates with a weighted score using distance, rating, price, order count, and availability.

No supervised model is used because the dataset has no user history or target label.

## Project Structure

```text
crop_seller_recommendation/
├── data/
│   └── india_crop_seller_dataset.csv
├── models/
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── location_utils.py
│   ├── main.py
│   ├── ranking.py
│   └── recommender.py
├── requirements.txt
└── sample_run.py
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run The API

```bash
uvicorn src.main:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for Swagger UI.

## Example API Request

```bash
curl "http://127.0.0.1:8000/recommend?crop_type=Potato&state=Telangana&city=Karimnagar&top_k=5"
```

## Sample Script

```bash
python sample_run.py
```

The sample uses:

```text
crop_type = Potato
state = Telangana
city = Karimnagar
top_k = 5
```

## Default Weights

```text
distance = 0.40
rating = 0.30
price = 0.15
orders = 0.10
availability = 0.05
```

The weights sum to `1.0`, and every score is normalized so higher is better.

Returned recommendations include `Farmer_id` and `Farmer_name` from the CSV.
