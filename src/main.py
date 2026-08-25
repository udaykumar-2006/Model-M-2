from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.recommender import CropSellerRecommender
from src.ranking import DEFAULT_WEIGHTS


recommender: CropSellerRecommender | None = None


# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     global recommender
#     recommender = CropSellerRecommender()
#     recommender.save_artifacts()
#     yield
#     recommender = None
@asynccontextmanager
async def lifespan(app: FastAPI):
    global recommender
    recommender = CropSellerRecommender()
    yield
    recommender = None


app = FastAPI(
    title="Crop Seller Recommendation System",
    description="FastAPI service using geographic KNN retrieval and weighted seller ranking.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class WeightOverrides(BaseModel):
    distance: float = Field(DEFAULT_WEIGHTS["distance"], ge=0)
    rating: float = Field(DEFAULT_WEIGHTS["rating"], ge=0)
    price: float = Field(DEFAULT_WEIGHTS["price"], ge=0)
    orders: float = Field(DEFAULT_WEIGHTS["orders"], ge=0)
    availability: float = Field(DEFAULT_WEIGHTS["availability"], ge=0)


class RecommendationRequest(BaseModel):
    crop_type: str = Field(..., min_length=1, examples=["Potato"])
    state: str = Field(..., min_length=1, examples=["Telangana"])
    city: str = Field(..., min_length=1, examples=["Karimnagar"])
    top_k: int = Field(5, ge=1, le=50)
    candidate_k: int = Field(20, ge=1, le=500)
    weights: WeightOverrides = Field(default_factory=WeightOverrides)


def get_recommender() -> CropSellerRecommender:
    if recommender is None:
        raise HTTPException(status_code=503, detail="Recommendation engine is still starting.")
    return recommender


def _recommend(payload: RecommendationRequest):
    engine = get_recommender()
    try:
        recommendations, metrics, message = engine.recommend_sellers(
            crop_type=payload.crop_type,
            state=payload.state,
            city=payload.city,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            weights=payload.weights.model_dump(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not recommendations:
        raise HTTPException(status_code=404, detail=message or "No recommendations found.")

    return {
        "query": {
            "crop_type": payload.crop_type,
            "state": payload.state,
            "city": payload.city,
            "top_k": payload.top_k,
            "candidate_k": payload.candidate_k,
        },
        "count_returned": len(recommendations),
        "message": message,
        "weights": payload.weights.model_dump(),
        "recommendations": recommendations,
        "evaluation": metrics,
    }


@app.get("/health")
def health():
    engine = get_recommender()
    return {
        "status": "ok",
        "rows_available": engine.validation_summary["rows_available"],
        "rows_removed": engine.validation_summary["rows_removed"],
    }


@app.get("/crops")
def crops():
    engine = get_recommender()
    return {"crops": sorted(engine.df["crop_type"].unique())}


@app.get("/state")
def locations():
    engine = get_recommender()
    rows = engine.locations[["state", "latitude", "longitude"]].to_dict(orient="records")
    states = sorted(set(row["state"] for row in rows))
    return {"count": len(rows), "locations": states}

@app.get("/city/{state}")
def cities(state: str):
    engine = get_recommender()
    rows = engine.locations[engine.locations["state"] == state][["city"]].to_dict(orient="records")
    cityes=[row["city"] for row in rows]
    return {"count": len(rows), "cities": cityes}

@app.get("/recommend")
def recommend_get(
    crop_type: Annotated[str, Query(min_length=1, examples=["Potato"])],
    state: Annotated[str, Query(min_length=1, examples=["Telangana"])],
    city: Annotated[str, Query(min_length=1, examples=["Karimnagar"])],
    top_k: Annotated[int, Query(ge=1, le=50)] = 5,
    candidate_k: Annotated[int, Query(ge=1, le=500)] = 20,
):
    payload = RecommendationRequest(
        crop_type=crop_type,
        state=state,
        city=city,
        top_k=top_k,
        candidate_k=candidate_k,
    )
    return _recommend(payload)


@app.post("/recommend")
def recommend_post(payload: RecommendationRequest):
    return _recommend(payload)
