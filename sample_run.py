from src.recommender import CropSellerRecommender


if __name__ == "__main__":
    recommender = CropSellerRecommender()
    recommendations, metrics, message = recommender.recommend_sellers(
        crop_type="Potato",
        state="Telangana",
        city="Karimnagar",
        top_k=5,
    )

    if message:
        print(message)

    print("Top-5 recommendations for Potato in Karimnagar, Telangana")
    for index, seller in enumerate(recommendations, start=1):
        print(
            f"{index}. Farmer {seller['Farmer_name']} ({seller['Farmer_id']}) | "
            f"{seller['city']}, {seller['state']} | "
            f"{seller['distance_km']} km | Rating {seller['rating']} | "
            f"Rs {seller['rate_per_kg']}/kg | Orders {seller['num_orders']} | "
            f"Availability {seller['quantity_available_kg']} kg | Score {seller['recommendation_score']}"
        )
        print(
            "   components: "
            f"distance={seller['distance_component']}, rating={seller['rating_component']}, "
            f"price={seller['price_component']}, orders={seller['orders_component']}, "
            f"availability={seller['availability_component']}"
        )

    print("\nEvaluation")
    for key, value in metrics.items():
        print(f"{key}: {value}")
