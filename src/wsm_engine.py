import pandas as pd

# Baseline Student Personas (weights sum to 1.0)
PRESET_PERSONAS = {
    "Last-Minute Crammer": {
        "description": "Exam is imminent; prioritizes high-frequency topics that take minimal time.",
        "weights": {
            "exam_frequency_norm": 0.45,
            "time_inv_norm": 0.35,
            "difficulty_inv_norm": 0.10,
            "difficulty_norm": 0.00,
            "rating_norm": 0.10
        }
    },
    "Top-Rank Aspirant": {
        "description": "Aims for maximum marks; prioritizes challenging, high-yield problems and top-rated materials.",
        "weights": {
            "exam_frequency_norm": 0.30,
            "time_inv_norm": 0.00,
            "difficulty_inv_norm": 0.00,
            "difficulty_norm": 0.40,
            "rating_norm": 0.30
        }
    },
    "Concept Builder (Beginner)": {
        "description": "Starting from scratch; favors approachable difficulty and clear, well-rated resources.",
        "weights": {
            "exam_frequency_norm": 0.15,
            "time_inv_norm": 0.15,
            "difficulty_inv_norm": 0.40,
            "difficulty_norm": 0.00,
            "rating_norm": 0.30
        }
    },
    "Quick Revision": {
        "description": "Already studied once; wants ultra-fast recap sheets and high-frequency summaries.",
        "weights": {
            "exam_frequency_norm": 0.35,
            "time_inv_norm": 0.45,
            "difficulty_inv_norm": 0.05,
            "difficulty_norm": 0.00,
            "rating_norm": 0.15
        }
    }
}

def normalize_weights(weights: dict) -> dict:
    """Ensures all weights are non-negative and sum strictly to 1.0."""
    cleaned = {k: max(0.0, float(v)) for k, v in weights.items()}
    total = sum(cleaned.values())
    if total <= 0:
        return {k: 1.0 / len(cleaned) for k in cleaned}
    return {k: round(v / total, 4) for k, v in cleaned.items()}

def recommend_resources(df: pd.DataFrame, weights: dict, subject: str = "All", max_time: int = 180, top_k: int = 5) -> pd.DataFrame:
    """Filters the dataset and ranks resources using a Weighted Sum Model (0-100 scale)."""
    w = normalize_weights(weights)
    filtered = df.copy()

    if subject and subject != "All":
        filtered = filtered[filtered["subject"] == subject]

    if max_time:
        filtered = filtered[filtered["est_time_clean"] <= max_time]

    if filtered.empty:
        return filtered

    score = (
        w.get("exam_frequency_norm", 0.0) * filtered["exam_frequency_norm"]
        + w.get("time_inv_norm", 0.0) * filtered["time_inv_norm"]
        + w.get("difficulty_inv_norm", 0.0) * filtered["difficulty_inv_norm"]
        + w.get("difficulty_norm", 0.0) * filtered["difficulty_norm"]
        + w.get("rating_norm", 0.0) * filtered["rating_norm"]
    )

    filtered["match_score"] = (score * 100).round(1)
    ranked = filtered.sort_values(by=["match_score", "exam_frequency"], ascending=False).head(top_k)
    return ranked

if __name__ == "__main__":
    df_test = pd.read_csv("data/study_resources_norm.csv")
    sample_weights = PRESET_PERSONAS["Last-Minute Crammer"]["weights"]
    top5 = recommend_resources(df_test, sample_weights, subject="Operating Systems", top_k=5)
    print("✅ Top-5 Test Recommendations for Last-Minute Crammer (Operating Systems):")
    print(top5[["resource_id", "title", "exam_frequency", "est_time_clean", "match_score"]].to_string(index=False))
