
import pandas as pd
import numpy as np
import joblib
import random

from itertools import combinations

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

bundle = joblib.load("random_forest_bundle.joblib")

model = bundle["model"]
mlb = bundle["genre_encoder"]
le = bundle["label_encoder"]
feature_columns = bundle["feature_columns"]

print("\n========== NEGATIVE PREDICTION SEARCH ==========")

# ==========================================
# SEARCH CONFIGURATION
# ==========================================

N_CANDIDATES = 30000
BATCH_SIZE = 2000

rng = random.Random(42)

prices = [0, 4.99, 9.99, 19.99, 29.99, 49.99]
years = [2005, 2010, 2015, 2018, 2020, 2022, 2024]
months = [1, 3, 6, 9, 12]

platforms = [
    (1, 0, 0),
    (1, 1, 0),
    (1, 1, 1),
    (1, 0, 1)
]

# Generate single and pair genre combinations
genres_available = list(mlb.classes_)

genre_combinations = []

for size in [1, 2]:
    genre_combinations.extend(
        combinations(genres_available, size)
    )

print("Available genre combinations:", len(genre_combinations))
print("Candidates to test:", N_CANDIDATES)

# ==========================================
# GENERATE RANDOM CANDIDATES
# ==========================================

candidates = []

for _ in range(N_CANDIDATES):

    price = rng.choice(prices)
    year = rng.choice(years)
    month = rng.choice(months)

    windows, mac, linux = rng.choice(platforms)

    genre_combo = list(rng.choice(genre_combinations))

    candidates.append({
        "price": price,
        "year": year,
        "month": month,
        "genres": genre_combo,
        "windows": windows,
        "mac": mac,
        "linux": linux,
        "multiplayer": 0
    })

print("\nCandidate generation completed!")

# ==========================================
# BATCH PREDICTION
# ==========================================

negative_results = []

negative_index = list(le.classes_).index("Negative")

total_batches = (
    N_CANDIDATES + BATCH_SIZE - 1
) // BATCH_SIZE

for batch_number, start in enumerate(
    range(0, N_CANDIDATES, BATCH_SIZE), start=1
):

    batch = candidates[start:start + BATCH_SIZE]

    # Extract genre combinations
    genre_lists = [
        candidate["genres"]
        for candidate in batch
    ]

    genre_matrix = mlb.transform(genre_lists)

    # Create base features
    base_features = pd.DataFrame({
        "log_price": [
            np.log1p(c["price"]) for c in batch
        ],
        "release_year": [
            c["year"] for c in batch
        ],
        "release_month": [
            c["month"] for c in batch
        ],
        "release_quarter": [
            (c["month"] - 1) // 3 + 1 for c in batch
        ],
        "windows": [c["windows"] for c in batch],
        "mac": [c["mac"] for c in batch],
        "linux": [c["linux"] for c in batch],
        "multiplayer": [c["multiplayer"] for c in batch]
    })

    # Encode genre features
    genre_features = pd.DataFrame(
        genre_matrix,
        columns=[
            "genre_" + str(g) for g in mlb.classes_
        ]
    )

    X_batch = pd.concat(
        [base_features, genre_features],
        axis=1
    )

    # Match the exact training feature order
    X_batch = X_batch.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Predict probabilities for the whole batch
    probabilities = model.predict_proba(X_batch)

    predicted_indices = np.argmax(
        probabilities, axis=1
    )

    negative_mask = (
        predicted_indices == negative_index
    )

    # Store Negative predictions
    for i in np.where(negative_mask)[0]:

        candidate = batch[i].copy()

        candidate["genres"] = ", ".join(
            candidate["genres"]
        )

        candidate["negative_probability"] = round(
            probabilities[i, negative_index] * 100,
            2
        )

        negative_results.append(candidate)

    print(
        f"Processed batch {batch_number}/{total_batches}"
        f" | Negative found: {len(negative_results)}",
        flush=True
    )

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n========== SEARCH COMPLETED ==========")

negative_results.sort(
    key=lambda x: x["negative_probability"],
    reverse=True
)

if negative_results:

    results_df = pd.DataFrame(negative_results)

    print("\nTOP 10 NEGATIVE PREDICTIONS:\n")

    print(
        results_df.head(10).to_string(index=False)
    )

    results_df.to_csv(
        "negative_predictions.csv",
        index=False
    )

    print("\nSaved results to negative_predictions.csv")

else:

    print("No Negative predictions found.")

print("\nTotal Negative combinations:", len(negative_results))
