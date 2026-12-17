
import re
import requests
import joblib
import pandas as pd
import numpy as np
import ast

# Load saved model bundle
bundle = joblib.load("random_forest_bundle.joblib")

model = bundle["model"]
mlb = bundle["genre_encoder"]
le = bundle["label_encoder"]
feature_columns = bundle["feature_columns"]


def extract_app_id(url):
    """Extract Steam App ID from a Steam store URL."""

    match = re.search(
        r"store\.steampowered\.com/app/(\d+)",
        url
    )

    if not match:
        raise ValueError("Invalid Steam game URL.")

    return match.group(1)


def fetch_steam_game(url):
    """Fetch game information from Steam's Store API."""

    app_id = extract_app_id(url)

    api_url = (
        f"https://store.steampowered.com/api/appdetails/"
        f"?appids={app_id}&cc=us&l=english"
    )

    response = requests.get(api_url, timeout=20)
    response.raise_for_status()

    result = response.json()

    if not result.get(app_id, {}).get("success"):
        raise ValueError("Could not retrieve game information from Steam.")

    game = result[app_id]["data"]

    if game.get("type") != "game":
        raise ValueError("This Steam URL does not point to a game.")

    return game


def prepare_features(game):
    """Convert Steam game information into model features."""

    price = 0.0

    if game.get("is_free"):
        price = 0.0
    elif game.get("price_overview"):
        price = game["price_overview"]["final"] / 100

    release_date = pd.to_datetime(
        game.get("release_date", {}).get("date"),
        errors="coerce"
    )

    if pd.isna(release_date):
        raise ValueError("Steam did not provide a valid release date.")

    # Our training dataset ends on 10 March 2025
    if release_date > pd.Timestamp("2025-03-10"):
        raise ValueError(
            "This game's release date is after the training dataset cutoff."
        )

    genres = [
        item["description"]
        for item in game.get("genres", [])
    ]

    categories = [
        item["description"]
        for item in game.get("categories", [])
    ]

    genre_values = mlb.transform([genres])[0]

    features = {
        "log_price": np.log1p(price),
        "release_year": release_date.year,
        "release_month": release_date.month,
        "release_quarter": release_date.quarter,
        "windows": int(game.get("platforms", {}).get("windows", False)),
        "mac": int(game.get("platforms", {}).get("mac", False)),
        "linux": int(game.get("platforms", {}).get("linux", False)),
        "multiplayer": int("Multi-player" in categories)
    }

    for genre, value in zip(mlb.classes_, genre_values):
        features["genre_" + str(genre)] = int(value)

    X_new = pd.DataFrame([features])
    X_new = X_new.reindex(columns=feature_columns, fill_value=0)

    return X_new


def predict_steam_url(url):
    """Predict review category from a Steam URL."""

    game = fetch_steam_game(url)
    features = prepare_features(game)

    prediction = model.predict(features)
    category = le.inverse_transform(prediction)[0]

    probabilities = model.predict_proba(features)[0]

    class_probabilities = {
    label: round(float(prob) * 100, 2)
    for label, prob in zip(le.classes_, probabilities)
    }

    return {
        "name": game.get("name", "Unknown Game"),
        "image": game.get("header_image"),
        "category": category,
        "probabilities": class_probabilities
    }