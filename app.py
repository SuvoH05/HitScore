
import streamlit as st
import pandas as pd
import numpy as np

from datetime import date
from predictor import (
    predict_steam_url,
    model,
    mlb,
    le,
    feature_columns
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="GameReview Predictor",
    page_icon="🎮",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM HEADER
# --------------------------------------------------

st.title("🎮 GameReview Predictor")

st.write(
    "An ML-powered application that predicts whether a "
    "video game will receive Positive, Mixed, or Negative "
    "player reviews using game metadata."
)

st.caption(
    "Machine Learning | Random Forest | Steam Store API"
)

st.divider()


# --------------------------------------------------
# PREDICTION DISPLAY FUNCTION
# --------------------------------------------------

def display_prediction(name, image, category, probabilities):

    st.success("Prediction completed successfully!")

    col1, col2 = st.columns([1, 2])

    with col1:
        if image:
            st.image(image, use_container_width=True)

    with col2:
        st.subheader(name)

        if category == "Positive":
            st.success("🟢 Predicted Category: Positive")

        elif category == "Mixed":
            st.warning("🟡 Predicted Category: Mixed")

        else:
            st.error("🔴 Predicted Category: Negative")

    st.subheader("Prediction Probabilities")

    for label in ["Positive", "Mixed", "Negative"]:
        probability = probabilities.get(label, 0.0)

        st.write(f"**{label}: {probability:.2f}%**")
        st.progress(probability / 100)

    # Check whether the prediction is uncertain
    sorted_probs = sorted(
        probabilities.values(),
        reverse=True
    )

    difference = sorted_probs[0] - sorted_probs[1]

    if difference < 5:
        st.info(
            f"⚠️ The model is uncertain. "
            f"The top two categories differ by only "
            f"{difference:.2f} percentage points."
        )


# --------------------------------------------------
# MANUAL PREDICTION FUNCTION
# --------------------------------------------------

def predict_manual(price, genres, release_date,
                   windows, mac, linux, multiplayer):

    if price < 0:
        raise ValueError("Price cannot be negative.")

    if release_date > date(2025, 3, 10):
        raise ValueError(
            "Choose a release date on or before 10 March 2025."
        )

    genre_values = mlb.transform([genres])[0]

    features = {
        "log_price": np.log1p(price),
        "release_year": release_date.year,
        "release_month": release_date.month,
        "release_quarter": (release_date.month - 1) // 3 + 1,
        "windows": int(windows),
        "mac": int(mac),
        "linux": int(linux),
        "multiplayer": int(multiplayer)
    }

    for genre, value in zip(mlb.classes_, genre_values):
        features["genre_" + str(genre)] = int(value)

    X_new = pd.DataFrame([features])
    X_new = X_new.reindex(
        columns=feature_columns,
        fill_value=0
    )

    prediction = model.predict(X_new)
    category = le.inverse_transform(prediction)[0]

    probabilities = model.predict_proba(X_new)[0]

    probability_dict = {
        label: float(prob) * 100
        for label, prob in zip(le.classes_, probabilities)
    }

    return category, probability_dict


# --------------------------------------------------
# APPLICATION TABS
# --------------------------------------------------

steam_tab, manual_tab = st.tabs([
    "🔗 Steam URL Prediction",
    "⌨️ Manual Prediction"
])


# ==================================================
# TAB 1: STEAM URL PREDICTION
# ==================================================

with steam_tab:

    st.header("Predict Using a Steam URL")

    st.write(
        "Paste a game's Steam Store URL to retrieve its "
        "metadata and generate a review category prediction."
    )

    steam_url = st.text_input(
        "Steam Game URL",
        placeholder=(
            "https://store.steampowered.com/app/730/"
            "CounterStrike_2/"
        ),
        key="steam_url"
    )

    if st.button(
        "Predict Game Review",
        type="primary",
        key="steam_predict"
    ):

        if not steam_url.strip():
            st.warning("Please enter a Steam URL.")

        else:
            try:
                with st.spinner(
                    "Fetching Steam data and predicting..."
                ):
                    result = predict_steam_url(steam_url)

                display_prediction(
                    result["name"],
                    result["image"],
                    result["category"],
                    result["probabilities"]
                )

            except Exception as error:
                st.error(f"Prediction failed: {error}")


# ==================================================
# TAB 2: MANUAL PREDICTION
# ==================================================

with manual_tab:

    st.header("Predict Using Manual Game Details")

    st.write(
        "Enter the game's details below to generate a prediction."
    )

    col1, col2 = st.columns(2)

    with col1:

        game_name = st.text_input(
            "Game Name",
            placeholder="Enter game name"
        )

        price = st.number_input(
            "Game Price (USD)",
            min_value=0.0,
            value=19.99,
            step=1.0
        )

        release_date = st.date_input(
            "Release Date",
            value=date(2024, 1, 1),
            min_value=date(1997, 1, 1),
            max_value=date(2025, 3, 10)
        )

        genres = st.multiselect(
            "Select Game Genres",
            options=list(mlb.classes_),
            default=[]
        )

    with col2:

        st.write("**Platform Support**")

        windows = st.checkbox("Windows", value=True)
        mac = st.checkbox("Mac", value=False)
        linux = st.checkbox("Linux", value=False)

        multiplayer = st.checkbox(
            "Supports Multiplayer",
            value=False
        )

    if st.button(
        "Predict Game Review",
        type="primary",
        key="manual_predict"
    ):

        try:

            with st.spinner("Generating prediction..."):

                category, probabilities = predict_manual(
                    price,
                    genres,
                    release_date,
                    windows,
                    mac,
                    linux,
                    multiplayer
                )

            display_prediction(
                game_name.strip() or "Manual Game Entry",
                None,
                category,
                probabilities
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Developed as an Introduction to AI laboratory project."
)

st.caption(
    "Note: Predictions are estimates based on historical "
    "game metadata. They do not guarantee actual player reception."
)
