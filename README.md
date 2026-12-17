# 🎮 GameReview Predictor

GameReview Predictor is a machine learning project that predicts whether a video game is likely to receive **Positive**, **Mixed**, or **Negative** player reviews using structured game metadata.

The project was developed as an **Introduction to AI laboratory project**. It includes a data-preparation and model-training pipeline, a saved Random Forest model, a Streamlit prediction interface, and an optional experiment that searches metadata combinations predicted as Negative.

> **Important:** The model uses game metadata, not the actual text of player reviews. Its predictions are estimates and do not guarantee how players will rate a game.

## Features

- Predict a review category from a Steam Store URL using the Steam Store API.
- Make a prediction manually by entering a game's price, release date, genres, platform support, and multiplayer availability.
- View the model's predicted category probabilities.
- Display an uncertainty notice when the two highest category probabilities are close.
- Train and compare Decision Tree, Random Forest, and K-Nearest Neighbors (KNN) classifiers.
- Explore synthetic game-metadata combinations that the saved model predicts as Negative.

## Tech Stack

- **Language:** Python
- **Machine Learning:** scikit-learn (Decision Tree, Random Forest, KNN)
- **Data Processing:** pandas, NumPy
- **Encoding:** MultiLabelBinarizer, LabelEncoder
- **Model Persistence:** joblib
- **Application:** Streamlit
- **External Data:** Steam Store API
- **Visualization:** Matplotlib, Seaborn

## Dataset

The project uses the **Steam Games Dataset 2025** from Kaggle:

[Steam Games Dataset 2025 – Kaggle](https://www.kaggle.com/datasets/artermiloff/steam-games-dataset)

The cleaned CSV used by the training script is expected at:

```text
dataset/games_march2025_cleaned.csv
```

The dataset folder is excluded from this Git repository because the source CSV is large. You only need the dataset locally if you want to rerun the training pipeline. The saved model bundle is included in the repository, so the Streamlit application can use the existing model without downloading the training dataset.

### Data preparation

The training script performs the following steps:

1. Loads and inspects the CSV data.
2. Removes games with no positive or negative reviews.
3. Parses release dates and removes records with invalid dates.
4. Converts genre and category list values into Python lists.
5. Derives a multiplayer indicator from the game categories.
6. Calculates the positive-review percentage and creates the project labels below.

### Project review-category definitions

These thresholds are **defined for this project**; they are not presented as official Steam review labels.

| Category | Positive review percentage |
|---|---:|
| Positive | ≥ 70% |
| Mixed | ≥ 40% and < 70% |
| Negative | < 40% |

The positive-review percentage is calculated as:

```text
positive / (positive + negative) × 100
```

After cleaning, the dataset contained **72,563 games**:

| Category | Games | Share |
|---|---:|---:|
| Positive | 49,156 | 67.74% |
| Mixed | 17,204 | 23.71% |
| Negative | 6,203 | 8.55% |

## Feature Engineering

The model uses **41 features**: eight general metadata features and 33 genre indicator features.

| Feature group | Features |
|---|---|
| Price | `log_price` using `log1p(price)` |
| Release timing | `release_year`, `release_month`, `release_quarter` |
| Platform support | `windows`, `mac`, `linux` |
| Game category | `multiplayer` |
| Genres | 33 binary genre indicators created using `MultiLabelBinarizer` |

The target labels are encoded using `LabelEncoder`. The data is split into training and testing sets using an 80/20 stratified split with `random_state=42`.

## Model Training and Results

Three classifiers were trained and evaluated:

- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)

The reported test-set results are:

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Decision Tree | 44.17% | 0.4016 | 0.4251 | 0.3697 |
| Random Forest | 56.25% | 0.4236 | 0.4426 | 0.4249 |
| KNN | 62.48% | 0.3978 | 0.3760 | 0.3757 |

KNN achieved the highest overall accuracy. **Random Forest was selected for the application** because it achieved the strongest macro precision, macro recall, and macro F1 among the three tested models. Macro metrics give each class equal weight, which is useful when the class distribution is imbalanced.

The selected model and its preprocessing objects are saved in:

```text
random_forest_bundle.joblib
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/SuvoH05/HitScore.git
cd HitScore
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt instead:

```bat
.venv\Scripts\activate.bat
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Streamlit application

Make sure `random_forest_bundle.joblib` is present in the project root, then run:

```bash
streamlit run app.py
```

Streamlit will display a local URL in the terminal. Open that URL in your browser.

## Using the Application

The application contains two tabs:

### Steam URL Prediction

1. Open the **Steam URL Prediction** tab.
2. Paste a Steam Store game URL.
3. Select **Predict Game Review**.
4. View the game information, predicted category, and category probabilities.

The application retrieves game information through the Steam Store API. The API request is configured with `cc=us`, so the returned price is interpreted in USD. Games with missing or invalid release dates, non-game store pages, or release dates after **10 March 2025** are rejected by the prediction code.

### Manual Prediction

1. Open the **Manual Prediction** tab.
2. Enter the game price in USD and select its release date.
3. Choose one or more genres.
4. Select supported platforms and multiplayer availability.
5. Select **Predict Game Review** to view the result and probabilities.

The manual interface uses the same model features as the Steam URL flow.

## Project Structure

```text
HitScore/
│
├── app.py                         # Streamlit user interface
├── main.py                        # Data preparation, training and evaluation
├── predictor.py                   # Loads model and handles Steam URL predictions
├── test_steam.py                  # Example Steam URL prediction test
├── find_negative.py               # Optional Negative-prediction search experiment
├── negative_predictions.csv       # Saved output from the search experiment
├── random_forest_bundle.joblib    # Trained model and encoders
├── requirements.txt               # Python dependencies
├── .gitignore
└── dataset/                       # Local training data; not tracked by Git
    └── games_march2025_cleaned.csv
```

## Retraining the Models

To retrain the models, first download the dataset from Kaggle and place the cleaned CSV at `dataset/games_march2025_cleaned.csv`. Then run:

```bash
python main.py
```

The script performs data inspection, cleaning, feature engineering, model training, evaluation, and comparison visualizations. It also runs a command-line prediction prompt. Complete that prompt to allow the script to reach the final step that saves or overwrites `random_forest_bundle.joblib`.

The Streamlit app uses the saved bundle. Retraining is not required just to run the existing application.

## Optional Experiment: Negative Prediction Search

`find_negative.py` is an experimental script that explores combinations of game metadata and records combinations for which the model predicts the **Negative** class. It uses the saved model bundle and writes results to `negative_predictions.csv`.

In the current 30,000-candidate sampled run, **1,402 candidates** were predicted as Negative. These are synthetic metadata combinations, not verified real Steam games. The count depends on the sampling settings and should not be interpreted as the percentage of real games that receive Negative reviews.

## Limitations

- The model uses structured metadata rather than review text, gameplay information, or detailed player feedback.
- The review-category thresholds are project-defined.
- The dataset's class distribution is imbalanced, with fewer Negative examples than Positive examples.
- The reported results are test-set metrics from this particular dataset and split; performance may differ on newer or different games.
- The prediction code is limited to games released on or before **10 March 2025**, matching the dataset cutoff used by the project.
- Predicted probabilities are model outputs and should not be treated as calibrated guarantees of actual player sentiment.

---

**Developed as an Introduction to AI laboratory project.**
