
import pandas as pd
import numpy as np
import ast
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
from sklearn.model_selection import train_test_split

# Load dataset
file_path = "dataset/games_march2025_cleaned.csv"

print("Loading dataset...")

df = pd.read_csv(file_path, low_memory=False)

print("\nDataset loaded successfully!")

# Dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# First five records
print("\nFirst 5 Records:")
print(df.head())

# Dataset information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum().sort_values(ascending=False))

# Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())



# ==========================================
# STEP 2: DETAILED DATA EXPLORATION
# ==========================================

print("\n========== FEATURE EXPLORATION ==========")

# 1. Inspect genres
print("\nSample Genres:")
print(df['genres'].head(10).to_string(index=False))

# 2. Inspect categories
print("\nSample Categories:")
print(df['categories'].head(10).to_string(index=False))

# 3. Inspect review counts
print("\nReview Statistics:")
print(df[['positive', 'negative']].describe())

# 4. Check games with no reviews
total_reviews = df['positive'] + df['negative']

print("\nGames with zero reviews:")
print((total_reviews == 0).sum())

# 5. Check release dates
print("\nRelease Date Range:")
print(df['release_date'].min())
print(df['release_date'].max())

# 6. Platform distribution
print("\nPlatform Support:")
print("Windows:", df['windows'].sum())
print("Mac:", df['mac'].sum())
print("Linux:", df['linux'].sum())

# 7. Preview review category distribution
# Project-defined thresholds:
# Positive: >= 70%
# Mixed: 40% to <70%
# Negative: <40%

valid_reviews = total_reviews > 0

positive_percentage = (
    df.loc[valid_reviews, 'positive'] /
    total_reviews[valid_reviews]
) * 100

review_category = pd.cut(
    positive_percentage,
    bins=[-1, 40, 70, 100],
    labels=['Negative', 'Mixed', 'Positive']
)

print("\nProposed Review Category Distribution:")
print(review_category.value_counts())



# ==========================================
# STEP 3: DATA CLEANING
# ==========================================

print("\n========== DATA CLEANING ==========")

# Work on a copy
data = df.copy()

# Remove games with zero reviews
data['total_reviews'] = data['positive'] + data['negative']

data = data[data['total_reviews'] > 0].copy()

# Convert release date to datetime
data['release_date'] = pd.to_datetime(
    data['release_date'],
    errors='coerce'
)

# Extract release year
data['release_year'] = data['release_date'].dt.year

# Remove records with invalid release dates
data = data.dropna(subset=['release_date'])

# Check genre/category data types
print("Genre data type:", type(data['genres'].iloc[0]))
print("Category data type:", type(data['categories'].iloc[0]))

# Safely convert string representations of lists into lists
def parse_list(value):
    if isinstance(value, list):
        return value
    try:
        result = ast.literal_eval(value)
        return result if isinstance(result, list) else []
    except (ValueError, SyntaxError, TypeError):
        return []

data['genres'] = data['genres'].apply(parse_list)
data['categories'] = data['categories'].apply(parse_list)

# Extract multiplayer information
data['multiplayer'] = data['categories'].apply(
    lambda categories: int('Multi-player' in categories)
)

# Calculate positive review percentage
data['positive_percentage'] = (
    data['positive'] / data['total_reviews']
) * 100

# Create target labels
conditions = [
    data['positive_percentage'] >= 70,
    data['positive_percentage'] >= 40
]

choices = ['Positive', 'Mixed']

data['review_category'] = np.select(
    conditions,
    choices,
    default='Negative'
)

print("\nCleaning completed!")

print("Cleaned dataset shape:", data.shape)

print("\nReview Category Distribution:")
print(data['review_category'].value_counts())

print("\nMissing values after cleaning:")
print(data.isnull().sum().sort_values(ascending=False).head(10))




# # ==========================================
# # STEP 4: EXPLORATORY DATA ANALYSIS
# # ==========================================

# import matplotlib.pyplot as plt
# import seaborn as sns

# sns.set_theme(style="whitegrid")

# # 1. Review Category Distribution
# plt.figure(figsize=(8, 5))

# sns.countplot(
#     data=data,
#     x='review_category',
#     order=['Positive', 'Mixed', 'Negative']
# )

# plt.title("Distribution of Game Review Categories")
# plt.xlabel("Review Category")
# plt.ylabel("Number of Games")
# plt.tight_layout()
# plt.show()


# # 2. Game Price Distribution
# plt.figure(figsize=(8, 5))

# sns.histplot(data=data, x='price', bins=30)

# plt.title("Distribution of Game Prices")
# plt.xlabel("Price")
# plt.ylabel("Number of Games")
# plt.tight_layout()
# plt.show()


# # 3. Platform Support
# platform_counts = {
#     'Windows': data['windows'].sum(),
#     'Mac': data['mac'].sum(),
#     'Linux': data['linux'].sum()
# }

# plt.figure(figsize=(8, 5))

# sns.barplot(
#     x=list(platform_counts.keys()),
#     y=list(platform_counts.values())
# )

# plt.title("Game Distribution Across Platforms")
# plt.xlabel("Platform")
# plt.ylabel("Number of Games")
# plt.tight_layout()
# plt.show()


# # 4. Games Released Per Year
# year_counts = data['release_year'].value_counts().sort_index()

# plt.figure(figsize=(12, 5))

# sns.lineplot(
#     x=year_counts.index,
#     y=year_counts.values
# )

# plt.title("Number of Games Released Per Year")
# plt.xlabel("Release Year")
# plt.ylabel("Number of Games")
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()


# # 5. Price vs Review Category
# plt.figure(figsize=(9, 5))

# sns.boxplot(
#     data=data,
#     x='review_category',
#     y='price',
#     showfliers=False
# )

# plt.title("Game Price vs Review Category")
# plt.xlabel("Review Category")
# plt.ylabel("Price")
# plt.tight_layout()
# plt.show()


# # 2B. Log Distribution of Game Prices

# plt.figure(figsize=(8, 5))

# sns.histplot(
#     np.log1p(data['price']),
#     bins=30
# )

# plt.title("Log Distribution of Game Prices")
# plt.xlabel("Log(1 + Price)")
# plt.ylabel("Number of Games")

# plt.tight_layout()
# plt.show()


# ==========================================
# STEP 5: FEATURE ENGINEERING & ENCODING
# ==========================================

print("\n========== FEATURE ENGINEERING ==========")

# Extract release timing
data['release_month'] = data['release_date'].dt.month
data['release_quarter'] = data['release_date'].dt.quarter

# Transform price to reduce skewness
data['log_price'] = np.log1p(data['price'])

# Encode genres using MultiLabelBinarizer
mlb = MultiLabelBinarizer()

genre_encoded = mlb.fit_transform(data['genres'])

genre_df = pd.DataFrame(
    genre_encoded,
    columns=['genre_' + str(g) for g in mlb.classes_],
    index=data.index
)

# Create feature dataset
X = pd.concat([
    data[['log_price', 'release_year',
          'release_month', 'release_quarter',
          'windows', 'mac', 'linux', 'multiplayer']],
    genre_df
], axis=1)

# Convert only boolean columns to integers
bool_columns = ['windows', 'mac', 'linux']

X[bool_columns] = X[bool_columns].astype(int)

# Preserve decimal values in log_price

# Encode target labels
le = LabelEncoder()

y = le.fit_transform(data['review_category'])

print("\nEncoded Features:")
print(X.head())

print("\nTarget Label Mapping:")
for label, number in zip(le.classes_, le.transform(le.classes_)):
    print(label, "=", number)

print("\nFeature Matrix Shape:", X.shape)
print("Target Shape:", y.shape)

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])

print("\nFeature engineering completed!")



# ==========================================
# STEP 6: MACHINE LEARNING MODEL TRAINING
# ==========================================

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("\n========== MODEL TRAINING ==========")

# Define three ML models

models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=15,
        min_samples_leaf=5,
        class_weight='balanced',
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        max_depth=20,
        min_samples_leaf=3,
        class_weight='balanced_subsample',
        random_state=42,
        n_jobs=-1
    ),

    "KNN": Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsClassifier(
            n_neighbors=7,
            weights='distance',
            n_jobs=-1
        ))
    ])
}

# Store evaluation results
results = []

trained_models = {}

# Train and evaluate each model
for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    # Predict test results
    y_pred = model.predict(X_test)

    # Calculate performance metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, average='macro', zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, average='macro', zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, average='macro', zero_division=0
    )

    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1 Score': f1
    })

    trained_models[name] = model

    print(f"\n{name} Results:")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2],
        target_names=['Mixed', 'Negative', 'Positive'],
        zero_division=0
    ))

print("\n========== MODEL TRAINING COMPLETED ==========")

# Model comparison table
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON:")
print(results_df.to_string(index=False))



# ==========================================
# STEP 7: CONFUSION MATRIX
# ==========================================

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

class_names = ['Mixed', 'Negative', 'Positive']

for name, model in trained_models.items():

    y_pred = model.predict(X_test)

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1, 2]
    )

    print(f"\n{name} Confusion Matrix:")
    print(cm)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    disp.plot(cmap='Blues', values_format='d')

    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()
    plt.show()


# ==========================================
# MODEL COMPARISON GRAPH
# ==========================================

results_df.set_index('Model')[
    ['Accuracy', 'Precision', 'Recall', 'F1 Score']
].plot(
    kind='bar',
    figsize=(11, 6)
)

plt.title("Comparison of Machine Learning Algorithms")
plt.ylabel("Performance Score")
plt.xlabel("ML Algorithms")
plt.xticks(rotation=0)
plt.ylim(0, 1)
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()



# ==========================================
# STEP 8: GAME REVIEW PREDICTION SYSTEM
# ==========================================

print("\n======================================")
print("       GAME REVIEW PREDICTOR")
print("======================================")

# Select our best balanced model
best_model = trained_models["Random Forest"]

# Function to take game details
def predict_game_review():

    print("\nEnter the Game Details")
    print("----------------------------")

    # Price
    price = float(input("Enter game price: "))

    if price < 0:
        raise ValueError("Price cannot be negative.")

    # Genre selection
    print("\nAvailable Genres:")
    print(", ".join(mlb.classes_))

    selected_genres = input(
        "\nEnter genres separated by commas: "
    )

    selected_genres = [
        genre.strip()
        for genre in selected_genres.split(",")
        if genre.strip()
    ]

    unknown_genres = set(selected_genres) - set(mlb.classes_)

    if unknown_genres:
        raise ValueError(
            f"Unknown genres: {unknown_genres}"
        )

    # Platform support
    windows = int(input("\nWindows support? (1=Yes, 0=No): "))
    mac = int(input("Mac support? (1=Yes, 0=No): "))
    linux = int(input("Linux support? (1=Yes, 0=No): "))

    # Multiplayer
    multiplayer = int(
        input("Multiplayer available? (1=Yes, 0=No): ")
    )

    for value in [windows, mac, linux, multiplayer]:
        if value not in [0, 1]:
            raise ValueError("Enter only 1 or 0 for Yes/No.")

    # Release timing
    year = int(input("\nEnter release year (1997-2025): "))
    month = int(input("Enter release month (1-12): "))

    if not 1997 <= year <= 2025:
        raise ValueError("Enter a year between 1997 and 2025.")

    if not 1 <= month <= 12:
        raise ValueError("Month must be between 1 and 12.")

    quarter = (month - 1) // 3 + 1

    # Create feature dictionary
    game_features = {
        'log_price': np.log1p(price),
        'release_year': year,
        'release_month': month,
        'release_quarter': quarter,
        'windows': windows,
        'mac': mac,
        'linux': linux,
        'multiplayer': multiplayer
    }

    # Add encoded genre features
    for genre in mlb.classes_:
        game_features['genre_' + str(genre)] = int(
            genre in selected_genres
        )

    # Convert into DataFrame
    game_df = pd.DataFrame(
        [game_features],
        columns=X.columns
    )

    # Predict using Random Forest
    prediction = best_model.predict(game_df)

    predicted_category = le.inverse_transform(
        prediction
    )[0]

    # Display result
    print("\n======================================")
    print("          PREDICTION RESULT")
    print("======================================")

    print("Predicted Review Category:", predicted_category)

    print("======================================")

    print("\nPrediction completed successfully!")


# Run prediction system
predict_game_review()

# Save the trained model and preprocessing objects

model_bundle = {
    "model": trained_models["Random Forest"],
    "genre_encoder": mlb,
    "label_encoder": le,
    "feature_columns": list(X.columns)
}

joblib.dump(model_bundle, "random_forest_bundle.joblib")

print("\nRandom Forest model saved successfully!")