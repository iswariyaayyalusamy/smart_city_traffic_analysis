
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =====================================
# 1. LOAD CLEANED DATASET
# =====================================

df = pd.read_csv(
    "data/processed/cleaned_traffic_data.csv"
)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# Check target column
target = "congestion_level"

if target not in df.columns:
    raise ValueError(
        "congestion_level column not found in dataset."
    )

# Remove rows where target is missing
df = df.dropna(subset=[target])

print("\nCongestion Level Distribution:")
print(df[target].value_counts())

# =====================================
# 2. SELECT FEATURES
# =====================================

# Exclude columns that could cause data leakage
# congestion_score is excluded because it may
# directly determine the congestion_level.

exclude_columns = [
    "congestion_level",
    "congestion_score",
    "record_id",
    "timestamp",
    "traffic_date",
    "latitude",
    "longitude",
    "accident_reported"
]

features = [
    col for col in df.columns
    if col not in exclude_columns
]

X = df[features]
y = df[target]

# Remove columns that contain no useful values
X = X.dropna(axis=1, how="all")

# Identify numeric and categorical columns
numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumeric features:", numeric_features)
print("Categorical features:", categorical_features)

# =====================================
# 3. PREPROCESSING
# =====================================

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ]
)

# =====================================
# 4. TRAIN-TEST SPLIT
# =====================================

# Use chronological splitting when timestamps are available.
# This helps test the model on later observations.

if "timestamp" in df.columns:
    dates = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )

    valid = dates.notna()

    X = X.loc[valid]
    y = y.loc[valid]
    dates = dates.loc[valid]

    order = dates.sort_values().index

    X = X.loc[order]
    y = y.loc[order]

    split_index = int(len(X) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

else:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

if y_train.nunique() < 2:
    raise ValueError(
        "Training data must contain at least two congestion classes."
    )

# =====================================
# 5. RANDOM FOREST MODEL
# =====================================

random_forest = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", random_forest)
])

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("Model training completed!")

# =====================================
# 6. MODEL PREDICTION
# =====================================

y_pred = model.predict(X_test)

# =====================================
# 7. MODEL EVALUATION
# =====================================

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))
# Create output folders before saving files
Path("models").mkdir(parents=True, exist_ok=True)

Path("outputs/models").mkdir(
    parents=True,
    exist_ok=True
)

# Confusion Matrix
labels = model.named_steps[
    "classifier"
].classes_

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(cmap="Blues", xticks_rotation=45)
plt.title("Traffic Congestion Prediction - Confusion Matrix")
plt.tight_layout()
plt.savefig(
    "outputs/models/confusion_matrix.png"
)
plt.show()

# =====================================
# 8. SAVE MODEL AND RESULTS
# =====================================

Path("models").mkdir(exist_ok=True)
Path("outputs/models").mkdir(parents=True, exist_ok=True)

joblib.dump(
    model,
    "models/congestion_prediction_model.pkl"
)

# Save predictions
results = pd.DataFrame({
    "Actual_Congestion": y_test.values,
    "Predicted_Congestion": y_pred
})

results.to_csv(
    "outputs/models/congestion_predictions.csv",
    index=False
)

# Save accuracy
with open(
    "outputs/models/model_accuracy.txt",
    "w"
) as file:
    file.write(
        f"Model Accuracy: {accuracy * 100:.2f}%\n"
    )
    file.write(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

print("\nModel saved successfully!")
print("Predictions saved successfully!")
print("Machine Learning completed!")
