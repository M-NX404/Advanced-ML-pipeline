"""
Mainakwork.py

Advanced ML pipeline that:

- Loads data.csv automatically
- Detects target column (last column)
- Handles missing values
- Scales features
- Trains 3 ML models:
    - Logistic Regression
    - Random Forest
    - SVM (RBF)
- Evaluates all models
- Selects best model based on F1-score
- Saves best model as best_model.joblib

Run it simply:
    python Mainakwork.py
"""

import pandas as pd
import numpy as np
import joblib
import os
import sys

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, f1_score, classification_report


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------
def load_data(csv_path="data.csv"):
    if not os.path.exists(csv_path):
        print(f"[ERROR] data.csv not found in folder.")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    print(f"[INFO] Loaded dataset with shape: {df.shape}")

    # Last column = target
    target_column = df.columns[-1]
    print(f"[INFO] Target column detected: {target_column}")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Use only numeric columns
    X = X.select_dtypes(include=[np.number])
    if X.empty:
        print("[ERROR] No numeric columns found for training.")
        sys.exit(1)

    print(f"[INFO] Features: {list(X.columns)}")
    return X, y


# ---------------------------------------------------------
# BUILD MODELS
# ---------------------------------------------------------
def build_models():
    models = {}

    # Logistic Regression Pipeline
    models["logistic_regression"] = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=500, n_jobs=-1)),
        ]
    )

    # Random Forest Pipeline
    models["random_forest"] = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=200, random_state=42, n_jobs=-1)),
        ]
    )

    # SVM Pipeline
    models["svm_rbf"] = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", gamma="scale")),
        ]
    )

    return models


# ---------------------------------------------------------
# TRAIN + EVALUATE MODELS
# ---------------------------------------------------------
def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    print(f"\n[TRAINING] {name}")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"[RESULT] {name} - Accuracy: {acc:.4f} | F1-score: {f1:.4f}")
    print(classification_report(y_test, y_pred))

    return acc, f1, model


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def main():
    print("\n=== ADVANCED ML PIPELINE (NO ARGUMENTS NEEDED) ===")

    # LOAD
    X, y = load_data()

    # SPLIT
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # MODELS
    models = build_models()
    best_f1 = -1
    best_model_name = None
    best_model = None

    # TRAIN + EVAL
    for name, model in models.items():
        acc, f1, trained_model = evaluate_model(
            name, model, X_train, X_test, y_train, y_test)

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = trained_model

    # SAVE BEST MODEL
    os.makedirs("models", exist_ok=True)
    save_path = f"models/best_model.joblib"
    joblib.dump(best_model, save_path)

    print(f"\n[BEST MODEL] {best_model_name} with F1-score: {best_f1:.4f}")
    print(f"[SAVED] Best model saved to: {save_path}")


if __name__ == "__main__":
    main()
