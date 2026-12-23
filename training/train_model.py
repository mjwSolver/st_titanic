"""Train a RandomForestClassifier on the Kaggle Titanic dataset.

Reads ``training/train.csv``, preprocesses the target and selected features,
evaluates with a stratified train/test split, and saves the trained model
bundle to ``app/models/titanic.joblib``.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
TARGET = "Survived"


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_path = repo_root / "training" / "train.csv"
    model_path = repo_root / "app" / "models" / "titanic.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Fit imputation values on the training split only to avoid leakage
    age_median = float(X_train["Age"].median())
    embarked_mode = str(X_train["Embarked"].mode()[0])
    fare_median = float(X_train["Fare"].median())

    for split in (X_train, X_test):
        split["Age"] = split["Age"].fillna(age_median)
        split["Embarked"] = split["Embarked"].fillna(embarked_mode)
        split["Fare"] = split["Fare"].fillna(fare_median)

    X_train_enc = pd.get_dummies(X_train, columns=["Sex", "Embarked"], drop_first=True)
    X_test_enc = pd.get_dummies(X_test, columns=["Sex", "Embarked"], drop_first=True)
    X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train_enc, y_train)

    y_pred = model.predict(X_test_enc)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    print(f"Accuracy: {acc:.4f}")
    print("Confusion Matrix (rows=actual [0,1], cols=pred [0,1]):")
    print(cm)

    artifact = {
        "model": model,
        "feature_columns": X_train_enc.columns.tolist(),
        "age_median": age_median,
        "embarked_mode": embarked_mode,
        "fare_median": fare_median,
        "accuracy": float(acc),
        "confusion_matrix": cm.tolist(),
    }
    joblib.dump(artifact, model_path)
    print(f"Saved model artifact to {model_path.relative_to(repo_root)}")


if __name__ == "__main__":
    main()
