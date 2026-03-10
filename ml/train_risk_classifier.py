from __future__ import annotations

import argparse
import pathlib

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train stampede risk classifier from CSV data.")
    p.add_argument(
        "--csv",
        default="risk_training_data.csv",
        help="Path to CSV with features + 'risk_level' target column.",
    )
    p.add_argument(
        "--out",
        default="risk_classifier.joblib",
        help="Output path for the joblib model artifact.",
    )
    p.add_argument("--test-size", type=float, default=0.2, help="Validation split fraction.")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    return p


def train(csv_path: str | pathlib.Path, out_path: str | pathlib.Path, *, test_size: float, seed: int) -> None:
    csv_path = pathlib.Path(csv_path)
    out_path = pathlib.Path(out_path)

    df = pd.read_csv(csv_path)
    if "risk_level" not in df.columns:
        raise ValueError("CSV must contain a 'risk_level' column.")

    y_raw = df["risk_level"].astype(str).values
    X = df.drop(columns=["risk_level"]).copy()

    feature_columns = list(X.columns)
    if not feature_columns:
        raise ValueError("No feature columns found (CSV only contains 'risk_level').")

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=float(test_size),
        random_state=int(seed),
        stratify=y if len(set(y)) > 1 else None,
    )

    model = XGBClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=int(seed),
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"Validation accuracy: {acc:.4f}")
    try:
        print("Confusion matrix:")
        print(confusion_matrix(y_val, y_pred))
        print("Classification report:")
        print(classification_report(y_val, y_pred, target_names=list(label_encoder.classes_)))
    except Exception:
        pass

    artifact = {
        "model": model,
        "label_encoder": label_encoder,
        "feature_columns": feature_columns,
        "class_names": list(label_encoder.classes_),
    }
    joblib.dump(artifact, out_path)
    print(f"Saved model artifact to: {out_path}")


def main() -> int:
    args = build_argparser().parse_args()
    train(args.csv, args.out, test_size=float(args.test_size), seed=int(args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

