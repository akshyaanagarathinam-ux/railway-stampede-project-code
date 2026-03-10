import pathlib

import joblib
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor


def load_data(csv_path: str | pathlib.Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load synthetic samples and split into features/target."""
    df = pd.read_csv(csv_path)

    # Target
    y = df["estimated_alighting_passengers"]

    # Drop target and non-feature columns if any
    feature_cols = [
        "train_capacity",
        "occupancy_rate",
        "platform_waiting_passengers",
        "hour_of_day",
        "day_type",
        "arrival_delay_min",
        "special_event_factor",
        "weather_disruption_factor",
        "platform_capacity_proxy",
        "history_1",
        "history_2",
        "history_3",
    ]

    # Basic encoding: one‑hot encode day_type and keep everything else numeric
    X = df[feature_cols].copy()
    X = pd.get_dummies(X, columns=["day_type"], drop_first=True)
    return X, y


def train_xgboost_model(
    csv_path: str | pathlib.Path = "synthetic_alighting_samples.csv",
    model_output_path: str | pathlib.Path = "alighting_xgb_model.joblib",
) -> None:
    """Train an XGBoost regressor on synthetic data and persist the model."""
    csv_path = pathlib.Path(csv_path)
    model_output_path = pathlib.Path(model_output_path)

    X, y = load_data(csv_path)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    # Basic evaluation
    y_pred = model.predict(X_val)
    # Older scikit-learn versions don't support the `squared` argument;
    # compute RMSE manually from the mean squared error.
    mse = mean_squared_error(y_val, y_pred)
    rmse = mse ** 0.5
    r2 = r2_score(y_val, y_pred)

    print(f"Validation RMSE: {rmse:.2f}")
    print(f"Validation R^2:  {r2:.3f}")

    # Persist model + feature columns for later use
    artifact = {
        "model": model,
        "feature_columns": list(X.columns),
    }
    joblib.dump(artifact, model_output_path)
    print(f"Saved model artifact to {model_output_path}")


if __name__ == "__main__":
    train_xgboost_model()

