from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor


def _encode_hour_of_day(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    radians = 2.0 * np.pi * arr / 24.0
    return np.stack((np.sin(radians), np.cos(radians)), axis=1)


def _hour_feature_names(_: Any, __: Sequence[str]) -> Sequence[str]:
    return ("hour_of_day_sin", "hour_of_day_cos")


@dataclass(frozen=True)
class PipelineConfig:
    numeric_features: Sequence[str] = (
        "train_capacity",
        "occupancy_rate",
        "platform_waiting_passengers",
        "arrival_delay_min",
        "special_event_factor",
        "weather_disruption_factor",
    )
    categorical_features: Sequence[str] = ("day_type",)
    hour_feature: Optional[str] = "hour_of_day"
    default_xgb_params: Dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.default_xgb_params is None:
            object.__setattr__(
                self,
                "default_xgb_params",
                {
                    "n_estimators": 400,
                    "max_depth": 5,
                    "learning_rate": 0.05,
                    "subsample": 0.9,
                    "colsample_bytree": 0.8,
                    "reg_lambda": 1.0,
                    "reg_alpha": 0.0,
                    "objective": "reg:squarederror",
                    "eval_metric": "rmse",
                },
            )


def build_preprocessor(config: PipelineConfig) -> ColumnTransformer:
    transformers = []

    if config.numeric_features:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                list(config.numeric_features),
            )
        )

    if config.hour_feature:
        transformers.append(
            (
                "hour_cyclical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            FunctionTransformer(
                                _encode_hour_of_day,
                                validate=False,
                                feature_names_out=_hour_feature_names,
                            ),
                        ),
                    ]
                ),
                [config.hour_feature],
            )
        )

    if config.categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse=False),
                        ),
                    ]
                ),
                list(config.categorical_features),
            )
        )

    if not transformers:
        raise ValueError("At least one feature group must be specified.")

    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0)


def create_pipeline(
    *,
    config: Optional[PipelineConfig] = None,
    xgb_params: Optional[Dict[str, Any]] = None,
) -> Pipeline:
    cfg = config or PipelineConfig()
    params = dict(cfg.default_xgb_params)
    if xgb_params:
        params.update(xgb_params)

    preprocessor = build_preprocessor(cfg)
    regressor = XGBRegressor(**params)
    return Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)])


def train_model(
    df: pd.DataFrame,
    target_column: str,
    *,
    config: Optional[PipelineConfig] = None,
    xgb_params: Optional[Dict[str, Any]] = None,
    save_path: Optional[str | Path] = None,
) -> Pipeline:
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not present in dataframe.")

    pipeline = create_pipeline(config=config, xgb_params=xgb_params)
    X = df.drop(columns=[target_column])
    y = df[target_column]
    pipeline.fit(X, y)

    if save_path is not None:
        save_pipeline(pipeline, save_path)

    return pipeline


def save_pipeline(pipeline: Pipeline, path: str | Path) -> Path:
    location = Path(path)
    location.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, location)
    return location


def load_pipeline(path: str | Path) -> Pipeline:
    location = Path(path)
    if not location.exists():
        raise FileNotFoundError(f"No pipeline found at {location}.")
    pipeline = joblib.load(location)
    if not isinstance(pipeline, Pipeline):
        raise TypeError("Loaded object is not a sklearn Pipeline.")
    return pipeline
