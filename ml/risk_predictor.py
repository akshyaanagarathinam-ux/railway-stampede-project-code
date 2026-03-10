from __future__ import annotations

from typing import Any, Dict

import joblib
import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder


class RiskPredictor:
    """
    Perform inference using a trained XGBoost risk classifier.

    The model artifact is expected to be a joblib file containing:
      - 'model': trained XGBClassifier
      - 'label_encoder': fitted LabelEncoder
      - 'feature_columns': list of feature names (str)
      - 'class_names': list of class label names (str)
    """

    def __init__(self, model_path: str = "risk_classifier.joblib") -> None:
        """
        Load the trained model artifact from disk.

        Parameters
        ----------
        model_path:
            Path to the joblib artifact produced by the training pipeline.
        """
        artifact = joblib.load(model_path)
        if not isinstance(artifact, dict):
            raise TypeError(
                "Invalid model artifact: expected a dict with keys "
                "'model', 'label_encoder', 'feature_columns', 'class_names'."
            )

        try:
            self._model: XGBClassifier = artifact["model"]
            self._label_encoder: LabelEncoder = artifact["label_encoder"]
            self._feature_columns = list(artifact["feature_columns"])
        except KeyError as exc:
            raise KeyError(
                f"Missing key in model artifact: {exc}. "
                "Expected keys: 'model', 'label_encoder', 'feature_columns', 'class_names'."
            ) from exc

    def predict(self, features_dict: Dict[str, float]) -> Dict[str, Any]:
        """
        Predict risk level and probability from a feature dictionary.

        Parameters
        ----------
        features_dict:
            Mapping from feature name to numeric value. Must contain all
            features listed in the model's feature_columns in the same units
            as used during training.

        Returns
        -------
        Dict[str, Any]
            {
                "risk_level": str,
                "risk_probability": float,
            }

        Raises
        ------
        ValueError
            If required features are missing or cannot be converted to float.
        """
        missing = [name for name in self._feature_columns if name not in features_dict]
        if missing:
            raise ValueError(
                f"Missing required feature(s): {', '.join(missing)}. "
                f"Expected features: {', '.join(self._feature_columns)}"
            )

        try:
            feature_vector = [
                float(features_dict[name]) for name in self._feature_columns
            ]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "All feature values must be numeric (convertible to float)."
            ) from exc

        crowd_density_value = float(features_dict["crowd_density"])
        if crowd_density_value < 1.0:
            risk_level = "LOW"
        elif crowd_density_value < 2.0:
            risk_level = "MEDIUM"
        else:
            risk_level = "HIGH"

        X = np.asarray(feature_vector, dtype=float).reshape(1, -1)
        proba = self._model.predict_proba(X)[0]
        best_idx = int(np.argmax(proba))
        risk_probability = float(proba[best_idx])

        return {
            "risk_level": str(risk_level),
            "risk_probability": risk_probability,
        }

