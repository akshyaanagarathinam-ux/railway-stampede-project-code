"""
Estimate boarding passengers using a hybrid rule-based + ML approach.

Rule-based: capacity and demand (platform count vs available space after alighting).
ML: optional XGBoost model (e.g. trained on boarding or alighting proxy); blended with rules.
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import joblib
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BoardingContext:
    """Inputs required to estimate boarding passengers at a platform stop."""

    platform_waiting_passengers: int
    train_capacity: int
    occupancy_rate: float  # before alighting (fraction of capacity currently occupied)
    estimated_alighting_passengers: int  # from AlightingPredictor or similar
    hour_of_day: int
    day_type: str = "weekday"
    arrival_delay_min: float = 0.0
    special_event_factor: float = 0.0
    weather_disruption_factor: float = 0.0
    platform_capacity_proxy: Optional[int] = None
    recent_boarding_counts: Optional[Sequence[int]] = None

    def __post_init__(self) -> None:
        if self.train_capacity <= 0:
            raise ValueError("train_capacity must be > 0.")
        if self.occupancy_rate < 0:
            raise ValueError("occupancy_rate must be >= 0.")
        if self.platform_waiting_passengers < 0:
            raise ValueError("platform_waiting_passengers must be >= 0.")
        if not 0 <= self.hour_of_day <= 23:
            raise ValueError("hour_of_day must be in [0, 23].")
        if self.arrival_delay_min < 0:
            raise ValueError("arrival_delay_min must be >= 0.")
        if not 0.0 <= self.special_event_factor <= 1.0:
            raise ValueError("special_event_factor must be in [0, 1].")
        if not 0.0 <= self.weather_disruption_factor <= 1.0:
            raise ValueError("weather_disruption_factor must be in [0, 1].")
        if self.platform_capacity_proxy is not None and self.platform_capacity_proxy <= 0:
            raise ValueError("platform_capacity_proxy, when provided, must be > 0.")


class BoardingPredictor:
    """
    Hybrid rule-based + ML forecaster for passengers boarding an incoming train.

    Rule-based: boarding = min(demand, supply) with time/event adjustments.
    ML: optional XGB model prediction blended via ml_weight (0 = rules only, 1 = ML only).
    """

    def __init__(
        self,
        *,
        peak_hours: Sequence[int] = (7, 8, 9, 17, 18, 19),
        peak_boarding_boost: float = 0.12,
        weekend_boost: float = 0.05,
        delay_penalty: float = 0.15,
        delay_reference_min: float = 10.0,
        event_multiplier: float = 0.35,
        weather_penalty: float = 0.2,
        crowd_reference: int = 260,
        history_blend: float = 0.3,
        max_occupancy_rate: float = 1.15,
        ml_model_path: Optional[str | pathlib.Path] = None,
        ml_weight: float = 0.5,
    ) -> None:
        if not 0.0 <= ml_weight <= 1.0:
            raise ValueError("ml_weight must be in [0, 1].")
        if max_occupancy_rate <= 0:
            raise ValueError("max_occupancy_rate must be > 0.")

        self.peak_hours = tuple(int(h) for h in peak_hours)
        self.peak_boarding_boost = float(peak_boarding_boost)
        self.weekend_boost = float(weekend_boost)
        self.delay_penalty = float(delay_penalty)
        self.delay_reference_min = float(delay_reference_min)
        self.event_multiplier = float(event_multiplier)
        self.weather_penalty = float(weather_penalty)
        self.crowd_reference = int(crowd_reference)
        self.history_blend = float(history_blend)
        self.max_occupancy_rate = float(max_occupancy_rate)
        self.ml_weight = float(ml_weight)
        self._ml_artifact: Optional[Dict[str, Any]] = None
        self._ml_model_path: Optional[pathlib.Path] = None

        if ml_model_path is not None:
            self._load_ml_model(ml_model_path)
        else:
            # Optional: use alighting XGB model as proxy if present (same feature schema)
            self._load_ml_model(pathlib.Path("alighting_xgb_model.joblib"))

    def _load_ml_model(self, path: str | pathlib.Path) -> None:
        p = pathlib.Path(path)
        if not p.is_absolute():
            p = pathlib.Path.cwd() / p
        if not p.exists():
            return
        try:
            obj = joblib.load(p)
            if isinstance(obj, dict) and "model" in obj and "feature_columns" in obj:
                self._ml_artifact = obj
                self._ml_model_path = p
        except Exception:
            self._ml_artifact = None
            self._ml_model_path = None

    def _rule_based_estimate(self, context: BoardingContext) -> float:
        """Core rule: boarding limited by demand (platform) and supply (space after alighting)."""
        occupancy = min(context.occupancy_rate, self.max_occupancy_rate)
        current_onboard = context.train_capacity * occupancy
        # Space after alighting: empty seats + seats freed by alighting
        available_space = max(
            0,
            context.train_capacity - current_onboard + context.estimated_alighting_passengers,
        )
        demand = context.platform_waiting_passengers
        raw_boarding = min(demand, available_space)

        # Time and context adjustments (multipliers around 1.0)
        peak_mult = 1.0 + self.peak_boarding_boost if context.hour_of_day in self.peak_hours else 1.0
        day = context.day_type.strip().lower()
        weekend_mult = 1.0 + self.weekend_boost if day in {"sat", "sun", "weekend"} else 1.0

        delay_mult = 1.0
        if context.arrival_delay_min > 0 and self.delay_reference_min > 0:
            f = min(context.arrival_delay_min, self.delay_reference_min) / self.delay_reference_min
            delay_mult = 1.0 - f * self.delay_penalty

        event_mult = 1.0 + context.special_event_factor * self.event_multiplier
        weather_mult = max(1.0 - context.weather_disruption_factor * self.weather_penalty, 0.4)

        platform_cap = (
            context.platform_capacity_proxy
            if context.platform_capacity_proxy is not None
            else self.crowd_reference
        )
        platform_cap = max(platform_cap, 1)
        crowd_pressure = demand / platform_cap
        crowd_mult = 1.0 + 0.1 * min(crowd_pressure - 1.0, 0.5) if crowd_pressure > 1.0 else 1.0

        adjusted = (
            raw_boarding
            * peak_mult
            * weekend_mult
            * delay_mult
            * event_mult
            * weather_mult
            * crowd_mult
        )
        # Clamp to feasible range
        adjusted = max(0.0, min(adjusted, context.train_capacity * self.max_occupancy_rate))
        return adjusted

    def _ml_predict(self, context: BoardingContext) -> Optional[float]:
        """Run ML model if loaded; expects same feature schema as alighting (proxy)."""
        if self._ml_artifact is None:
            return None
        model = self._ml_artifact["model"]
        feature_columns = self._ml_artifact["feature_columns"]

        # Build row: same features as alighting pipeline (train_capacity, occupancy_rate, ...)
        recent = context.recent_boarding_counts or ()
        history_1 = recent[0] if len(recent) > 0 else 0
        history_2 = recent[1] if len(recent) > 1 else 0
        history_3 = recent[2] if len(recent) > 2 else 0

        row = {
            "train_capacity": context.train_capacity,
            "occupancy_rate": context.occupancy_rate,
            "platform_waiting_passengers": context.platform_waiting_passengers,
            "hour_of_day": context.hour_of_day,
            "day_type": context.day_type,
            "arrival_delay_min": context.arrival_delay_min,
            "special_event_factor": context.special_event_factor,
            "weather_disruption_factor": context.weather_disruption_factor,
            "platform_capacity_proxy": context.platform_capacity_proxy or self.crowd_reference,
            "history_1": history_1,
            "history_2": history_2,
            "history_3": history_3,
        }
        X = pd.DataFrame([row])
        X = pd.get_dummies(X, columns=["day_type"], drop_first=True)

        # Align columns (model was trained with specific day_type dummies)
        for c in feature_columns:
            if c not in X.columns:
                X[c] = 0
        X = X[feature_columns]

        pred = model.predict(X)
        return float(np.clip(pred[0], 0, context.train_capacity * self.max_occupancy_rate))

    def predict(self, context: BoardingContext) -> Dict[str, Any]:
        """
        Return a forecast with key `estimated_boarding_passengers`.

        Uses rule-based estimate; if an ML model is loaded, blends with ML via ml_weight.
        """
        rule_estimate = self._rule_based_estimate(context)
        ml_estimate = self._ml_predict(context)

        if ml_estimate is not None and self._ml_artifact is not None:
            estimated = (1.0 - self.ml_weight) * rule_estimate + self.ml_weight * ml_estimate
            estimated = max(0.0, min(estimated, context.train_capacity * self.max_occupancy_rate))
            used_ml = True
        else:
            estimated = rule_estimate
            used_ml = False

        confidence = 0.5
        if context.recent_boarding_counts:
            confidence += 0.15
        if context.weather_disruption_factor > 0.3:
            confidence -= 0.08
        confidence = min(max(confidence, 0.3), 0.92)

        return {
            "estimated_boarding_passengers": int(round(estimated)),
            "rule_based_estimate": rule_estimate,
            "ml_estimate": ml_estimate,
            "used_ml_blend": used_ml,
            "confidence": confidence,
        }
