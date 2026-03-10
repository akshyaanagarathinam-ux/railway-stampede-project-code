
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence
import csv
import random


@dataclass(frozen=True)
class TrainArrivalContext:
    """Snapshot of inputs required to estimate alighting passengers."""

    train_capacity: int
    occupancy_rate: float
    platform_waiting_passengers: int
    hour_of_day: int
    day_type: str = "weekday"
    arrival_delay_min: float = 0.0
    special_event_factor: float = 0.0
    weather_disruption_factor: float = 0.0
    recent_alighting_counts: Optional[Sequence[int]] = None
    platform_capacity_proxy: Optional[int] = None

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


class AlightingPredictor:
    """Heuristic forecaster for passengers alighting an incoming train."""

    def __init__(
        self,
        *,
        base_alighting_ratio: float = 0.32,
        peak_hours: Sequence[int] = (7, 8, 9, 17, 18, 19),
        peak_hour_boost: float = 0.18,
        weekend_boost: float = 0.07,
        delay_reference_min: float = 10.0,
        delay_boost: float = 0.2,
        event_multiplier: float = 0.4,
        weather_penalty: float = 0.25,
        crowd_weight: float = 0.3,
        crowd_reference: int = 260,
        history_blend: float = 0.35,
        min_ratio: float = 0.05,
        max_ratio: float = 0.9,
        max_occupancy_rate: float = 1.15,
    ) -> None:
        if not 0.0 < base_alighting_ratio < 1.0:
            raise ValueError("base_alighting_ratio must be in (0, 1).")
        if not 0.0 <= min_ratio < max_ratio <= 1.2:
            raise ValueError("min_ratio and max_ratio must satisfy 0 <= min < max <= 1.2.")
        if max_occupancy_rate <= 0:
            raise ValueError("max_occupancy_rate must be > 0.")

        self.base_alighting_ratio = float(base_alighting_ratio)
        self.peak_hours = tuple(int(h) for h in peak_hours)
        self.peak_hour_boost = float(peak_hour_boost)
        self.weekend_boost = float(weekend_boost)
        self.delay_reference_min = float(delay_reference_min)
        self.delay_boost = float(delay_boost)
        self.event_multiplier = float(event_multiplier)
        self.weather_penalty = float(weather_penalty)
        self.crowd_weight = float(crowd_weight)
        self.crowd_reference = int(crowd_reference)
        self.history_blend = float(history_blend)
        self.min_ratio = float(min_ratio)
        self.max_ratio = float(max_ratio)
        self.max_occupancy_rate = float(max_occupancy_rate)
        self.default_platform_capacity = max(self.crowd_reference, 1)

    def predict(self, context: TrainArrivalContext) -> Dict[str, float]:
        """Return a forecast with key `estimated_alighting_passengers`."""

        occupancy = min(context.occupancy_rate, self.max_occupancy_rate)
        expected_onboard = context.train_capacity * occupancy
        ratio = self.base_alighting_ratio

        peak_multiplier = 1.0 + self.peak_hour_boost if context.hour_of_day in self.peak_hours else 1.0
        ratio *= peak_multiplier

        day = context.day_type.strip().lower()
        weekend_multiplier = 1.0 + self.weekend_boost if day in {"sat", "sun", "weekend"} else 1.0
        ratio *= weekend_multiplier

        if context.arrival_delay_min > 0.0 and self.delay_reference_min > 0:
            delay_factor = min(context.arrival_delay_min, self.delay_reference_min) / self.delay_reference_min
            delay_multiplier = 1.0 + delay_factor * self.delay_boost
            ratio *= delay_multiplier
        else:
            delay_multiplier = 1.0

        event_multiplier = 1.0 + context.special_event_factor * self.event_multiplier
        ratio *= event_multiplier

        weather_multiplier = 1.0 - context.weather_disruption_factor * self.weather_penalty
        ratio *= max(weather_multiplier, 0.3)

        platform_capacity = (
            context.platform_capacity_proxy if context.platform_capacity_proxy is not None else self.default_platform_capacity
        )
        crowd_pressure = context.platform_waiting_passengers / platform_capacity if platform_capacity else 0.0
        crowd_multiplier = 1.0 + max(min(crowd_pressure - 1.0, 1.0), -1.0) * self.crowd_weight
        ratio *= max(crowd_multiplier, 0.2)

        history_ratio = None
        if context.recent_alighting_counts:
            history_avg = sum(context.recent_alighting_counts) / len(context.recent_alighting_counts)
            if expected_onboard > 0:
                history_ratio = history_avg / expected_onboard
                ratio = (1.0 - self.history_blend) * ratio + self.history_blend * history_ratio

        ratio = min(max(ratio, self.min_ratio), self.max_ratio)
        estimated = max(ratio * expected_onboard, 0.0)
        max_possible = context.train_capacity * self.max_occupancy_rate
        estimated = min(estimated, max_possible)

        confidence = 0.55
        if context.recent_alighting_counts:
            confidence += 0.15
        if context.special_event_factor > 0.2:
            confidence -= 0.05
        if context.weather_disruption_factor > 0.3:
            confidence -= 0.1
        confidence = min(max(confidence, 0.3), 0.95)

        return {
            "estimated_alighting_passengers": round(estimated),
            "alighting_ratio": ratio,
            "expected_onboard_passengers": expected_onboard,
            "confidence": confidence,
            "adjustment_breakdown": {
                "peak_hour_multiplier": peak_multiplier,
                "weekend_multiplier": weekend_multiplier,
                "delay_multiplier": delay_multiplier,
                "event_multiplier": event_multiplier,
                "weather_multiplier": weather_multiplier,
                "crowd_multiplier": crowd_multiplier,
                "history_ratio": history_ratio,
            },
        }


def _sample_day_type(rng: random.Random) -> str:
    """Sample a plausible day type string understood by the predictor."""
    # Roughly 5/7 weekdays, 2/7 weekend split, split weekend into Sat/Sun.
    r = rng.random()
    if r < 5.0 / 7.0:
        return "weekday"
    # Weekend
    return "sat" if rng.random() < 0.5 else "sun"


def _sample_arrival_delay_min(rng: random.Random) -> float:
    """Sample non‑negative delays with most trains on time or slightly late."""
    r = rng.random()
    if r < 0.7:
        return rng.uniform(0.0, 3.0)
    if r < 0.9:
        return rng.uniform(3.0, 10.0)
    return rng.uniform(10.0, 20.0)


def _sample_event_factor(rng: random.Random) -> float:
    """Mostly no event, occasionally strong special events."""
    r = rng.random()
    if r < 0.85:
        return 0.0
    return rng.uniform(0.3, 1.0)


def _sample_weather_factor(rng: random.Random) -> float:
    """Weather disruptions are usually mild, sometimes strong."""
    r = rng.random()
    if r < 0.75:
        return rng.uniform(0.0, 0.3)
    return rng.uniform(0.3, 1.0)


