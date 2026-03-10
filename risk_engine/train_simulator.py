from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TrainArrivalSimulator:
    """
    Simulate passenger alighting counts during train arrivals.

    This is a lightweight stochastic model:
    - Base alighting is derived from capacity, occupancy, and alighting_ratio.
    - Delays increase expected alighting using a smooth multiplier.
    - Randomness adds real-world variance while keeping results non-negative.
    """

    train_capacity: int
    average_occupancy: float
    alighting_ratio: float
    random_state: int | None = None

    def __post_init__(self) -> None:
        if self.train_capacity <= 0:
            raise ValueError("train_capacity must be > 0.")
        if not (0.0 <= self.average_occupancy <= 1.0):
            raise ValueError("average_occupancy must be between 0 and 1.")
        if not (0.0 <= self.alighting_ratio <= 1.0):
            raise ValueError("alighting_ratio must be between 0 and 1.")

        self._rng = np.random.default_rng(self.random_state)

    def predict_alighting(self, delay_minutes: float) -> int:
        """
        Estimate number of passengers alighting given train delay.

        Parameters
        ----------
        delay_minutes:
            Train delay in minutes. Negative values are treated as 0 (on-time).

        Returns
        -------
        int
            Estimated passenger count getting off the train (>= 0).
        """
        delay = float(max(0.0, delay_minutes))

        passengers_onboard = float(self.train_capacity) * float(self.average_occupancy)
        expected_alighting = passengers_onboard * float(self.alighting_ratio)

        # Delay multiplier: saturating increase with delay.
        # 0 min -> 1.00, ~10 min -> ~1.16, ~30 min -> ~1.32, large delays cap at 1.50
        max_boost = 0.50
        tau_min = 20.0
        delay_multiplier = 1.0 + max_boost * (1.0 - np.exp(-delay / tau_min))

        mean = expected_alighting * float(delay_multiplier)

        # Random variance: proportional noise; higher counts have higher stddev.
        # Clamp to reasonable range and ensure non-negative.
        std = max(2.0, 0.10 * mean)
        sampled = float(self._rng.normal(loc=mean, scale=std))
        sampled = max(0.0, sampled)

        # Alighting cannot exceed onboard passengers (soft cap).
        sampled = min(sampled, passengers_onboard)

        return int(round(sampled))

