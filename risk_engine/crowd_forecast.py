"""
Platform crowd forecast with a rolling time window.

  Future Crowd(t + horizon) = Current Crowd + Predicted Alighting + Entry Flow - Boarding Outflow
  Crowd Density = Future Crowd / Platform Area
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Optional, Sequence

# Time in seconds (Unix timestamp); horizon and window in minutes
Seconds = float
Minutes = float


@dataclass
class CrowdSnapshot:
    """One observation in the rolling window."""

    timestamp: Seconds
    current_crowd: int
    predicted_alighting: int
    entry_flow_per_min: float
    boarding_outflow: int
    future_crowd: Optional[int] = None
    density_per_sqm: Optional[float] = None

    def with_forecast(
        self,
        horizon_min: Minutes,
        platform_area_sqm: float,
    ) -> CrowdSnapshot:
        """Return a copy with future_crowd and density_per_sqm filled."""
        future = max(
            0,
            self.current_crowd
            + self.predicted_alighting
            + self.entry_flow_per_min * horizon_min
            - self.boarding_outflow,
        )
        density = future / platform_area_sqm if platform_area_sqm > 0 else 0.0
        return CrowdSnapshot(
            timestamp=self.timestamp,
            current_crowd=self.current_crowd,
            predicted_alighting=self.predicted_alighting,
            entry_flow_per_min=self.entry_flow_per_min,
            boarding_outflow=self.boarding_outflow,
            future_crowd=int(future),
            density_per_sqm=density,
        )


@dataclass
class ForecastResult:
    """Result of a single forecast step."""

    future_crowd: int
    density_per_sqm: float
    horizon_minutes: Minutes
    snapshot: CrowdSnapshot


class CrowdForecast:
    """
    Modular crowd forecaster using a rolling time window.

    Maintains a bounded history of CrowdSnapshots over the last `window_minutes`.
    Each update appends a snapshot and drops older ones; forecast uses the
    current observation and optional aggregation over the window.
    """

    def __init__(
        self,
        platform_area_sqm: float,
        *,
        horizon_minutes: Minutes = 5.0,
        window_minutes: Minutes = 30.0,
        max_window_entries: int = 1024,
    ) -> None:
        if platform_area_sqm <= 0:
            raise ValueError("platform_area_sqm must be > 0.")
        if horizon_minutes <= 0 or window_minutes <= 0:
            raise ValueError("horizon_minutes and window_minutes must be > 0.")

        self.platform_area_sqm = float(platform_area_sqm)
        self.horizon_minutes = float(horizon_minutes)
        self.window_minutes = float(window_minutes)
        self._window: Deque[CrowdSnapshot] = deque(maxlen=max_window_entries)

    def _prune(self, now: Seconds) -> None:
        """Drop snapshots older than (now - window_minutes)."""
        cutoff = now - self.window_minutes * 60.0
        while self._window and self._window[0].timestamp < cutoff:
            self._window.popleft()

    def _forecast_from_snapshot(
        self,
        current_crowd: int,
        predicted_alighting: int,
        entry_flow_per_min: float,
        boarding_outflow: int,
    ) -> tuple[int, float]:
        """Compute future_crowd and density from one observation."""
        future = max(
            0,
            current_crowd
            + predicted_alighting
            + entry_flow_per_min * self.horizon_minutes
            - boarding_outflow,
        )
        density = future / self.platform_area_sqm if self.platform_area_sqm > 0 else 0.0
        return int(future), density

    def update(
        self,
        timestamp: Seconds,
        current_crowd: int,
        predicted_alighting: int,
        entry_flow_per_min: float,
        boarding_outflow: int,
    ) -> ForecastResult:
        """
        Append one observation to the rolling window and return the forecast.

        Entry flow and boarding should be consistent with horizon (e.g. flow per minute
        is scaled internally by horizon_minutes).
        """
        self._prune(timestamp)

        snapshot = CrowdSnapshot(
            timestamp=timestamp,
            current_crowd=current_crowd,
            predicted_alighting=predicted_alighting,
            entry_flow_per_min=entry_flow_per_min,
            boarding_outflow=boarding_outflow,
        )
        future_crowd, density = self._forecast_from_snapshot(
            current_crowd,
            predicted_alighting,
            entry_flow_per_min,
            boarding_outflow,
        )
        snapshot.future_crowd = future_crowd
        snapshot.density_per_sqm = density

        self._window.append(snapshot)

        return ForecastResult(
            future_crowd=future_crowd,
            density_per_sqm=density,
            horizon_minutes=self.horizon_minutes,
            snapshot=snapshot,
        )

    def forecast(
        self,
        current_crowd: int,
        predicted_alighting: int,
        entry_flow_per_min: float,
        boarding_outflow: int,
    ) -> ForecastResult:
        """
        Return forecast for the given observation without storing it.

        Use this when you only need a one-off forecast.
        """
        future_crowd, density = self._forecast_from_snapshot(
            current_crowd,
            predicted_alighting,
            entry_flow_per_min,
            boarding_outflow,
        )
        snapshot = CrowdSnapshot(
            timestamp=0.0,
            current_crowd=current_crowd,
            predicted_alighting=predicted_alighting,
            entry_flow_per_min=entry_flow_per_min,
            boarding_outflow=boarding_outflow,
            future_crowd=future_crowd,
            density_per_sqm=density,
        )
        return ForecastResult(
            future_crowd=future_crowd,
            density_per_sqm=density,
            horizon_minutes=self.horizon_minutes,
            snapshot=snapshot,
        )

    def get_window_snapshots(self) -> Sequence[CrowdSnapshot]:
        """Return current window contents (oldest first)."""
        return list(self._window)

    def aggregated_forecast(
        self,
        aggregator: Optional[Callable[[Sequence[CrowdSnapshot]], CrowdSnapshot]] = None,
    ) -> Optional[ForecastResult]:
        """
        Compute a forecast from the current window using an optional aggregator.

        If aggregator is None, uses the latest snapshot. Otherwise uses the
        snapshot returned by aggregator(window_snapshots).
        """
        if not self._window:
            return None
        if aggregator is not None:
            snapshot = aggregator(list(self._window))
        else:
            snapshot = self._window[-1]
        if snapshot.future_crowd is None or snapshot.density_per_sqm is None:
            snapshot = snapshot.with_forecast(
                self.horizon_minutes,
                self.platform_area_sqm,
            )
        return ForecastResult(
            future_crowd=snapshot.future_crowd or 0,
            density_per_sqm=snapshot.density_per_sqm or 0.0,
            horizon_minutes=self.horizon_minutes,
            snapshot=snapshot,
        )

    def clear(self) -> None:
        """Clear the rolling window."""
        self._window.clear()


def mean_snapshot_over_window(snapshots: Sequence[CrowdSnapshot]) -> CrowdSnapshot:
    """
    Build one snapshot by averaging numeric fields over the window.
    timestamp is taken from the latest snapshot.
    """
    if not snapshots:
        raise ValueError("snapshots must be non-empty.")
    n = len(snapshots)
    return CrowdSnapshot(
        timestamp=snapshots[-1].timestamp,
        current_crowd=int(sum(s.current_crowd for s in snapshots) / n),
        predicted_alighting=int(sum(s.predicted_alighting for s in snapshots) / n),
        entry_flow_per_min=sum(s.entry_flow_per_min for s in snapshots) / n,
        boarding_outflow=int(sum(s.boarding_outflow for s in snapshots) / n),
    )
