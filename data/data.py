from typing import Optional
import csv
import random

from ml.alighting_predictor import (
    AlightingPredictor,
    TrainArrivalContext,
    _sample_day_type,
    _sample_arrival_delay_min,
    _sample_event_factor,
    _sample_weather_factor,
)


def generate_synthetic_training_data(
    n_samples: int = 10_000,
    csv_path: str = "synthetic_alighting_samples.csv",
    seed: Optional[int] = 42,
) -> None:
    """Generate synthetic training samples consistent with model constraints and save as CSV.

    Each row includes the input features used by `TrainArrivalContext` and the
    corresponding outputs from `AlightingPredictor.predict`.
    """
    rng = random.Random(seed)
    predictor = AlightingPredictor()

    fieldnames = [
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
        "estimated_alighting_passengers",
        "alighting_ratio",
        "expected_onboard_passengers",
        "confidence",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for _ in range(n_samples):
            hour = rng.randint(0, 23)
            day_type = _sample_day_type(rng)

            # Sample capacity from a set of typical train capacities.
            train_capacity = rng.choice([400, 600, 800, 1000, 1200, 1500])

            # Higher occupancy and crowds during peak hours.
            base_occupancy = rng.uniform(0.2, 0.7)
            if hour in predictor.peak_hours:
                base_occupancy += rng.uniform(0.1, 0.3)
            occupancy_rate = min(base_occupancy, predictor.max_occupancy_rate)

            base_crowd = rng.randint(0, 400)
            if hour in predictor.peak_hours:
                base_crowd += rng.randint(50, 300)
            platform_waiting_passengers = max(base_crowd, 0)

            arrival_delay_min = _sample_arrival_delay_min(rng)
            special_event_factor = _sample_event_factor(rng)
            weather_disruption_factor = _sample_weather_factor(rng)

            platform_capacity_proxy = rng.randint(200, 600)

            expected_onboard = train_capacity * occupancy_rate
            # History ratios cluster around base_alighting_ratio with some noise.
            history_ratio = min(
                max(rng.normalvariate(predictor.base_alighting_ratio, 0.07), predictor.min_ratio),
                predictor.max_ratio,
            )
            max_possible_onboard = train_capacity * predictor.max_occupancy_rate

            history_counts = []
            for _h in range(3):
                mean_count = history_ratio * expected_onboard
                noisy_count = rng.normalvariate(mean_count, max(mean_count * 0.1, 1.0))
                clipped_count = max(0.0, min(noisy_count, max_possible_onboard))
                history_counts.append(int(round(clipped_count)))

            context = TrainArrivalContext(
                train_capacity=train_capacity,
                occupancy_rate=occupancy_rate,
                platform_waiting_passengers=platform_waiting_passengers,
                hour_of_day=hour,
                day_type=day_type,
                arrival_delay_min=arrival_delay_min,
                special_event_factor=special_event_factor,
                weather_disruption_factor=weather_disruption_factor,
                recent_alighting_counts=history_counts,
                platform_capacity_proxy=platform_capacity_proxy,
            )

            result = predictor.predict(context)

            writer.writerow(
                {
                    "train_capacity": train_capacity,
                    "occupancy_rate": occupancy_rate,
                    "platform_waiting_passengers": platform_waiting_passengers,
                    "hour_of_day": hour,
                    "day_type": day_type,
                    "arrival_delay_min": arrival_delay_min,
                    "special_event_factor": special_event_factor,
                    "weather_disruption_factor": weather_disruption_factor,
                    "platform_capacity_proxy": platform_capacity_proxy,
                    "history_1": history_counts[0],
                    "history_2": history_counts[1],
                    "history_3": history_counts[2],
                    "estimated_alighting_passengers": result["estimated_alighting_passengers"],
                    "alighting_ratio": result["alighting_ratio"],
                    "expected_onboard_passengers": result["expected_onboard_passengers"],
                    "confidence": result["confidence"],
                }
            )


if __name__ == "__main__":
    # Generate 10,000 synthetic samples by default.
    generate_synthetic_training_data()
