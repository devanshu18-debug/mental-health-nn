"""Generate a synthetic tabular mental health dataset for classification."""

from pathlib import Path
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "age",
    "sleep_hours",
    "sleep_quality",
    "work_hours_per_week",
    "stress_level",
    "physical_activity_days",
    "screen_time_hours",
    "social_support_score",
    "caffeine_cups_per_day",
    "mood_variability",
    "financial_strain",
    "mindfulness_minutes_per_day",
]

CLASS_NAMES = ["Low Risk", "Moderate Risk", "High Risk"]


def generate_mental_health_dataset(
    num_samples: int = 2500,
    seed: int = 42,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Create a synthetic mental health lifestyle dataset with 3 risk classes.

    Note: This dataset is synthetically generated for educational machine learning
    experiments only and is not intended for clinical or diagnostic use.
    """
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 66, size=num_samples)
    stress_level = rng.integers(1, 11, size=num_samples)
    work_hours_per_week = np.clip(
        rng.normal(42.0 + 1.2 * (stress_level - 5), 10.5, size=num_samples),
        12.0,
        80.0,
    ).round(1)
    sleep_hours = np.clip(
        rng.normal(7.2 - 0.14 * (stress_level - 5), 1.15, size=num_samples),
        3.5,
        10.0,
    ).round(1)
    sleep_quality = np.clip(
        np.rint(
            5.5
            + 0.85 * (sleep_hours - 6.8)
            - 0.35 * (stress_level - 5)
            + rng.normal(0, 1.2, size=num_samples)
        ),
        1,
        10,
    ).astype(int)
    physical_activity_days = rng.integers(0, 8, size=num_samples)
    screen_time_hours = np.clip(
        rng.normal(5.8 + 0.25 * (stress_level - 5), 2.3, size=num_samples),
        1.0,
        14.0,
    ).round(1)
    social_support_score = rng.integers(1, 11, size=num_samples)
    caffeine_cups_per_day = np.clip(
        np.rint(
            1.8
            + 0.22 * np.maximum(0, 7.0 - sleep_hours)
            + 0.15 * (stress_level - 5)
            + rng.normal(0, 1.0, size=num_samples)
        ),
        0,
        8,
    ).astype(int)
    mood_variability = np.clip(
        np.rint(
            3.5
            + 0.45 * (stress_level - 4)
            - 0.25 * (social_support_score - 5)
            + rng.normal(0, 1.4, size=num_samples)
        ),
        1,
        10,
    ).astype(int)
    financial_strain = rng.integers(1, 11, size=num_samples)
    mindfulness_minutes_per_day = np.clip(
        rng.exponential(14.0, size=num_samples), 0.0, 60.0
    ).round(1)

    # Non-linear latent risk score combining stressors, interactions, and buffers
    sleep_deficit = np.maximum(0.0, 7.2 - sleep_hours) ** 1.35
    overwork_stress = np.maximum(0.0, work_hours_per_week - 40.0) * (stress_level / 10.0) * 0.14
    protective_buffer = (
        0.38 * social_support_score
        + 0.42 * physical_activity_days
        + 0.035 * mindfulness_minutes_per_day
        + 0.28 * sleep_quality
    )
    risk_drivers = (
        0.55 * stress_level
        + 0.95 * sleep_deficit
        + 0.48 * mood_variability
        + 0.34 * financial_strain
        + 0.18 * np.maximum(0.0, screen_time_hours - 4.0)
        + 0.20 * caffeine_cups_per_day
        + overwork_stress
    )
    noise = rng.normal(0.0, 1.05, size=num_samples)
    latent_score = risk_drivers - protective_buffer + noise

    # Assign 3 classes: Low (35%), Moderate (40%), High (25%)
    low_cutoff, high_cutoff = np.quantile(latent_score, [0.35, 0.75])
    mental_health_risk = np.where(
        latent_score <= low_cutoff,
        0,
        np.where(latent_score <= high_cutoff, 1, 2),
    )

    df = pd.DataFrame(
        {
            "age": age,
            "sleep_hours": sleep_hours,
            "sleep_quality": sleep_quality,
            "work_hours_per_week": work_hours_per_week,
            "stress_level": stress_level,
            "physical_activity_days": physical_activity_days,
            "screen_time_hours": screen_time_hours,
            "social_support_score": social_support_score,
            "caffeine_cups_per_day": caffeine_cups_per_day,
            "mood_variability": mood_variability,
            "financial_strain": financial_strain,
            "mindfulness_minutes_per_day": mindfulness_minutes_per_day,
            "mental_health_risk": mental_health_risk,
        }
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent
    csv_path = project_dir / "data" / "mental_health_dataset.csv"
    dataset = generate_mental_health_dataset(output_path=csv_path)
    print(f"Saved synthetic dataset to: {csv_path}")
    print(f"Shape: {dataset.shape}")
    counts = dataset["mental_health_risk"].value_counts().sort_index()
    for idx, count in counts.items():
        print(f"  Class {idx} ({CLASS_NAMES[idx]}): {count} ({count / len(dataset):.1%})")
