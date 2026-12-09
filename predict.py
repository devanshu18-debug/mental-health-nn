"""Run inference on sample mental health lifestyle profiles using the trained model."""

from pathlib import Path
import numpy as np
import torch

from model import MentalHealthNet


def predict_profiles(profiles: list[dict[str, float]]) -> None:
    project_dir = Path(__file__).resolve().parent
    checkpoint_path = project_dir / "models" / "best_mental_health_nn.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}. Run train.py first."
        )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    feature_columns: list[str] = checkpoint["feature_columns"]
    class_names: list[str] = checkpoint["class_names"]
    mean = np.asarray(checkpoint["scaler_mean"], dtype=np.float32)
    scale = np.asarray(checkpoint["scaler_scale"], dtype=np.float32)

    model = MentalHealthNet(input_dim=len(feature_columns), num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    x = np.array(
        [[profile[col] for col in feature_columns] for profile in profiles],
        dtype=np.float32,
    )
    x_scaled = (x - mean) / scale

    with torch.no_grad():
        logits = model(torch.from_numpy(x_scaled))
        probs = torch.softmax(logits, dim=1).numpy()

    for idx, (profile, prob) in enumerate(zip(profiles, probs), start=1):
        pred_idx = int(np.argmax(prob))
        print(f"\nProfile {idx}: {profile.get('label', 'Sample')}")
        print(f"  Predicted Risk: {class_names[pred_idx]}")
        for name, p in zip(class_names, prob):
            print(f"    {name:14s}: {p:.1%}")


if __name__ == "__main__":
    sample_profiles = [
        {
            "label": "Well-rested, active, strong support",
            "age": 29,
            "sleep_hours": 7.8,
            "sleep_quality": 8,
            "work_hours_per_week": 38.0,
            "stress_level": 3,
            "physical_activity_days": 5,
            "screen_time_hours": 4.0,
            "social_support_score": 8,
            "caffeine_cups_per_day": 1,
            "mood_variability": 2,
            "financial_strain": 2,
            "mindfulness_minutes_per_day": 25.0,
        },
        {
            "label": "Busy schedule, moderate stress",
            "age": 36,
            "sleep_hours": 6.4,
            "sleep_quality": 6,
            "work_hours_per_week": 47.0,
            "stress_level": 6,
            "physical_activity_days": 2,
            "screen_time_hours": 6.5,
            "social_support_score": 5,
            "caffeine_cups_per_day": 3,
            "mood_variability": 5,
            "financial_strain": 5,
            "mindfulness_minutes_per_day": 10.0,
        },
        {
            "label": "Sleep-deprived, overworked, high strain",
            "age": 41,
            "sleep_hours": 4.8,
            "sleep_quality": 3,
            "work_hours_per_week": 62.0,
            "stress_level": 9,
            "physical_activity_days": 0,
            "screen_time_hours": 10.0,
            "social_support_score": 2,
            "caffeine_cups_per_day": 5,
            "mood_variability": 8,
            "financial_strain": 9,
            "mindfulness_minutes_per_day": 0.0,
        },
    ]
    predict_profiles(sample_profiles)
