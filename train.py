"""Train and evaluate the PyTorch MentalHealthNet for 100 epochs."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from generate_dataset import (
    CLASS_NAMES,
    FEATURE_COLUMNS,
    generate_mental_health_dataset,
)
from model import MentalHealthNet


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for features, targets in loader:
            features = features.to(device)
            targets = targets.to(device)
            logits = model(features)
            loss = criterion(logits, targets)
            total_loss += loss.item() * len(targets)
            preds = logits.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    avg_loss = total_loss / len(y_true)
    accuracy = float((y_pred == y_true).mean())
    return avg_loss, accuracy, y_true, y_pred


def save_training_curves(
    history: dict[str, list[float]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    ax1.plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    ax1.set_title("Loss over 100 Epochs")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["train_acc"], label="Train Accuracy", linewidth=2)
    ax2.plot(epochs, history["val_acc"], label="Val Accuracy", linewidth=2)
    ax2.set_title("Accuracy over 100 Epochs")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.4, 1.0)
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    set_seed(42)
    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / "data" / "mental_health_dataset.csv"
    model_path = project_dir / "models" / "best_mental_health_nn.pt"
    plot_path = project_dir / "outputs" / "training_curves.png"

    if not data_path.exists():
        df = generate_mental_health_dataset(output_path=data_path)
    else:
        df = pd.read_csv(data_path)

    X = df[FEATURE_COLUMNS].values.astype(np.float32)
    y = df["mental_health_risk"].values.astype(np.int64)

    # 70% train, 15% val, 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_scaled), torch.from_numpy(y_train)),
        batch_size=32,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val_scaled), torch.from_numpy(y_val)),
        batch_size=64,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test_scaled), torch.from_numpy(y_test)),
        batch_size=64,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MentalHealthNet(input_dim=len(FEATURE_COLUMNS), num_classes=len(CLASS_NAMES)).to(
        device
    )
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    epochs = 100
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"Device: {device}")
    print(f"Dataset split -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    print(f"Model: 4-layer MLP (12 -> 64 -> 32 -> 16 -> 3), trainable params: {num_params:,}")
    print("-" * 70)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    model_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(targets)
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += len(targets)

        scheduler.step()

        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc, _, _ = evaluate_loader(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "scaler_mean": scaler.mean_,
                    "scaler_scale": scaler.scale_,
                    "feature_columns": FEATURE_COLUMNS,
                    "class_names": CLASS_NAMES,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                },
                model_path,
            )

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}"
            )

    save_training_curves(history, plot_path)

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc, y_true, y_pred = evaluate_loader(
        model, test_loader, criterion, device
    )
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    print("-" * 70)
    print(f"Best checkpoint saved at epoch {best_epoch} (Val Loss: {best_val_loss:.4f})")
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f} | Macro F1: {macro_f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))
    print("Confusion Matrix (rows=true, cols=predicted):")
    print(confusion_matrix(y_true, y_pred))
    print(f"\nSaved model checkpoint: {model_path}")
    print(f"Saved training curves: {plot_path}")


if __name__ == "__main__":
    main()
