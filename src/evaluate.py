import argparse
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)
from torch.utils.data import DataLoader
from torchvision import datasets

from src.config import BATCH_SIZE, CLASS_NAMES, MODEL_SAVE_PATH, TEST_DIR
from src.dataloader import get_test_transform
from src.model import BearingCNN


def evaluate(
    test_dir: str = TEST_DIR,
    model_path: str = MODEL_SAVE_PATH,
    save_fig: str | None = None,
    show: bool = False,
):
    """Evaluate a saved BearingCNN checkpoint on an ImageFolder test directory."""
    device = torch.device("cpu")

    test_dataset = datasets.ImageFolder(
        root=str(test_dir),
        transform=get_test_transform(),
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = BearingCNN().to(device)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )
    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_labels.extend(labels.cpu().numpy().tolist())
            all_predictions.extend(predicted.cpu().numpy().tolist())

    acc = accuracy_score(all_labels, all_predictions) * 100.0
    macro_f1 = f1_score(all_labels, all_predictions, average="macro") * 100.0
    mcc = matthews_corrcoef(all_labels, all_predictions)
    cm = confusion_matrix(all_labels, all_predictions)

    print(f"\nDataset: {test_dir} (n={len(test_dataset)})")
    print(f"Class mapping: {test_dataset.class_to_idx}")
    print(f"Test Accuracy: {acc:.2f}%")
    print(f"Macro-F1: {macro_f1:.2f}%")
    print(f"MCC: {mcc:.4f}")
    print("\nConfusion Matrix (rows=actual, cols=pred):")
    print(cm)
    print("\nClassification Report:\n")
    print(
        classification_report(
            all_labels,
            all_predictions,
            target_names=CLASS_NAMES,
            digits=4,
        )
    )

    if save_fig or show:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_normalized = np.divide(
            cm.astype("float"),
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0,
        )
        fig = plt.figure(figsize=(7, 6))
        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt=".2f",
            cmap="Greys",
            cbar=False,
            linewidths=0.5,
            linecolor="black",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
        )
        plt.xlabel("Predicted Class", fontsize=12)
        plt.ylabel("Actual Class", fontsize=12)
        plt.title("CNN Confusion Matrix — CWRU Dataset", fontsize=14, pad=12)
        plt.tight_layout()
        if save_fig:
            plt.savefig(save_fig, dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "mcc": mcc,
        "confusion_matrix": cm,
        "n_samples": len(test_dataset),
        "class_to_idx": test_dataset.class_to_idx,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate BearingCNN on test PNGs.")
    parser.add_argument("--test-dir", default=TEST_DIR)
    parser.add_argument("--model-path", default=MODEL_SAVE_PATH)
    parser.add_argument("--save-fig", default=None)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    evaluate(
        test_dir=args.test_dir,
        model_path=args.model_path,
        save_fig=args.save_fig,
        show=args.show,
    )


if __name__ == "__main__":
    main()
