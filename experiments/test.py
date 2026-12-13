from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn as nn
import torch.optim as optim

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    LEARNING_RATE,
    NUM_EPOCHS,
    TEST_DIR,
    TRAIN_DIR,
)
from src.dataloader import build_dataloaders
from src.model import BearingCNN


def main(show: bool = True):
    """Standalone train/eval experiment with deterministic test transform (no test noise)."""
    train_dataset, test_dataset, train_loader, test_loader = build_dataloaders(
        train_dir=TRAIN_DIR,
        test_dir=TEST_DIR,
        batch_size=BATCH_SIZE,
    )

    print(train_dataset.class_to_idx)
    print("Train images:", len(train_dataset))
    print("Test images:", len(test_dataset))

    device = torch.device("cpu")
    model = BearingCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / len(train_loader)
        accuracy = 100 * correct / total
        print(
            f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
            f"Loss: {epoch_loss:.4f} "
            f"Accuracy: {accuracy:.2f}%"
        )

    model.eval()
    all_labels = []
    all_predictions = []
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    test_accuracy = 100 * correct / total
    print(f"\nTest Accuracy: {test_accuracy:.2f}%")

    cm = confusion_matrix(all_labels, all_predictions)
    fig = plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    if show:
        plt.show()
    plt.close(fig)

    print("\nClassification Report:\n")
    print(
        classification_report(
            all_labels,
            all_predictions,
            target_names=CLASS_NAMES,
        )
    )


if __name__ == "__main__":
    main()
