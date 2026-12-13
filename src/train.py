from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim

from src.config import LEARNING_RATE, MODEL_SAVE_PATH, NUM_EPOCHS, TEST_DIR, TRAIN_DIR
from src.dataloader import build_dataloaders
from src.model import BearingCNN


def train(
    train_dir: str = TRAIN_DIR,
    test_dir: str = TEST_DIR,
    model_save_path: str = MODEL_SAVE_PATH,
    num_epochs: int = NUM_EPOCHS,
    learning_rate: float = LEARNING_RATE,
):
    """Train BearingCNN on spectrogram datasets and save state_dict."""
    device = torch.device("cpu")
    _, _, train_loader, _ = build_dataloaders(train_dir=train_dir, test_dir=test_dir)

    model = BearingCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(num_epochs):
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
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Loss: {epoch_loss:.4f} "
            f"Accuracy: {accuracy:.2f}%"
        )

    torch.save(model.state_dict(), model_save_path)
    print("\nModel saved successfully.")


if __name__ == "__main__":
    train()
