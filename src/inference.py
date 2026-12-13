import os
from pathlib import Path
import random
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
from PIL import Image

from src.config import (
    CLASS_NAMES,
    HARD_TEST_DIR,
    MEDIUM_TEST_DIR,
    MODEL_SAVE_PATH,
    TEST_DIR,
)
from src.dataloader import get_test_transform
from src.model import BearingCNN


def run_random_inference(
    test_type: str = "hard",
    num_tests: int = 10,
    model_path: str = MODEL_SAVE_PATH,
):
    """Run random-sample CNN inference on easy, medium, or hard PNG test sets."""
    device = torch.device("cpu")
    model = BearingCNN().to(device)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )
    model.eval()
    print("\nModel loaded successfully.")

    transform = get_test_transform()

    if test_type == "easy":
        base_path = TEST_DIR
    elif test_type == "medium":
        base_path = MEDIUM_TEST_DIR
    elif test_type == "hard":
        base_path = HARD_TEST_DIR
    else:
        raise ValueError("Invalid test type. Expected 'easy', 'medium', or 'hard'.")

    print("\n==============================")
    print(f"RANDOM {test_type.upper()} TESTING")
    print("==============================")

    correct = 0
    for i in range(num_tests):
        true_class = random.choice(CLASS_NAMES)
        class_folder = os.path.join(base_path, true_class)
        image_name = random.choice(os.listdir(class_folder))
        image_path = os.path.join(class_folder, image_name)

        with Image.open(image_path) as img:
            tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        predicted_class = CLASS_NAMES[predicted.item()]
        confidence_score = confidence.item() * 100
        is_correct = predicted_class == true_class
        if is_correct:
            correct += 1

        print(f"\nTest {i + 1}")
        print(f"Image: {image_name}")
        print(f"Actual: {true_class}")
        print(f"Predicted: {predicted_class}")
        print(f"Confidence: {confidence_score:.2f}%")
        print(f"Correct: {is_correct}")

    accuracy = (correct / num_tests) * 100
    print("\n==============================")
    print("FINAL RANDOM TEST RESULTS")
    print("==============================")
    print(f"Correct Predictions: {correct}/{num_tests}")
    print(f"Accuracy: {accuracy:.2f}%")
    print("==============================")


if __name__ == "__main__":
    run_random_inference()
