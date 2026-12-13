import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from PIL import Image, ImageEnhance, ImageFilter
import torch
from torchvision import transforms

from src.config import CLASS_NAMES, HARD_TEST_DIR, TEST_DIR


def generate_hard_dataset(
    input_base: Path = Path(TEST_DIR),
    output_base: Path = Path(HARD_TEST_DIR),
):
    """Create blurred, contrast-reduced, noisy test PNGs clamped to [0, 1]."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x + 0.06 * torch.randn_like(x)),
    ])
    to_pil = transforms.ToPILImage()

    for cls in CLASS_NAMES:
        in_folder = input_base / cls
        out_folder = output_base / cls
        out_folder.mkdir(parents=True, exist_ok=True)

        for file_name in sorted(os.listdir(in_folder)):
            if not file_name.endswith(".png"):
                continue
            with Image.open(in_folder / file_name) as img:
                blurred = img.filter(ImageFilter.GaussianBlur(radius=1))
                low_contrast = ImageEnhance.Contrast(blurred).enhance(0.7)
                tensor = torch.clamp(transform(low_contrast), 0.0, 1.0)
            to_pil(tensor).save(out_folder / file_name)

    print("\nHard test dataset generated.")


if __name__ == "__main__":
    generate_hard_dataset()
