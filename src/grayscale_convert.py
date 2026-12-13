import argparse
import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from PIL import Image

from src.config import CLASS_NAMES, CLEAN_GRAY_DIR, CLEAN_SPECTROGRAM_DIR


def convert_to_grayscale(
    input_base: Path = CLEAN_SPECTROGRAM_DIR,
    output_base: Path = CLEAN_GRAY_DIR,
    splits: tuple[str, ...] = ("train", "test"),
    classes: tuple[str, ...] = tuple(CLASS_NAMES),
):
    """Convert RGB spectrogram PNGs under input_base to single-channel grayscale PNGs."""
    input_base = Path(input_base)
    output_base = Path(output_base)
    counts = {split: {cls: 0 for cls in classes} for split in splits}

    for split in splits:
        for cls in classes:
            in_dir = input_base / split / cls
            out_dir = output_base / split / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            if not in_dir.exists():
                continue

            for file_name in sorted(os.listdir(in_dir)):
                if not file_name.endswith(".png"):
                    continue
                with Image.open(in_dir / file_name) as img:
                    img.convert("L").save(out_dir / file_name)
                counts[split][cls] += 1

    print("\nGrayscale conversion complete.")
    return counts


def main():
    parser = argparse.ArgumentParser(description="Convert spectrogram PNGs to grayscale.")
    parser.add_argument("--input-dir", default=str(CLEAN_SPECTROGRAM_DIR))
    parser.add_argument("--output-dir", default=str(CLEAN_GRAY_DIR))
    args = parser.parse_args()
    convert_to_grayscale(input_base=Path(args.input_dir), output_base=Path(args.output_dir))


if __name__ == "__main__":
    main()
