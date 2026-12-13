from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib.pyplot as plt
from PIL import Image

from src.config import IMS_1ST_TEST_DIR, TRAIN_DIR
from src.ims_adapter import generate_ims_spectrogram


def main():
    train_root = Path(TRAIN_DIR)
    with Image.open(train_root / "normal" / "normal_00001.png") as im:
        cwru_normal = im.copy()
    with Image.open(train_root / "inner" / "inner_00001.png") as im:
        cwru_inner = im.copy()
    with Image.open(train_root / "ball" / "ball_00001.png") as im:
        cwru_ball = im.copy()

    ims_file = IMS_1ST_TEST_DIR / "2003.11.25.23.39.56"
    ims_normal = generate_ims_spectrogram(file_path=ims_file, channel=0)
    ims_inner = generate_ims_spectrogram(file_path=ims_file, channel=4)
    ims_ball = generate_ims_spectrogram(file_path=ims_file, channel=6)

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes[0, 0].imshow(cwru_normal)
    axes[0, 0].set_title("CWRU Normal")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cwru_inner)
    axes[0, 1].set_title("CWRU Inner")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(cwru_ball)
    axes[0, 2].set_title("CWRU Ball")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(ims_normal)
    axes[1, 0].set_title("IMS Bearing 1")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(ims_inner)
    axes[1, 1].set_title("IMS Bearing 3")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(ims_ball)
    axes[1, 2].set_title("IMS Bearing 4")
    axes[1, 2].axis("off")

    plt.tight_layout()
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
