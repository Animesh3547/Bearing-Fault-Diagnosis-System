from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib.pyplot as plt

from src.config import IMS_1ST_TEST_DIR
from src.ims_adapter import generate_ims_spectrogram


def main():
    file_path = IMS_1ST_TEST_DIR / "2003.11.25.12.27.32"
    image = generate_ims_spectrogram(file_path=file_path, channel=4)

    fig = plt.figure(figsize=(6, 6))
    plt.imshow(image)
    plt.axis("off")
    plt.title("IMS Generated Spectrogram")
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
