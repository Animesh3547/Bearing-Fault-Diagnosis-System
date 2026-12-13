import io
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import resample, spectrogram

from src.config import FS as TARGET_FS, IMS_FS, NOVERLAP, NPERSEG, WINDOW_SIZE


def generate_ims_spectrogram(file_path, channel: int = 4):
    """Load an IMS ASCII segment, resample 20 kHz -> 12 kHz, and render STFT PNG."""
    data = pd.read_csv(file_path, sep="\t", header=None)
    signal = data[channel].values

    target_length = int(len(signal) * TARGET_FS / IMS_FS)
    signal = resample(signal, target_length)
    signal = signal[:WINDOW_SIZE]

    frequencies, times, Sxx = spectrogram(
        signal,
        fs=TARGET_FS,
        nperseg=NPERSEG,
        noverlap=NOVERLAP,
    )
    Sxx = np.log(Sxx + 1e-10)

    fig = plt.figure(figsize=(4, 4))
    plt.pcolormesh(times, frequencies, Sxx, shading="gouraud")
    plt.axis("off")
    plt.tight_layout()

    buffer = io.BytesIO()
    plt.savefig(buffer, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)

    buffer.seek(0)
    with Image.open(buffer) as img:
        return img.copy()
