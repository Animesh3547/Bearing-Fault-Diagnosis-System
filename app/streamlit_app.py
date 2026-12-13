import io
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.signal import spectrogram
import scipy.io as sio
import streamlit as st
import torch

from src.config import (
    CLASS_NAMES,
    FS,
    MODEL_SAVE_PATH,
    NOVERLAP,
    NPERSEG,
    WINDOW_SIZE,
)
from src.dataloader import get_test_transform
from src.model import BearingCNN


@st.cache_resource
def load_model():
    """Load trained BearingCNN weights once on CPU."""
    device = torch.device("cpu")
    model = BearingCNN().to(device)
    model.load_state_dict(
        torch.load(MODEL_SAVE_PATH, map_location=device, weights_only=True)
    )
    model.eval()
    return model, device


def main():
    st.set_page_config(
        page_title="Bearing Fault Diagnosis",
        page_icon="⚙️",
        layout="wide",
    )

    model, device = load_model()
    transform = get_test_transform()

    st.title("Bearing Fault Diagnosis & Predictive Maintenance System")
    st.markdown("""
Vibration-based fault diagnosis using:

- STFT Spectrogram Analysis
- CNN-Based Classification
- Predictive Maintenance Concepts
- Cross-Domain Robustness Evaluation
""")
    st.divider()

    st.sidebar.header("System Configuration")
    uploaded_file = st.sidebar.file_uploader(
        "Upload .mat vibration signal",
        type=["mat"],
    )
    st.sidebar.markdown("---")
    st.sidebar.subheader("Model Information")
    st.sidebar.info("""
Model: CNN

Input:
128 × 128 Grayscale Spectrogram

Classes:
- Ball Fault
- Inner Race
- Normal
- Outer Race
""")
    st.sidebar.markdown("---")
    st.sidebar.warning("""
Recommended Input:

- 12 kHz vibration signals
- Similar preprocessing conditions
- CWRU-like signal characteristics
""")

    st.header("Signal Information")
    signal_col1, signal_col2 = st.columns(2)
    with signal_col1:
        st.metric(label="Sampling Frequency", value=f"{FS // 1000} kHz")
    with signal_col2:
        st.metric(label="Window Size", value=str(WINDOW_SIZE))
    st.divider()

    signal_key = None
    times = None
    frequencies = None
    Sxx_log = None

    if uploaded_file is not None:
        mat_data = sio.loadmat(uploaded_file)

        for key in mat_data.keys():
            if "DE_time" in key:
                signal_key = key
                break

        if signal_key is None:
            st.error("Could not find DE_time vibration signal inside uploaded .mat file.")
        else:
            signal = mat_data[signal_key].flatten()
            st.write(f"Loaded Signal Key: {signal_key}")
            st.write(f"Signal Length: {len(signal)} samples")

            signal_window = signal[:WINDOW_SIZE]
            frequencies, times, Sxx = spectrogram(
                signal_window,
                fs=FS,
                nperseg=NPERSEG,
                noverlap=NOVERLAP,
            )
            Sxx_log = np.log(Sxx + 1e-10)

            signal_col, spec_col = st.columns(2)
            with signal_col:
                st.subheader("Raw Vibration Signal")
                fig, ax = plt.subplots(figsize=(6, 3))
                ax.plot(signal_window)
                ax.set_xlabel("Samples")
                ax.set_ylabel("Amplitude")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with spec_col:
                st.subheader("STFT Spectrogram")
                fig2, ax2 = plt.subplots(figsize=(6, 3))
                ax2.pcolormesh(times, frequencies, Sxx_log, shading="gouraud")
                ax2.set_xlabel("Time")
                ax2.set_ylabel("Frequency")
                fig2.tight_layout()
                st.pyplot(fig2)
                plt.close(fig2)
    else:
        st.info("Upload a .mat file to visualize vibration signal and spectrogram.")

    st.divider()
    st.header("Fault Prediction")

    if uploaded_file is not None and signal_key is not None:
        fig3, ax3 = plt.subplots(figsize=(4, 4))
        ax3.pcolormesh(times, frequencies, Sxx_log, shading="gouraud")
        ax3.axis("off")
        fig3.tight_layout()

        buffer = io.BytesIO()
        fig3.savefig(buffer, format="png", bbox_inches="tight", pad_inches=0)
        plt.close(fig3)
        buffer.seek(0)

        with Image.open(buffer) as img:
            tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        predicted_class = CLASS_NAMES[predicted.item()]
        confidence_score = confidence.item() * 100

        pred_col1, pred_col2 = st.columns(2)
        with pred_col1:
            st.metric(label="Predicted Fault", value=predicted_class)
        with pred_col2:
            st.metric(label="Confidence", value=f"{confidence_score:.2f}%")

        st.subheader("Class Probabilities")
        for i, class_name in enumerate(CLASS_NAMES):
            prob = probabilities[0][i].item() * 100
            st.progress(min(max(int(prob), 0), 100))
            st.write(f"{class_name}: {prob:.2f}%")
    else:
        st.info("Upload signal to run CNN inference.")

    st.divider()
    with st.expander("Technical Details"):
        st.markdown("""
### Signal Processing

- Sliding-window segmentation
- STFT spectrogram generation
- Log scaling (`np.log(Sxx + 1e-10)`)
- Grayscale preprocessing

### CNN Pipeline

- Convolutional feature extraction
- Spectrogram texture learning
- Multi-class fault classification

### Evaluation

- Same-domain testing
- Noise robustness analysis
- Cross-domain IMS validation
""")

    st.markdown("---")
    st.caption(
        "Model trained primarily on CWRU bearing dataset. "
        "Cross-domain industrial generalization remains an active research challenge."
    )


if __name__ == "__main__":
    main()
