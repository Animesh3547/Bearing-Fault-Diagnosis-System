# Bearing Fault Diagnosis CNN: Failure-Mode Audit & Controlled Ablations

[![Python](https://img.shields.io/badge/Python-3.10-blue)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2B-red)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

**A forensic reliability audit of a "100% accurate" CWRU bearing spectrogram CNN — diagnosing coordinate memorization, preprocessing failure modes, physical CWRU → IMS domain shift, and direct-tensor GAP-CNN ablations.**

> **Full Technical Report:** Read the complete failure-mode audit with all tables, Grad-CAM maps, and Engineering Decision Record in **[docs/REPORT.md](docs/REPORT.md)** or the typeset IEEE-style PDF **[docs/REPORT.pdf](docs/REPORT.pdf)** ([LaTeX source](docs/REPORT.tex)).

---

## Executive Audit Summary

The original `4.20M`-parameter 2D STFT-CNN (`models/bearing_cnn.pth`) achieved **100.00% accuracy** (`1.0000` MCC) on unseen `3 HP` CWRU test recordings, yet failed completely in zero-shot evaluation on University of Cincinnati IMS run-to-failure bearings (**0/30** correct target fault detections on both Bearing 3 and Bearing 4 at **91.39%–99.30%** mean softmax confidence). Forensic probing revealed that the legacy CNN ignored time-axis impact periodicity (**100.00% ± 0.00%** survival under full time-column scrambling) and operated as a 1D vertical rig-resonance brightness lookup table.

| Model / Variant | Params (`%` Cut) | CWRU 3 HP Clean (`n=117`) | Gain Flips (`0.01×→100×`) | Raw `0 dB` SNR MCC | Worst Shift Acc | Time-Perm Acc | OOD Noise `>0.80` Alarm | IMS Zero-Shot (`B3 GT inner` / `B4 GT ball`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Frozen Legacy (`BearingCNN`, PNG)** | `4,199,748` (`0%`) | `100.00%` (`1.0000` MCC) | `3 / 4` (`L1 = 1.5261`) | `0.5511` (`55.56%`) | `38.46%` (`ECE 0.54`) | `100.00%` | `100.0%` (`99.47%`) | `B3: 0/30 inner` (`91.4%`); `B4: 0/30 ball` (`99.3%`) |
| **Ablation A (`Log-STFT GAP`)** | **`23,668`** (`-99.44%`) | **`100.00 ± 0.00%`** | **`0 / 4` (`L1 = 0.0000`)** | `0.1599 ± 0.0686` | **`96.30 ± 5.24%`** | `100.00%` | `100.0%` (`100.0%`) | `B3: 29–30/30 inner`*; `B4: 1–5/30 ball` |
| **Ablation B (`+Physics Aug`)** | `23,668` (`-99.44%`) | `92.88 ± 9.47%` | **`0 / 4` (`L1 = 0.0000`)** | `0.3379 ± 0.1396` | `85.19 ± 9.88%` | `92.14%` | `100.0%` (`99.99%`) | `B3: 24–29/30 inner`*; `B4: 5–19/30 ball` |
| **Ablation C (`Hilbert Env 0–600 Hz`)** | `23,668` (`-99.44%`) | `84.33 ± 6.33%` | **`0 / 4` (`L1 = 0.0000`)** | **`0.5823 ± 0.0350`** | `60.40 ± 6.78%` | `81.65%` | `100.0%` (`99.94%`) | `B3: 0/30 inner` (`30 ball`); `B4: 25–26/30 ball` |

*\*Note: Ablation A/B predict `inner` on IMS Bearing 3 even on the earliest healthy 2003-10-22 snapshots (`>91%` conf), confirming fixed spectral-template bias rather than degradation tracking. In contrast, simple physical **raw RMS** tracked IMS wear monotonically (Spearman $\rho = +0.8950$ on Bearing 3; $\rho = +0.8318$ on Bearing 4).*

---

## 1. Dataset Integrity & Naive Bugs Resolved

Before diagnosing the model, all 29 CWRU `.mat` files (`datasets/cwru/`) were locked into a verified split manifest ([configs/cwru_split_manifest.json](configs/cwru_split_manifest.json)) enforced by [src/generate_dataset.py](src/generate_dataset.py):

- **Strict File-Level & Cross-Load Split:** `21` train `.mat` files at `0, 1, 2 HP` (`312` 1-second windows, `78/class`) vs. `8` test `.mat` files at unseen `3 HP` (`117` windows: `26 ball, 26 inner, 26 normal, 39 outer`). Zero train/test file or `mat_key` leakage.
- **Silent `Normal_2hp.mat` Duplication Fixed:** `Normal_2hp.mat` contains both `X098_DE_time` (1 HP) and `X099_DE_time` (2 HP); legacy substring matching duplicated `Normal_1hp.mat`. Manifest locks `X099_DE_time`.
- **Reconciled Missing Outer-Race Test File:** Legacy `datasets/processed/` held `104` test PNGs (`26` outer); manifest regeneration into `datasets/processed_clean/` includes all 3 `test/outer/` `.mat` files (`117` test windows).
- **Fixed Swapped IMS Class Mapping & App Drift:** Fixed `{0: Normal, 2: Ball}` swap in [experiments/ims_temporal_test.py](experiments/ims_temporal_test.py) to match `ImageFolder` order in [src/config.py](src/config.py) (`['ball', 'inner', 'normal', 'outer']`), aligned [app/streamlit_app.py](app/streamlit_app.py) to `np.log(Sxx + 1e-10)` + `"DE_time"` + `io.BytesIO`, and removed test-time Gaussian noise from [experiments/test.py](experiments/test.py).

---

## 2. Legacy CNN Forensic Breakdown

Probing `models/bearing_cnn.pth` ([experiments/phase2_5_cnn_forensics.py](experiments/phase2_5_cnn_forensics.py)) exposed why `100.00%` CWRU accuracy did not generalize:

- **99.87% Spatial Memorization Head:** `4,194,432` of `4,199,748` parameters sit in `classifier.1` (`Flatten(32768) → Linear(128)`), with `47/128` dead `fc1` neurons and a **`95.23×` frequency-to-time weight variance ratio** (`0.013739` vs. `0.000144`).
- **Time-Scramble Invariance:** Permuting all 128 time columns across 5 seeds leaves accuracy at **`100.00% ± 0.00%`** (`MCC 1.0000`), while permuting frequency rows collapses accuracy to **`24.27% ± 9.06%`**.
- **Single-Band & Shift Brittleness:** Occluding `1.5–3.0 kHz` drops accuracy by **`-44.44%`** (`outer` recall `0%`); shifting vertically by `-8 / -16 px` (`-375 / -750 Hz`) drops accuracy to **`38.46%`** at `92–94%` confidence (`ECE 0.54–0.57`).
- **Gain-Scaling Flips & Closed-World OOD Hazard:** Scaling unseen CWRU test waveforms `0.01× → 100×` flips **`3/4`** class predictions (`L1 = 1.5261`) due to `log(Sxx + 1e-10)` + Matplotlib auto-`clim`. Dead sensors (`zeros`) predict `normal` (`98.28%`), `1000 Hz` sines predict `normal` (`100.00%`), and `20/20` Gaussian white-noise draws trigger `inner` fault alarms at `99.47%` mean confidence.

<p align="center">
  <img src="docs/figures/audit/phase2_5_internal_mechanics.png" width="49%" alt="Legacy CNN Internal Mechanics">
  <img src="docs/figures/audit/phase2_5_shift_occlusion.png" width="49%" alt="Legacy CNN Occlusion and Vertical Shift Stress">
</p>

---

## 3. Cross-Domain Failure & Direct-Tensor Ablations

Raw signal inspection ([experiments/phase3_domain_shift.py](experiments/phase3_domain_shift.py)) and 3-seed direct-tensor ablations ([experiments/phase3_ablations.py](experiments/phase3_ablations.py), seeds `[42, 123, 999]`, **zero PNG rendering**) established the exact physical domain gap and controlled fixes:

- **Kinematic & Noise-Floor Mismatch:** IMS Rexnord `ZA-2115` (`2000 RPM`, `20 kHz` native) shifts theoretical fault frequencies **`1.90×–2.29×`** higher in Hz than CWRU SKF `6205-2RS` (`BPFO: 236.3 vs. 103.4–107.4 Hz`; `BPFI: 297.0 vs. 156.1–162.2 Hz`), shifts spectral centroids `+724–852 Hz` upward, raises the `4.5–6.0 kHz` energy share `25×–85×` (`34.27%` on IMS B3 vs. `0.40%` on CWRU), and raises the noise floor by `+15.5 to +22.2 dB`.
- **What Direct Tensors + GAP Fixed (Ablation A):** Replacing PNGs and `Flatten(32768)` with unit-RMS relative-dB `float32` tensors and a `23,668`-parameter GAP-CNN eliminated gain flips (**`3/4 → 0/4`**, `L1 = 0.0000`), raised worst-shift accuracy (`38.46% → 96.30%`), and raised worst-occlusion accuracy (`55.56% → 92.31%`).
- **What Physics Augmentation & Hilbert Envelopes Changed (Ablations B & C):** Raw AWGN/speed-warp/SpecAugment augmentation (B) raised `5 dB` SNR MCC (`0.3282 → 0.8918`) at the cost of seed variance (`92.88 ± 9.47%` clean). Focusing on `0–600 Hz` squared Hilbert envelopes (C) achieved the highest severe-noise MCC (`0.5823` at `0 dB`), but struggled on near-Gaussian `3 HP` ball faults (`kurtosis = 2.997`) and cannot separate unmodulated sines from dead sensors without an RMS/health gate.

<p align="center">
  <img src="docs/figures/audit/phase3_domain_shift.png" width="49%" alt="CWRU vs IMS Physical Domain Shift">
  <img src="docs/figures/audit/phase3_ablation_robustness.png" width="49%" alt="Ablation Robustness Comparison">
</p>

---

## 4. Engineering Decisions & Portfolio Arc (`BEAM` & `Hybrid Grey-Box`)

Every major design choice in this audit is documented in full in [docs/REPORT.md](docs/REPORT.md#v-formal-engineering-decision-record-edr):

1. **Abandon Matplotlib PNGs for Direct `float32` Tensors** — eliminates 8-bit quantization and auto-`clim` energy distortion while logging raw RMS in parallel.
2. **Preserve Scarce Single-Rig Training Data (`21` CWRU Files)** — faithfully reflects industrial fault-data scarcity instead of masking failure modes behind multi-machine benchmarks.
3. **Right-Size Capacity (`4.20M → 23.7k` via GAP-CNN)** — outperforms deeper vision backbones on small data while eliminating dense coordinate memorization.
4. **Treat Single-Rig Augmentation as a Bounded Robustness Probe** — improves in-domain noise tolerance without falsely claiming cross-machine invariance.
5. **Stop at Diagnostic Audit (Portfolio Bridge):**
   - **Project 1 (This Repo):** Empirical proof of why closed-world supervised 2D STFT-CNNs fail under physical shift, gain variance, and OOD noise.
   - **Project 2 (`BEAM`):** Unsupervised physics-first healthy-baseline monitoring designed around non-stationary degradation tracking rather than closed-world fault labels.
   - **Project 3 (`Hybrid Grey-Box`):** Combines order-normalized envelope physics, broadband spectral/RMS features, lightweight ML, and mandatory upstream signal-health/OOD gating.

---

## 5. Reproducible Quickstart

All commands run cleanly from the repository root using `PROJECT_ROOT`-relative paths:

```bash
git clone https://github.com/Animesh3547/Bearing-Fault-Diagnosis-System.git
cd Bearing-Fault-Diagnosis-System

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### Run Verification, Forensics & Ablations (Requires Local CWRU/IMS Datasets)
```bash
# 1. Verify 29-file CWRU manifest and generate clean PNG split (datasets/processed_clean/)
python src/generate_dataset.py
python src/grayscale_convert.py

# 2. Evaluate legacy checkpoint on 117 unseen 3 HP windows
python src/evaluate.py --test-dir datasets/processed_clean/dataset_gray/test

# 3. Run Phase 2.5 CNN forensics (writes to outputs/phase2_5/)
python experiments/phase2_5_cnn_forensics.py

# 4. Run Phase 3 CWRU -> IMS physical domain-shift audit & 3-seed ablations (writes to outputs/phase3/)
python experiments/phase3_domain_shift.py
python experiments/phase3_ablations.py

# 5. Run corrected IMS 30-file cross-domain evaluation
python experiments/ims_temporal_test.py
```

### Launch Legacy Diagnostic Demo App
> `app/streamlit_app.py` is maintained as a cleaned diagnostic demo for the frozen legacy checkpoint (`models/bearing_cnn.pth`), updated with `np.log(Sxx + 1e-10)`, `"DE_time"` matching, and in-memory `io.BytesIO` rendering.

```bash
streamlit run app/streamlit_app.py
```

---

## 6. Repository Structure

```text
Bearing-Fault-Diagnosis-System/
├── app/
│   └── streamlit_app.py                  # Cleaned legacy-checkpoint Streamlit demo
├── configs/
│   └── cwru_split_manifest.json          # 29-file CWRU split & mat_key integrity manifest
├── docs/
│   ├── REPORT.md                         # Full engineering failure-mode audit (Markdown)
│   ├── REPORT.pdf                        # Typeset IEEE-style audit report (Tectonic PDF)
│   ├── REPORT.tex                        # Synchronized LaTeX source for REPORT.pdf
│   └── figures/
│       ├── audit/                        # Curated Phase 2.5 & Phase 3 PNG figures
│       ├── screenshots/                  # Dashboard & inference screenshots
│       └── system_architecture.svg       # System architecture diagram
├── experiments/
│   ├── compare_domains.py                # CWRU vs IMS visual spectrogram comparison
│   ├── generate_hard_test.py             # Blur + contrast + noise test PNG generator
│   ├── generate_medium_test.py           # Noise test PNG generator
│   ├── ims_temporal_test.py              # Corrected IMS 30-file true-mapping evaluation
│   ├── phase2_5_cnn_forensics.py         # Probes 1-5 (mechanics, Grad-CAM, stress, OOD)
│   ├── phase3_ablations.py               # Direct-tensor GAP-CNN ablations A, B, C (3 seeds)
│   ├── phase3_domain_shift.py            # CWRU vs IMS kinematics & spectral shift audit
│   ├── test.py                           # Standalone train/eval experiment script
│   └── test_ims_adapter.py               # Single-file IMS adapter visual check
├── models/
│   └── bearing_cnn.pth                   # Frozen legacy 4.20M-param baseline checkpoint
├── src/
│   ├── __init__.py
│   ├── config.py                         # Centralized PROJECT_ROOT paths & constants
│   ├── dataloader.py                     # On-demand DataLoaders & clamped transforms
│   ├── evaluate.py                       # Unseen test evaluation & confusion matrix
│   ├── generate_dataset.py               # Manifest-verified CWRU spectrogram generator
│   ├── grayscale_convert.py              # Grayscale PNG conversion
│   ├── ims_adapter.py                    # IMS 20k -> 12k resampling spectrogram helper
│   ├── inference.py                      # Random sample test CLI
│   ├── model.py                          # Legacy BearingCNN definition
│   └── train.py                          # Legacy training entrypoint
├── requirements.txt                      # Verified Python dependencies
├── LICENSE                               # MIT License
└── .gitignore                            # Excludes datasets/, outputs/, others/, caches, stray PDFs
```

## License

Licensed under the [MIT License](LICENSE).
