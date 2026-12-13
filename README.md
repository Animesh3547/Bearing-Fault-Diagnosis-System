# Bearing Fault Diagnosis CNN: Failure-Mode Audit & Controlled Ablations

[![Python](https://img.shields.io/badge/Python-3.10-334E68?style=flat-square)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2B-334E68?style=flat-square)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-334E68?style=flat-square)](LICENSE)
[![Report](https://img.shields.io/badge/Report-Technical%20PDF-334E68?style=flat-square)](docs/REPORT.pdf)

**A forensic reliability audit of a "100% accurate" CWRU bearing spectrogram CNN — diagnosing coordinate memorization, preprocessing failure modes, physical CWRU → IMS domain shift, and two controlled physics-augmented direct-tensor GAP-CNN ablations.**

> **Full Technical Report:** Read the complete failure-mode audit with all verified tables, Grad-CAM maps, and Engineering Decision Record in **[docs/REPORT.md](docs/REPORT.md)** or the **11-page IEEE-formatted PDF [docs/REPORT.pdf](docs/REPORT.pdf)** ([LaTeX source](docs/REPORT.tex)).

---

## Executive Audit Summary

The original `4.20M`-parameter 2D STFT-CNN (`models/bearing_cnn.pth`) achieved **100.00% accuracy** (`1.0000` MCC) on unseen `3 HP` CWRU test recordings (`n = 117`), yet relied on CWRU's fixed vertical rig resonances as a 1D frequency-band brightness lookup table (**100.00% ± 0.00%** survival under full time-column scrambling). Replacing Matplotlib PNG rendering with unit-RMS `float32` tensors, applying standard physics-aware augmentation, and shrinking capacity by **99.44%** (`23,668`-parameter `CompactGAPCNN`) eliminated gain-scaling flips (**3/4 → 0/4**) and vertical-shift collapse while exposing physical cross-machine boundaries:

| Model / Variant (`n = 117` CWRU 3 HP unless noted) | Params (`%` Cut) | Clean 3 HP Acc / MCC | Gain Flips (`0.01×→100×`) | Raw `5 dB` SNR MCC | Raw `0 dB` SNR MCC | Worst Shift Acc | OOD Noise `>0.80` Alarm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Frozen Legacy (`BearingCNN`, PNG)** | `4,199,748` (`0%`) | **100.00% / 1.0000** | `3 / 4` (`L1 = 1.5261`) | `0.9450` (`95.73%`) | `0.5511` (`55.56%`) | `38.46%` (`ECE 0.54`) | `100.0%` (`99.47%` conf) |
| **Ablation A (`Log-STFT + Phys Aug`)** | **23,668** (`-99.44%`) | `92.88 ± 9.47%` / `0.9138` | **0.0 / 4** (`L1 = 0.0000`) | **0.8918 ± 0.1228** | `0.3379 ± 0.1396` | **85.19 ± 9.88%** | `100.0%` (`99.99%` conf) |
| **Ablation B (`Hilbert Env + Phys Aug`)** | **23,668** (`-99.44%`) | `84.33 ± 6.33%` / `0.8158` | **0.0 / 4** (`L1 = 0.0000`) | `0.7495 ± 0.0450` | **0.5823 ± 0.0350** | `60.40 ± 6.78%` | `100.0%` (`99.94%` conf) |

> **IMS Cross-Domain Reality Check & CWRU Synthetic-Dataset Bias:** CWRU's `100.00%` lab score comes from an artificially clean single-rig benchmark (stationary EDM-cut slots `0.007–0.021 in`, discrete loads, quiet `-90.46 dB` noise floor). Evaluated zero-shot on NASA/IMS run-to-failure bearings (`Rexnord ZA-2115`, natural subsurface spalling), the Frozen Legacy CNN scores **0/30 target-fault matches** on both Bearing 3 (`inner`) and Bearing 4 (`ball`), while IMS shifts fault frequencies **1.90×–2.29×** higher in Hz and raises the broadband noise floor by **+15.5 to +22.2 dB**. Across the 30 IMS snapshots, simple physical **raw RMS** tracks degradation monotonically (Spearman $\rho = +0.8950$ B3, $+0.8318$ B4), whereas supervised CNNs misclassify healthy early files at `>90%` confidence—proving that dataset realism governs diagnostic validity far more than lab accuracy metrics.

<p align="center">
  <img src="docs/figures/audit/audit_pipeline_overview.png" width="100%" alt="End-to-End Audit and Direct-Tensor Ablation Architecture">
</p>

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

- **99.87% Spatial Memorization Head:** `4,194,432` of `4,199,748` parameters sit in `classifier.1` (`Flatten(32768) → Linear(128)`), with `47/128` dead `fc1` neurons and a **95.23× frequency-to-time weight variance ratio** (`0.013739` vs. `0.000144`).
- **Time-Scramble Invariance:** Permuting all 128 time columns across 5 seeds leaves accuracy at **100.00% ± 0.00%** (`MCC 1.0000`), while permuting frequency rows collapses accuracy to **24.27% ± 9.06%**.
- **Single-Band & Shift Brittleness:** Occluding `1.5–3.0 kHz` drops accuracy by **-44.44%** (`outer` recall `0%`); shifting vertically by `-8 / -16 px` (`-375 / -750 Hz`) drops accuracy to **38.46%** at `92–94%` confidence (`ECE 0.54–0.57`).
- **Gain-Scaling Flips & Closed-World OOD Hazard:** Scaling unseen CWRU test waveforms `0.01× → 100×` flips **3/4 class predictions** (`L1 = 1.5261`) due to `log(Sxx + 1e-10)` + Matplotlib auto-`clim`. Dead sensors (`zeros`) predict `normal` (`98.28%`), `1000 Hz` sines predict `normal` (`100.00%`), and `20/20` Gaussian white-noise draws trigger `inner` fault alarms at `99.47%` mean confidence.

<p align="center">
  <img src="docs/figures/audit/phase2_5_internal_mechanics.png" width="49%" alt="Legacy CNN Internal Mechanics">
  <img src="docs/figures/audit/phase2_5_shift_occlusion.png" width="49%" alt="Legacy CNN Occlusion and Vertical Shift Stress">
</p>

---

## 3. Cross-Domain Failure & Direct-Tensor Ablations

Raw signal profiling ([experiments/phase3_domain_shift.py](experiments/phase3_domain_shift.py)) and 3-seed physics-augmented direct-tensor ablations ([experiments/phase3_ablations.py](experiments/phase3_ablations.py), seeds `[42, 123, 999]`, **zero PNG rendering**) established the physical domain gap and representation trade-offs:

- **Kinematic & Noise-Floor Mismatch:** IMS Rexnord `ZA-2115` (`2000 RPM`, `20 kHz` native) shifts fault frequencies **1.90×–2.29×** higher in Hz than CWRU SKF `6205-2RS` (`BPFO: 236.3 vs. 103.4–107.4 Hz`; `BPFI: 297.0 vs. 156.1–162.2 Hz`), shifts spectral centroids `+724–852 Hz` upward, raises `4.5–6.0 kHz` energy share `25×–85×`, and raises the broadband noise floor by `+15.5 to +22.2 dB`.
- **Ablation A (`Log-STFT + Phys Aug`, `23,668` params):** Replacing PNGs and `Flatten(32768)` with unit-RMS relative-dB `float32` tensors + `CompactGAPCNN` eliminated gain flips (**3/4 → 0/4**, `L1 = 0.0000`), lifted worst-shift accuracy (`38.46% → 85.19%`), and held `5 dB` raw-SNR MCC at **0.8918** (though heavy `±10%` speed-warp & `5–20 dB` AWGN increased clean seed variance: `92.88 ± 9.47%`).
- **Ablation B (`Hilbert Env 0–600 Hz + Phys Aug`, `23,668` params):** Focusing on `0–600 Hz` squared Hilbert envelope spectra achieved the highest extreme-noise resilience (**0.5823 MCC** at `0 dB`), but struggled on near-Gaussian `3 HP` ball faults (`kurtosis = 2.997`, `84.33 ± 6.33%` clean) and cannot separate unmodulated sines from dead sensors without an RMS/health gate.

<p align="center">
  <img src="docs/figures/audit/phase3_domain_shift.png" width="49%" alt="CWRU vs IMS Physical Domain Shift">
  <img src="docs/figures/audit/phase3_ablation_robustness.png" width="49%" alt="Ablation Robustness Comparison">
</p>

---

## 4. Engineering Decisions & Portfolio Bridge

Every major design choice is documented in full in [docs/REPORT.md](docs/REPORT.md#v-formal-engineering-decision-record-edr):

1. **Abandon Matplotlib PNGs for Direct `float32` Tensors** — eliminates 8-bit quantization and auto-`clim` distortion while logging raw RMS externally.
2. **Preserve Scarce Single-Rig Training Data (`21` CWRU Files)** — faithfully exposes low-data overfitting and EDM-slot bias rather than masking failure behind multi-machine benchmarks.
3. **Right-Size Capacity (`4.20M → 23.7k` via `CompactGAPCNN`)** — removes dense spatial coordinate lookup instead of scaling up vision backbones.
4. **Standardize Physics-Aware Augmentation & Compare Representations** — isolates raw Log-STFT (**Ablation A**) vs. `0–600 Hz` Hilbert envelope (**Ablation B**) under identical hygiene without claiming cross-machine invariance.
5. **Stop at Diagnostic Audit — Portfolio Bridge to [BEAM](https://github.com/Animesh3547/Tier3_PdM_System):**
   - **Project 1 (This Repo):** Empirical proof of why closed-world supervised 2D STFT-CNNs fail under physical shift, synthetic lab bias, and OOD noise.
   - **Project 2 ([BEAM](https://github.com/Animesh3547/Tier3_PdM_System)):** Deterministic unsupervised vibration monitoring, PCA $T^2/Q$ anomaly detection, and Hilbert-envelope fault attribution calibrated per asset without needing fault labels. Future research combining upstream OOD/signal-health gating with order-normalized envelopes builds directly on these findings.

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
python src/generate_dataset.py --manifest configs/cwru_split_manifest.json
python src/grayscale_convert.py

# 2. Evaluate legacy checkpoint on 117 unseen 3 HP windows
python src/evaluate.py --test-dir datasets/processed_clean/dataset_gray/test

# 3. Run Phase 2.5 CNN forensics (writes to outputs/phase2_5/)
python experiments/phase2_5_cnn_forensics.py

# 4. Run Phase 3 CWRU -> IMS physical domain-shift audit & 3-seed ablations (writes to outputs/phase3/)
python experiments/phase3_domain_shift.py
python experiments/phase3_ablations.py

# 5. Regenerate IEEE audit flow diagram (writes outputs/phase3/ & docs/figures/audit/)
python experiments/generate_audit_flow_diagram.py

# 6. Run corrected IMS 30-file cross-domain evaluation
python experiments/ims_temporal_test.py
```

### Launch Legacy Diagnostic Demo App
> `app/streamlit_app.py` is maintained as a cleaned diagnostic demo for the frozen legacy checkpoint (`models/bearing_cnn.pth`), updated with `np.log(Sxx + 1e-10)`, `"DE_time"` matching, and in-memory `io.BytesIO` rendering.

```bash
streamlit run app/streamlit_app.py
```

---

## 6. Repository Structure

<details>
<summary>Repository Structure</summary>

```text
Bearing-Fault-Diagnosis-System/
├── app/
│   └── streamlit_app.py                  # Cleaned legacy-checkpoint Streamlit demo
├── configs/
│   └── cwru_split_manifest.json          # 29-file CWRU split & mat_key integrity manifest
├── docs/
│   ├── REPORT.md                         # Full engineering failure-mode audit (Markdown)
│   ├── REPORT.pdf                        # 11-page typeset IEEE-style audit report (Tectonic PDF)
│   ├── REPORT.tex                        # Synchronized LaTeX source for REPORT.pdf
│   └── figures/
│       ├── audit/                        # Curated audit PNGs + audit_pipeline_overview.png
│       ├── screenshots/                  # Dashboard & inference screenshots
│       └── system_architecture.svg       # Legacy system architecture diagram
├── experiments/
│   ├── compare_domains.py                # CWRU vs IMS visual spectrogram comparison
│   ├── generate_audit_flow_diagram.py    # Generates IEEE audit_pipeline_overview.png via Chromium
│   ├── generate_hard_test.py             # Blur + contrast + noise test PNG generator
│   ├── generate_medium_test.py           # Noise test PNG generator
│   ├── ims_temporal_test.py              # Corrected IMS 30-file true-mapping evaluation
│   ├── phase2_5_cnn_forensics.py         # Probes 1-5 (mechanics, Grad-CAM, stress, OOD)
│   ├── phase3_ablations.py               # Direct-tensor GAP-CNN ablations A & B (3 seeds)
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

</details>

## License

Licensed under the [MIT License](LICENSE).

---

**Author:** **Animesh** · B.Tech. Mechanical Engineering, IIITDM Kurnool · [asofficial3547@gmail.com](mailto:asofficial3547@gmail.com) · [github.com/Animesh3547/Bearing-Fault-Diagnosis-System](https://github.com/Animesh3547/Bearing-Fault-Diagnosis-System)
