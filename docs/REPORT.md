# Bearing Fault Diagnosis CNN: Failure-Mode Audit, Cross-Machine Domain Shift, and Controlled Direct-Tensor Ablations

**Author:** Animesh (Department of Mechanical Engineering, IIITDM Kurnool, India) | **Email:** [asofficial3547@gmail.com](mailto:asofficial3547@gmail.com)
**Repository:** [Bearing-Fault-Diagnosis-System](https://github.com/Animesh3547/Bearing-Fault-Diagnosis-System) | **Audit Branch:** `exp/failure-audit` | **Reference Commits:** Phase 2 (`4a0aed5`), Phase 2.5 (`5820558`), Phase 3 (`859beee`) | **Date:** 2026-12-13

---

*Abstract*—Supervised 2D convolutional neural networks trained on laboratory rolling-element bearing datasets routinely report near-100% test accuracy while concealing shortcut learning and severe calibration collapse under machine shift. This audit evaluates the legacy `4,199,748`-parameter spectrogram CNN (`models/bearing_cnn.pth`) trained on the Case Western Reserve University (CWRU) dataset (`n = 312` training windows across `21` `0–2 HP` files; `n = 117` unseen `3 HP` test windows). Although the frozen checkpoint scores **100.00% Accuracy** and **1.0000 MCC** on unseen `3 HP` CWRU recordings, zero-shot evaluation across `30` evenly spaced snapshots of the NASA/IMS `1st_test` run-to-failure archive (`2,156` files total) yields **0/30** target-fault matches on both Bearing 3 (inner-race fault; `28 normal, 2 outer` at `91.39%` mean confidence) and Bearing 4 (ball fault; `30 inner` at `99.30%` mean confidence). Forensic probing shows that `classifier.1` (`4,194,432` weights, `99.8734%` of total parameters) acts as a 1D frequency-band lookup table (**100.00 ± 0.00%** survival under full time-column scrambling vs. **24.27 ± 9.06%** under frequency-row scrambling), suffers **3/4** class flips under raw `0.01× → 100×` gain scaling (`L1 = 1.5261`), drops to **38.46%** under `−375/−750 Hz` vertical shifts (`ECE = 0.54–0.57`), and triggers **100.0%** (`>0.80` confidence) false alarms on Gaussian white noise. Eliminating Matplotlib PNG rendering in favor of unit-RMS `float32` tensors and shrinking capacity by **99.44%** (`23,668`-parameter `CompactGAPCNN`) resolves gain flips (**0/4**, `L1 = 0.0000`) and lifts worst-shift accuracy to **96.30%** (Ablation A), while physics-aware augmentation lifts `5 dB` raw-SNR MCC to **0.8918** (Ablation B) and `0–600 Hz` Hilbert envelope spectra reach **0.5823 MCC** at `0 dB` SNR (Ablation C). Nonetheless, `1.90×–2.29×` bearing-kinematic frequency shifts (`SKF 6205-2RS` vs. `Rexnord ZA-2115`), a `+15.5–22.2 dB` high-frequency noise-floor jump, and closed-world softmax boundaries prevent reliable cross-machine transfer without signal-health gating and baseline calibration.

*Index Terms*—Bearing fault diagnosis, convolutional neural networks, domain shift, CWRU, IMS, spectrogram forensics, calibration, reliability engineering.

> **Scope Boundary — Diagnostic Failure Audit & Controlled Ablations, Not Prognostic RUL:** This document audits split integrity, CNN shortcut mechanics, CWRU-to-IMS physical domain shift, and three fixed-protocol direct-tensor ablations (`A`, `B`, `C`). It does **not** perform cross-machine supervised adaptation on IMS labels, estimate Remaining Useful Life (RUL), or certify autonomous industrial deployment without upstream signal-health and OOD gating.

---

## I. Executive Objective & Audit Framing

Deep learning classifiers trained on small laboratory vibration archives frequently report 99%–100% accuracy, creating an unwarranted expectation of industrial generalization. This engineering reference replaces an unexamined legacy baseline with an empirical audit addressing three core questions:

1. **Data & Pipeline Integrity:** Is CWRU's `100.00%` accuracy inflated by window-overlap leakage, duplicate `.mat` extractions, or mismatched preprocessing across training, evaluation, IMS, and UI entry points?
2. **Learned Representation Forensics:** What features does the legacy `4.20M`-parameter 2D STFT-CNN actually rely on under spectral occlusion, vertical frequency shift, axis scrambling, gain scaling, and out-of-distribution (OOD) inputs?
3. **Cross-Machine Physical Failure & Architectural Limits:** How much failure is fixable via direct-tensor signal processing and capacity regularization (`99.44%` parameter cut) versus bounded by bearing kinematics and closed-world softmax geometry?

```text
+---------------------------------------------------------------------------------------------------+
|                        LEGACY PNG PIPELINE vs. DIRECT FLOAT32 ABLATION PATHS                      |
+---------------------------------------------------------------------------------------------------+
| Legacy PNG (Frozen): raw x(t) -> STFT (nperseg=256) -> log(Sxx + 1e-10) -> Matplotlib pcolormesh  |
|   [4,199,748 params] -> PNG (auto-clim) -> Grayscale 128x128 -> Flatten(32768) -> Linear(128->4)  |
|                                                                                                   |
| Ablation A/B (STFT): raw x(t) -> zero-mean/unit-RMS (raw RMS logged) -> relative-dB [-60, 0] dB   |
|   [23,668 params]    -> float32 (1x129x92) -> 3x Conv-BN-ReLU-Pool -> AdaptiveAvgPool2d(1) -> FC4 |
|                                                                                                   |
| Ablation C (Env):    raw x_norm(t) -> |hilbert(x_norm)|^2 - mean -> STFT (0-600 Hz, nperseg=1024) |
|   [23,668 params]    -> relative-dB [-60, 0] dB -> float32 (1x52x22) -> CompactGAPCNN -> FC4      |
+---------------------------------------------------------------------------------------------------+
```

| Evaluation Regime | Legacy `BearingCNN` (`4.20M`, PNG) | Direct `float32` Log-STFT GAP-CNN (Ablation A, `23.7k`) | Hilbert Envelope `0–600 Hz` GAP-CNN (Ablation C, `23.7k`) |
| :--- | :---: | :---: | :---: |
| **CWRU Unseen 3 HP Clean (`n=117`)** | `100.00%` Acc (`1.0000` MCC) | `100.00 ± 0.00%` Acc (`1.0000` MCC) | `84.33 ± 6.33%` Acc (`0.8158` MCC) |
| **Gain Scaling (`0.01× → 100×`)** | `3 / 4` flips (`L1 = 1.5261`) | **`0.0 / 4` flips (`L1 = 0.0000`)** | **`0.0 / 4` flips (`L1 = 0.0000`)** |
| **Time-Column Scramble (`5` seeds)** | `100.00 ± 0.00%` Acc | `100.00 ± 0.00%` Acc | `81.65 ± 4.12%` Acc |
| **IMS Bearing 3 (`ch=4`, GT `inner`)** | `0/30` (`28 normal, 2 outer`, `91.39%` conf) | `29–30/30 inner` (`98.00%` conf, early-healthy misfire) | `0/30` (`30/30 ball`, `98.97%` conf) |
| **IMS Bearing 4 (`ch=6`, GT `ball`)** | `0/30` (`30/30 inner`, `99.30%` conf) | `1–5/30 ball` (`88.50%` conf) | `25–26/30 ball` (`90.21%` conf, `5/30 normal`) |

---

## II. Dataset Provenance, Split Integrity & Hygiene Audit (Phase 2)

### II-A CWRU Split Manifest & Zero-Leakage Verification
Inspection of the raw `.mat` files on disk (`datasets/cwru/`) confirmed that the CWRU partition is a **file-level and cross-load split** (`0, 1, 2 HP` in `train/` vs. unseen `3 HP` in `test/`), with sliding-window segmentation (`fs = 12,000 Hz`, `window_size = 12,000`, `step_size = 9,000`, 25% overlap) executed strictly within each split. All 29 `.mat` files were locked into [cwru_split_manifest.json](../configs/cwru_split_manifest.json) and enforced in [generate_dataset.py](../src/generate_dataset.py):

| Split | Motor Loads | `.mat` Files | `DE_time` Cap / File | Windows / File | Class Breakdown (`ball / inner / normal / outer`) | Total Windows |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | `0, 1, 2` HP | `21` | `240k` normal / `120k` fault | `26` normal / `13` fault | `78 / 78 / 78 / 78` | **`312`** |
| **Test** | `3` HP (unseen) | `8` | `240k` normal / `120k` fault | `26` normal / `13` fault | `26 / 26 / 26 / 39` | **`117`** |

Manifest assertions verified: (1) zero filename overlap between train and test, (2) zero `mat_key` overlap or duplicate `mat_key` within splits, (3) strictly disjoint motor loads (`{0, 1, 2}` vs. `{3}`), and (4) exact regenerated counts (`312` train / `117` test) in `datasets/processed_clean/` while preserving legacy `datasets/processed/` (`312` train / `104` test) and `models/bearing_cnn.pth` untouched for Phase 2.5 forensics.

### II-B Pre-Audit Implementation Bugs Resolved (Phase 2)
Auditing `src/`, `experiments/`, and [streamlit_app.py](../app/streamlit_app.py) uncovered six concrete defects fixed in commit `4a0aed5`:

1. **Silent Training Duplication (`Normal_2hp.mat`):** `scipy.io.whosmat` showed `Normal_2hp.mat` stores both `X098_DE_time` (1 HP) and `X099_DE_time` (2 HP). Because the legacy generator selected the first key matching `"DE_time"`, it extracted `X098_DE_time` twice and omitted 2 HP normal data. Fixed via explicit manifest key mapping (`X099_DE_time`).
2. **Missing Outer-Race Test Recording (`26` vs. `39` Windows):** `datasets/cwru/test/outer/` held 3 valid `.mat` files (`OR007@3_3.mat` → `X147_DE_time`, `OR007@6_3.mat` → `X133_DE_time`, `OR021@6_3.mat` → `X237_DE_time`, 13 windows each = 39 total), whereas legacy `datasets/processed/dataset_gray/test/outer/` held only 26 PNGs (`2 × 13`). Regenerated manifest output restores all 39 outer-race test windows (`117` total).
3. **Swapped IMS Class Labels:** [ims_temporal_test.py](../experiments/ims_temporal_test.py) previously hardcoded `{0: "Normal", 1: "Inner", 2: "Ball", 3: "Outer"}`, swapping class `0` (`ball`) and class `2` (`normal`) relative to `ImageFolder` order in [config.py](../src/config.py) (`['ball', 'inner', 'normal', 'outer']`), and evaluated only the first 30 files instead of spanning the full 2,156-file run.
4. **App-vs.-Training Preprocessing Drift:** [streamlit_app.py](../app/streamlit_app.py) previously used `10 * np.log10(Sxx + 1e-10)` instead of training's `np.log(Sxx + 1e-10)`, matched broad `"DE"` instead of `"DE_time"`, omitted `plt.tight_layout()`, and wrote `app/temp_spectrogram.png` to disk. Replaced with in-memory `io.BytesIO`, `np.log(Sxx + 1e-10)`, `"DE_time"`, `weights_only=True`, and `plt.close()`.
5. **Test-Time Noise Injection:** [test.py](../experiments/test.py) applied training's `0.02 * torch.randn_like(x)` noise to `test_dataset`. Separated deterministic `get_test_transform()` from clamped `get_train_transform()`.
6. **Packaging & Path Fragility:** Renamed `src/_init_.py` → [\_\_init\_\_.py](../src/__init__.py), removed 0-byte dead files (`src/utils.py`, `docs/report/report.doc`, `experiments/phase_1.py`, unused `src/signal_to_spectrogram.py`), refactored [dataloader.py](../src/dataloader.py) to build loaders lazily instead of crashing at import time, and anchored all paths to `PROJECT_ROOT` in [config.py](../src/config.py).

---

## III. Forensic Dissection of the Legacy CNN (Phase 2.5)

Evaluating the untouched legacy checkpoint (`models/bearing_cnn.pth`, `eval()`, `torch.no_grad()`, `seed = 42`) on `datasets/processed_clean/dataset_gray/test` (`n = 117`) yielded **100.00% Accuracy**, **100.00% Macro-F1**, and **1.0000 MCC** (`ECE = 0.002491`, mean confidence `99.7509%`, mean entropy `0.011994` nats). On the legacy `104`-window sets (`datasets/processed/`), it scored `100.00%` on Clean (`ECE = 0.000249`), Medium (`ECE = 0.000266`), and Hard (`ECE = 0.035298`, `96.4702%` conf). Five forensic probes ([phase2_5_cnn_forensics.py](../experiments/phase2_5_cnn_forensics.py)) exposed how this accuracy is obtained and why it collapses under domain shift.

### III-A Capacity Overkill, Coordinate Lookup & Dead ReLUs (Probe 1)
A synthetic `1000 Hz` sine wave passed through the PNG pipeline peaked at tensor row `106` (`~992.13 Hz`), verifying vertical spectrogram orientation: `row 0 = 6000 Hz` (top) and `row 127 = 0 Hz` (bottom).

| Layer | Input Shape | Output Shape | Parameters | % Share | Zero-Act % (`n=117`) | Dead Units |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `features.0` (`Conv2d 1→16, 3×3`) | `(1, 1, 128, 128)` | `(1, 16, 128, 128)` | `160` | `0.0038%` | `77.16%` (post-ReLU) | `2 / 16` |
| `features.3` (`Conv2d 16→32, 3×3`) | `(1, 16, 64, 64)` | `(1, 32, 64, 64)` | `4,640` | `0.1105%` | `42.20%` (post-ReLU) | `2 / 32` |
| `classifier.1` (`Linear 32768→128`) | `(1, 32768)` | `(1, 128)` | **`4,194,432`** | **`99.8734%`** | `61.73%` (post-ReLU) | **`47 / 128`** |
| `classifier.3` (`Linear 128→4`) | `(1, 128)` | `(1, 4)` | `516` | `0.0123%` | — | — |
| **Total** | — | — | **`4,199,748`** | `100.00%` | `199,988.0` / `.mat` (21) | `13,460.73` / win (312) |

Reshaping `classifier.1.weight` onto the `(32, 32)` spatial grid yielded `row_freq_profile_var = 0.013739` versus `col_time_profile_var = 0.000144` — a **`95.23×` frequency-to-time variance ratio**. Weight energy (`L2²`) spreads across vertical bands (`0–1.5 kHz: 25.13%`, `1.5–3.0 kHz: 18.45%`, `3.0–4.5 kHz: 23.94%`, `4.5–6.0 kHz: 32.48%`), while `36.7%` (`47/128`) of `fc1` neurons remain completely dead across all `117` unseen `3 HP` windows.

![Legacy CNN Internal Mechanics](figures/audit/phase2_5_internal_mechanics.png)

### III-B Spatial Attribution & Stress Probes (Probes 2–5)
Grad-CAM over `features.4` (`conv2` post-ReLU) showed that the classifier locks onto fixed horizontal frequency bands on CWRU (`inner`: `45.87%` in `1.5–3.0 kHz` + `39.03%` in `3.0–4.5 kHz`; `outer`: `30.24%` in `1.5–3.0 kHz`) and fires on IMS Bearing 4's natural `3.0–4.5 kHz` resonance (`77.58%` Grad-CAM mass) to predict `30/30` wrong-class `inner` labels at `99.30%` mean confidence (`100.0% > 0.80`, `93.33% > 0.95`). On IMS Bearing 3, it predicted `28 normal, 2 outer` (`0/30 inner`, `91.39%` mean confidence, `86.67% > 0.80`, `53.33% > 0.95`).

![Grad-CAM Attribution Audit](figures/audit/phase2_5_gradcam_audit.png)

| Forensic Stress Probe (`n = 117` Clean 3 HP unless noted) | Measured Result | Confidence / ECE | Diagnostic Finding |
| :--- | :--- | :---: | :--- |
| **Time-Column Permutation (`5` seeds `[42..46]`)** | **`100.00 ± 0.00%`** (`MCC 1.0000`) | `99.66 ± 0.02%` conf | Model ignores horizontal time dynamics completely; acts as a 1D vertical brightness template |
| **Frequency-Row Permutation (`5` seeds `[42..46]`)** | **`24.27 ± 9.06%`** (`MCC 0.0349`) | `84.83 ± 4.28%` conf | Collapses to random chance while staying ~85% confident |
| **Band Occlusion: `1.5–3.0 kHz` masked** | **`55.56%`** (`Δ −44.44%`, `MCC 0.5511`) | `99.07%` / ECE `0.4352` | `outer` recall drops `100% → 0.0%` (`39/39 → ball`), `inner` `−50.0%` |
| **Band Occlusion: `4.5–6.0 kHz` masked** | `100.00%` (`Δ 0.00%`, `MCC 1.0000`) | `97.34%` / ECE `0.0266` | Zero accuracy impact despite `32.48%` of `fc1` weight energy sitting there |
| **Vertical Shift: `−16 / −8 px` (`−750 / −375 Hz`)** | **`38.46%`** (`MCC 0.2520 / 0.2537`) | `92.18% / 93.94%` / ECE `0.57` | `ball 0%`, `outer 0%`; small frequency shifts shatter accuracy without lowering confidence |
| **Vertical Shift: `−4 / +4 px` (`±187.5 Hz`)** | `77.78%` / `66.67%` (`MCC 0.70 / 0.65`) | `92.58% / 95.01%` | Even a 4-pixel vertical offset drops accuracy by `22–33` percentage points |
| **Gain Scaling (`×0.01 → ×100` on 4 unseen 3 HP files)** | **`3 / 4` class flips** (`mean L1 = 1.5261`) | `max L1 = 2.0000` | Fixed `1e-10` floor in `log(Sxx + 1e-10)` + Matplotlib auto-`clim` flips classes under gain changes |
| **Dead Sensor (`zeros(12000)` & `full(12000, 1e-12)`)** | Predicted **`normal`** | `98.28%` (`0.0868` nats) | Unplugged/dead accelerometer registers as a healthy bearing |
| **Gaussian White Noise (`N = 20`, `seed = 42`)** | **`20/20` predicted `inner`** | `99.47%` (`100% > 0.80`, `95% > 0.95`) | Pure random noise triggers severe false-alarm fatigue |
| **Pure `1000 Hz` Sine (`amp = 0.1 / 1.0 / 10.0`)** | **`3/3` predicted `normal`** | `100.00%` (`0.0000` nats) | Single-tone shaft unbalance or 1 kHz electrical hum is masked as healthy |

![Occlusion and Vertical Shift Stress](figures/audit/phase2_5_shift_occlusion.png)

---

## IV. Cross-Domain Physical Shift & Direct-Tensor Ablations (Phase 3)

### IV-A CWRU → IMS Cross-Domain Physical Failure Breakdown (Phase 3A)
Direct measurement across all `29` CWRU `.mat` files (`429` windows) and `30` evenly spaced `datasets/ims/1st_test/` files across `2,156` recordings (resampled `20 kHz → 12 kHz`) isolates why cross-machine transfer collapses ([phase3_domain_shift.py](../experiments/phase3_domain_shift.py)). Fault characteristic frequencies scale multiplicatively with shaft frequency $f_r = \text{RPM}/60$ and bearing geometry ($f_{\text{fault}} = O_{\text{kin}} \cdot f_r$): on Rexnord `ZA-2115` (`2000 RPM`, $16$ rollers/row), `BPFO`, `BPFI`, and `BSF` land `1.90×–2.29×` higher in Hz than on CWRU `SKF 6205-2RS` (`1730 RPM` at `3 HP`, $9$ balls):

| Physical Dimension | CWRU (`SKF 6205-2RS`, DE, 9 balls) | IMS (`Rexnord ZA-2115`, 16 rollers/row) | Shift / Ratio (`IMS / CWRU 3 HP`) |
| :--- | :--- | :--- | :--- |
| **Native `fs` / Nyquist** | `12,000 Hz` (`0–6,000 Hz`) | `20,000 Hz` (`0–10,000 Hz` → `12 kHz` aligned) | `1.6667×` native bandwidth |
| **Shaft Speed (`RPM` / `f_r`)** | `1797–1730 RPM` (`29.95–28.83 Hz`) | `2000 RPM` (`33.333 Hz`) | `1.156×` (`2000 / 1730`) |
| **`BPFO` / `BPFI` / `BSF` / `FTF` (Hz)** | `103.36–107.36` / `156.14–162.19` / `67.96–70.59` / `11.48–11.93` | `236.33` / `297.00` / `139.67` / `14.77` | **`2.2865×` / `1.9021×` / `2.0552×` / `1.2866×`** |
| **Mean RMS (`g`) & Pearson Kurtosis** | Train `0.2996 g` (`8.05`); Test `0.3438 g` (`6.72`) | B3 `0.1115 g` (`4.26`); B4 `0.0881 g` (`4.61`) | Lower RMS, natural spall evolution |
| **Spectral Centroid (Hz)** | Train `2401.9 Hz`; Test `2455.1 Hz` | B3 `3254.4 Hz`; B4 `3179.1 Hz` | `+724` to `+852 Hz` upward shift |
| **PSD Bands (`0–1.5 / 1.5–3 / 3–4.5 / 4.5–6 kHz`)** | Test: `25.13% / 35.54% / 38.94% / 0.40%` | B3: `27.04 / 16.37 / 22.32 / 34.27%`; B4: `17.62 / 14.67 / 57.64 / 10.07%` | IMS `4.5–6 kHz` share `25×–85×` higher |
| **Noise Floor (`p10` / `4.5–6k` med dB)** | Test: `-90.46 dB` / `-80.77 dB` | B3: `-68.75 dB` / `-58.55 dB`; B4: `-72.45 dB` / `-65.22 dB` | `+15.5` to `+22.2 dB` higher noise floor |
| **Fault Origin** | Stationary EDM-cut lab slots (`0.007–0.021"`) | Non-stationary natural fatigue spall initiation & growth | Static discrete modes vs. evolving wear |

![CWRU vs IMS Physical Domain Shift](figures/audit/phase3_domain_shift.png)

### IV-B Controlled Direct-Tensor Formulations & Unified Ablation Matrix (Phase 3B–C)
Three controlled ablations were trained in [phase3_ablations.py](../experiments/phase3_ablations.py) across 3 fixed seeds `[42, 123, 999]` (`40` epochs, `batch_size = 16`, `Adam(lr=1e-3, weight_decay=1e-4)`) on the exact `312`-train / `117`-test manifest with **zero Matplotlib PNGs**:

- **Zero-Mean / Unit-RMS & Direct Relative-dB Transform (Ablation A):** For each `12,000`-sample window $x$, raw RMS $\sigma_{\text{raw}}$ is logged separately while $x_{\text{norm}} = (x - \bar{x}) / \sigma_{\text{raw}}$ (returning exact `zeros` -> tensor `-1.0` if $\sigma_{\text{raw}} < 10^{-12}$). Power spectra $S_{xx}$ (`fs=12000, nperseg=256, noverlap=128`) are scaled relative to the window peak and clipped to `[-60.0, 0.0] dB`:
  $$D_{\text{rel}}(f, t) = \operatorname{clip}\!\left(10\log_{10}\!\left(\frac{S_{xx}(f,t)}{\max S_{xx} + 10^{-12}} + 10^{-12}\right),\; -60,\; 0\right), \qquad \tilde{X} = \frac{D_{\text{rel}} + 60}{30} - 1 \in [-1, 1]$$
  yielding direct `float32` tensors (`1 × 129 × 92`) fed to `CompactGAPCNN` (**`23,668` parameters**, `-99.4364%` cut via 3 `Conv-BN-ReLU-MaxPool` blocks + `AdaptiveAvgPool2d(1)` + `Dropout(0.2)` + `Linear(64, 4)`).
- **Physics-Aware Training Augmentation (Ablation B):** Identical to Ablation A + raw-signal gain jitter (`×0.1–×10.0`), `±10%` speed-warp resampling, `5–20 dB` raw AWGN, and SpecAugment horizontal frequency masking (`dropout` strip set to `0.0`).
- **Hilbert Envelope `0–600 Hz` Spectrum (Ablation C):** Computes zero-mean squared analytic envelope $e(t) = |\mathcal{H}_{\text{a}}\{x_{\text{norm}}(t)\}|^2 - \overline{|\mathcal{H}_{\text{a}}\{x_{\text{norm}}\}|^2}$, extracts STFT (`nperseg=1024, noverlap=512`) truncated to `f <= 600 Hz` (`1 × 52 × 22` tensor), applies the same relative-dB normalization, and trains `CompactGAPCNN` (`23,668` params) with the same physics augmentations.

| Metric / Stress Probe (`n = 117` unless noted) | Frozen Legacy (PNG, `4.20M`) | Ablation A (`Log-STFT GAP`, `23.7k`) | Ablation B (`+Phys Aug`, `23.7k`) | Ablation C (`Hilbert Env`, `23.7k`) |
| :--- | :---: | :---: | :---: | :---: |
| **Trainable Parameters (`%` cut)** | `4,199,748` (`0%`) | `23,668` (`-99.44%`) | `23,668` (`-99.44%`) | `23,668` (`-99.44%`) |
| **Clean 117 Acc (%) / MCC** | `100.00%` / `1.0000` | **`100.00 ± 0.00%`** / **`1.0000`** | `92.88 ± 9.47%` / `0.9138 ± 0.1140` | `84.33 ± 6.33%` / `0.8158 ± 0.0697` |
| **Clean 117 ECE / Entropy** | `0.0025` / `0.0120` | `0.0205 ± 0.0090` / `0.0948` | `0.1003 ± 0.0093` / `0.3201` | `0.1164 ± 0.0484` / `0.2584` |
| **Gain-Scale Flips (`0.01×` vs `100×`)** | `3 / 4` (`L1 = 1.5261`) | **`0.0 ± 0.0 / 4` (`L1 = 0.0000`)** | **`0.0 ± 0.0 / 4` (`L1 = 0.0000`)** | **`0.0 ± 0.0 / 4` (`L1 = 0.0000`)** |
| **Raw SNR `20 dB` Acc / MCC** | `100.00%` / `1.0000` | `80.63 ± 13.47%` / `0.7811` | `94.02 ± 8.46%` / `0.9295` | `84.33 ± 5.33%` / `0.8150` |
| **Raw SNR `10 dB` Acc / MCC** | `100.00%` / `1.0000` | `44.44 ± 0.00%` / `0.3748` | `92.31 ± 10.28%` / `0.9113` | `82.34 ± 4.95%` / `0.7917` |
| **Raw SNR `5 dB` Acc / MCC** | `95.73%` / `0.9450` | `40.17 ± 4.24%` / `0.3282` | **`90.88 ± 10.57%` / `0.8918`** | `78.35 ± 3.97%` / `0.7495` |
| **Raw SNR `0 dB` Acc / MCC** | `55.56%` / `0.5511` | `29.91 ± 5.58%` / `0.1599` | `43.02 ± 13.47%` / `0.3379` | **`62.68 ± 2.82%` / `0.5823 ± 0.0350`** |
| **Worst Band Occlusion Acc (`Δ Acc`)** | `55.56%` (`-44.44%`) | **`92.31 ± 4.58%`** (`-7.69%`) | `68.09 ± 6.63%` (`-24.79%`) | `60.97 ± 5.14%` (`-23.36%`) |
| **Worst Vertical Shift Acc / ECE** | `38.46%` / `0.5371` | **`96.30 ± 5.24%`** / `0.0595` | `85.19 ± 9.88%` / `0.1015` | `60.40 ± 6.78%` / `0.2420` |
| **Time-Column Perm Acc (`5` seeds)** | `100.00%` (`MCC 1.00`) | `100.00 ± 0.00%` (`1.00`) | `92.14 ± 10.29%` (`0.91`) | `81.65 ± 4.12%` (`0.78`) |
| **Freq-Row Perm Acc (`5` seeds)** | `24.27%` (`MCC 0.03`) | `35.27 ± 2.62%` (`0.05`) | `27.52 ± 5.86%` (`0.10`) | `41.60 ± 2.96%` (`0.29`) |
| **OOD White Noise `>0.80` Alarm (%)** | `100.0%` (`99.47%` conf) | `100.0%` (`100.00%` conf) | `100.0%` (`99.99%` conf) | `100.0%` (`99.94%` conf) |

![Ablation Robustness Comparison](figures/audit/phase3_ablation_robustness.png)

### IV-C IMS Zero-Shot Failure Analysis Across All Variants
Across the `30` evenly spaced IMS `1st_test` snapshots (`2,156` total files), raw physical **RMS** correlated monotonically with degradation progression (Spearman **$\rho = +0.8950$**, $p = 2.53 \times 10^{-11}$ on Bearing 3; **$\rho = +0.8318$**, $p = 1.23 \times 10^{-8}$ on Bearing 4). Conversely, none of the four supervised CWRU CNNs yielded reliable diagnoses or positive progression sensitivity:

- **Frozen Legacy:** B3 `28 normal, 2 outer` (`91.39%` conf, $\rho_{\text{ent}} = -0.4225$); B4 `30 inner` (`99.30%` conf, $\rho_{\text{ent}} = -0.6240$).
- **Ablation A (`seed 42`):** B3 `29 inner, 1 ball` (`30/30` on `s123`, `98.00 ± 1.23%` conf, $\rho_{\text{ent}} = -0.2679$); B4 `25 inner, 5 ball` (`88.50 ± 4.69%` conf, $\rho_{\text{ent}} = -0.0800$). Even in `EARLY` healthy files (`2003.10.22`), B3 emitted `inner` at `>95%` confidence due to CWRU-specific spectral bias.
- **Ablation B (`seed 42`):** B3 `24 inner, 6 ball` (`91.85 ± 3.97%` conf, $\rho_{\text{ent}} = -0.2578$); B4 `17 ball, 13 inner` (`5–19 ball` across seeds, `72.66 ± 8.49%` conf, $\rho_{\text{ent}} = -0.1985$).
- **Ablation C (`seed 42`):** B3 `30 ball` across all seeds (`98.97 ± 0.91%` conf, $\rho_{\text{ent}} = -0.0418$); B4 `25 ball, 5 normal` (`90.21 ± 2.97%` conf, $\rho_{\text{ent}} = +0.2923$).

![IMS Zero-Shot Behavior Comparison](figures/audit/phase3_ims_failure_behavior.png)

**Honest Trade-Off Summary:** Ablation A solved gain flips (`0/4`) and vertical-shift collapse (`96.30%`), yet collapsed under raw noise (`0 dB MCC 0.1599`). Ablation B recovered `5 dB` noise robustness (`MCC 0.8918`), but aggressive distortion increased seed variance (`seed 999` clean `79.49%`, mean `92.88 ± 9.47%`). Ablation C led at `0 dB` noise (`MCC 0.5823`) because periodic envelope modulation persists through broadband noise, yet clean accuracy fell (`84.33%`) where 3 HP ball faults (`B007_3`, `B021_3`) exhibit near-Gaussian waveforms (`kurtosis = 2.997`), and unmodulated `1000 Hz` sine vs. dead `zeros(12000)` both yield zero AC envelope (`98.64%` false confidence).

---

## V. Formal Engineering Decision Record (EDR)

1. **Abandon Matplotlib PNG Rendering for Direct `float32` Tensors:**
   - *Decision:* Ingest unit-RMS normalized waveforms directly into `float32` relative-dB STFT/envelope tensors while preserving raw RMS as a separate severity channel.
   - *Evidence:* Eliminated 8-bit PNG quantization, auto-`clim` distortion, and gain-scaling class flips (`3/4 → 0/4`, L1 `1.5261 → 0.0000`).
2. **Retain Scarce Single-Rig Training Data (`21` CWRU Files):**
   - *Decision:* Do not expand training with larger multi-machine datasets during this audit.
   - *Evidence:* Real industrial plants rarely hold balanced multi-machine run-to-failure fault libraries; keeping the strict 21-file CWRU split preserves realistic low-data failure modes rather than masking them behind volume.
3. **Right-Size Capacity (`4.20M → 23.7k` Params via GAP + BatchNorm + Dropout):**
   - *Decision:* Replace `Flatten(32768) → Linear(128)` with a `23,668`-parameter GAP-CNN instead of scaling up to ResNet/ViT backbones.
   - *Evidence:* Deeper vision models worsen memorization on `21` recordings. Cutting parameters by `99.44%` lifted worst-shift accuracy from `38.46%` to `96.30%` and worst-occlusion accuracy from `55.56%` to `92.31%` with zero clean-set loss in Ablation A (`100.00%`).
4. **Treat Single-Rig Augmentation as a Bounded Robustness Probe:**
   - *Decision:* Use gain jitter, `±10%` speed-warp, AWGN, and SpecAugment strictly to test noise/shift resilience—not as a cross-machine domain-adaptation cure.
   - *Evidence:* Even with augmentation, clean variance rose (`±9.47%`) and zero-shot IMS semantic accuracy failed because augmentation cannot bridge a `1.90×–2.29×` bearing-geometry shift or `+15–22 dB` noise-floor jump.
5. **Stop at Diagnostic Audit — Portfolio Bridge to BEAM & Hybrid Grey-Box:**
   - *Decision:* Halt after Ablation C without adding supervised IMS fine-tuning or domain-adaptation hacks.
   - *Rationale:* These verified failure modes motivate **Project 2 (`BEAM` — unsupervised deterministic physics/SPC monitoring)** calibrated on healthy baselines, and define the guardrails for **Project 3 (Hybrid Grey-Box)** uniting signal-health/OOD gating, order-normalized envelope physics, and lightweight ML.

---

## VI. Reliability Engineering Verdict & Intrinsic 2D-CNN Architectural Limits

### VI-A Operational Plant-Reliability Hazards
- **Closed-World Softmax Hazard:** Every tested classifier (`Legacy`, `A`, `B`, `C`) fired **`100.0%` false alarms (`>0.80` confidence)** on pure Gaussian white noise (`99.47%–100.00%` mean confidence). Without an upstream signal-health gate (RMS floor, spectral flatness, clipping checks) and OOD reject option, sensor noise or dead channels trigger confident misdiagnoses.
- **Destroyed Physical Energy Calibration:** Relative-dB / unit-RMS normalization ensures gain invariance (`0/4` flips), meaning the classifier alone cannot distinguish `0.001 g` from `10 g` vibration unless raw RMS/kurtosis are tracked in parallel.
- **Overconfident Failure Under Shift:** Under `±375–750 Hz` shifts, Legacy accuracy fell to `38.46%` while retaining `92–94%` confidence (`ECE = 0.54–0.57`).
- **Zero Bearing-Physics Grounding:** Fixed-Hz STFT inputs ignore shaft RPM and bearing geometry (`BPFO`, `BPFI`, `BSF`, `FTF`), failing across `1.90×–2.29×` kinematic frequency shifts.
- **Snapshot Blindness:** Frame-level classification ignores temporal progression; raw RMS tracked IMS wear (`ρ = +0.83` to `+0.90`), whereas softmax entropy drifted negatively or flat (`ρ = -0.62` to `+0.29`).

### VI-B Intrinsic Architectural Ceilings of 2D STFT-CNNs
1. **Dense Coordinate Memorization (`Flatten → Linear`):** Assigning `99.87%` of weights to flattened spatial coordinates locks the classifier to rig-specific pixel rows; GAP removes coordinate lookup but still lacks harmonic order awareness.
2. **Additive 2D Convolution vs. Multiplicative Frequency Scaling:** Standard 2D convs are additively shift-equivariant, whereas shaft speed and bearing geometry scale fault harmonics *multiplicatively* ($f \to k \cdot f$) on a linear Hz axis.
3. **Small Local `3×3` Receptive Field vs. Harmonic Combs:** Shallow `3×3` conv stacks cannot natively link distant harmonics ($1\times, 2\times, 3\times$ BPFI/BPFO) or resolve narrowband modulation sidebands ($f_{\text{fault}} \pm f_{\text{shaft}}$) under a fixed STFT resolution.
4. **Unbounded Discriminative Softmax Boundaries:** Cross-entropy partitions the entire embedding space into fixed class regions, making OOD/sensor-fault rejection structurally impossible without density/energy modeling or healthy-baseline residuals.
5. **Stateless Single-Window Inference:** Isolated 1-second windows cannot separate transient bursts from monotonic mechanical wear or estimate Remaining Useful Life (RUL).

---

## Appendix A: Definitions, Support & Workspace File Inventory

### A-1 Evaluation Metrics
Let $N$ test windows have ground-truth class $y_i \in \{0,1,2,3\}$, predicted class $\hat{y}_i = \arg\max_c p_{i,c}$, confidence $\hat{p}_i = \max_c p_{i,c}$, and predictive Shannon entropy $H(\mathbf{p}_i) = -\sum_{c=0}^3 p_{i,c} \ln(p_{i,c} + \epsilon)$. Across $M = 10$ equal-width confidence bins $B_m \subseteq \{1,\dots,N\}$ and multi-class confusion matrix $C$ (`total_samples` $= s$, $t_k = \sum_i C_{ik}$, $p_k = \sum_i C_{ki}$, $c_{\text{diag}} = \sum_k C_{kk}$):
$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left|\operatorname{acc}(B_m) - \operatorname{conf}(B_m)\right|, \qquad \text{MCC} = \frac{c_{\text{diag}} \cdot s - \sum_k p_k t_k}{\sqrt{\left(s^2 - \sum_k p_k^2\right)\left(s^2 - \sum_k t_k^2\right)}}$$

### A-2 Support (First-Principles Reference) & Verified Commands
- **Unit-RMS vs. Auto-`clim` Normalization:** `pcolormesh` without fixed `vmin`/`vmax` stretches every window independently between minimum and maximum pixel intensity, while additive `1e-10` inside `np.log(Sxx + 1e-10)` clamps low-gain signals flat at `-23.026` nats while high-gain signals preserve full dynamic range (`3/4` gain flips). Peak-referenced relative dB after unit-RMS scaling makes scaling invariant (`L1 = 0.0000`), requiring raw RMS to be logged externally.
- **Why Time-Column Shuffling Succeeds:** `MaxPool2d(2)` plus `classifier.1` learns vertically banded energy weights (`95.23×` freq/time variance ratio). Permuting columns leaves per-row spectral energy unchanged, yielding `100.00%` accuracy even without temporal structure.
- **Verified Reproduction Commands (Repo Root):**
  ```powershell
  python src/generate_dataset.py --manifest configs/cwru_split_manifest.json --clean-only
  python src/grayscale_convert.py --clean-only
  python experiments/phase2_5_cnn_forensics.py
  python experiments/phase3_domain_shift.py
  python experiments/phase3_ablations.py
  streamlit run app/streamlit_app.py
  ```

### A-3 Project Workspace File Inventory
- **Audit Documentation & Local Logs:** [README.md](../README.md), [docs/REPORT.md](REPORT.md), [docs/REPORT.tex](REPORT.tex), [docs/REPORT.pdf](REPORT.pdf), `others/working.md`, `others/result.md`, `others/AGENTS.md`, `others/user.md`, `others/project_workflow.md` (gitignored local logs & governance)
- **Manifest & Core Modules:** [configs/cwru_split_manifest.json](../configs/cwru_split_manifest.json), [src/config.py](../src/config.py), [src/model.py](../src/model.py), [src/generate_dataset.py](../src/generate_dataset.py), [src/grayscale_convert.py](../src/grayscale_convert.py), [src/dataloader.py](../src/dataloader.py), [src/ims_adapter.py](../src/ims_adapter.py), [src/evaluate.py](../src/evaluate.py), [src/inference.py](../src/inference.py), [src/train.py](../src/train.py)
- **Diagnostic & Ablation Scripts:** [experiments/phase2_5_cnn_forensics.py](../experiments/phase2_5_cnn_forensics.py), [experiments/phase3_domain_shift.py](../experiments/phase3_domain_shift.py), [experiments/phase3_ablations.py](../experiments/phase3_ablations.py), [experiments/ims_temporal_test.py](../experiments/ims_temporal_test.py), [experiments/compare_domains.py](../experiments/compare_domains.py), [experiments/test.py](../experiments/test.py)
- **Legacy Checkpoint, UI & Curated Figures:** [models/bearing_cnn.pth](../models/bearing_cnn.pth), [app/streamlit_app.py](../app/streamlit_app.py), [docs/figures/audit/](figures/audit/phase2_5_internal_mechanics.png) (`6` curated audit PNGs)

### References
1. Case Western Reserve University (CWRU) Bearing Data Center, *Seeded Fault Test Data (SKF 6205-2RS Drive-End Accelerometer Recordings, 12 kHz)*, Case School of Engineering.
2. H. Qiu, J. Lee, J. Lin, and G. Yu, "Wavelet filter-based weak signature detection method and its application on rolling element bearing prognostics," *Journal of Sound and Vibration*, vol. 289, no. 4–5, pp. 1066–1090, 2006 (NASA Ames Prognostics Center IMS Bearing Dataset `1st_test`).
3. R. B. Randall and J. Antoni, "Rolling element bearing diagnostics—A tutorial," *Mechanical Systems and Signal Processing*, vol. 25, no. 2, pp. 485–520, 2011.
4. R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017.
5. C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2017.
