import io
import json
from pathlib import Path
import random
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import scipy.io as sio
from scipy.signal import hilbert, resample, spectrogram
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from src.config import (
    CLASS_NAMES,
    CWRU_MANIFEST_PATH,
    CWRU_RAW_DIR,
    FS,
    IMS_1ST_TEST_DIR,
    IMS_FS,
    MODEL_SAVE_PATH,
    NOVERLAP,
    NPERSEG,
    OUTPUTS_DIR,
    STEP_SIZE,
    WINDOW_SIZE,
)
from src.dataloader import get_test_transform
from src.ims_adapter import generate_ims_spectrogram
from src.model import BearingCNN


TRAIN_SEEDS = [42, 123, 999]
PERM_SEEDS = [42, 43, 44, 45, 46]
EVAL_SEED = 42
EPOCHS = 40
BATCH_SIZE = 16
LR = 1e-3
WEIGHT_DECAY = 1e-4

ENV_NPERSEG = 1024
ENV_NOVERLAP = 512
ENV_MAX_HZ = 600.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==============================================================================
# RAW WINDOW LOADING & PREPROCESSING
# ==============================================================================

def load_manifest_raw_windows() -> tuple[list[dict], list[dict]]:
    """Load raw 1D vibration windows deterministically from cwru_split_manifest.json."""
    with open(CWRU_MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    class_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    train_items, test_items = [], []

    for entry in manifest["entries"]:
        mat_data = sio.loadmat(CWRU_RAW_DIR / entry["rel_path"])
        sig = mat_data[entry["mat_key"]].squeeze()[: entry["used_length"]].astype(np.float64)
        num_win = ((len(sig) - WINDOW_SIZE) // STEP_SIZE) + 1
        for i in range(num_win):
            seg = sig[i * STEP_SIZE : i * STEP_SIZE + WINDOW_SIZE]
            seg_ac = seg - np.mean(seg)
            raw_rms = float(np.sqrt(np.mean(seg_ac ** 2)))
            rec = {
                "signal": seg,
                "label": class_to_idx[entry["class_name"]],
                "class_name": entry["class_name"],
                "raw_rms": raw_rms,
                "rel_path": entry["rel_path"],
                "load_hp": entry["load_hp"],
            }
            if entry["split"] == "train":
                train_items.append(rec)
            else:
                test_items.append(rec)
    return train_items, test_items


def normalize_unit_rms(signal: np.ndarray) -> tuple[np.ndarray, float]:
    """Zero-mean and unit-RMS normalize with explicit zero-signal guard."""
    sig = np.asarray(signal, dtype=np.float64)[:WINDOW_SIZE]
    sig_ac = sig - np.mean(sig)
    rms = float(np.sqrt(np.mean(sig_ac ** 2)))
    if rms < 1e-12:
        return np.zeros_like(sig_ac, dtype=np.float64), rms
    return sig_ac / rms, rms


def stft_relative_db_tensor(signal: np.ndarray) -> torch.Tensor:
    """Direct float32 Log-STFT tensor (1, 129, 92) in [-1.0, 1.0], zero PNGs."""
    x_norm, _ = normalize_unit_rms(signal)
    if np.all(x_norm == 0.0):
        # 129 freq bins x 92 time frames for fs=12000, nperseg=256, noverlap=128
        return torch.full((1, 129, 92), -1.0, dtype=torch.float32)
    _, _, Sxx = spectrogram(x_norm, fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP)
    peak = float(np.max(Sxx))
    rel_db = 10.0 * np.log10(Sxx / (peak + 1e-12) + 1e-12)
    rel_db = np.clip(rel_db, -60.0, 0.0)
    scaled = (rel_db + 60.0) / 30.0 - 1.0
    return torch.from_numpy(scaled.astype(np.float32)).unsqueeze(0)


def envelope_relative_db_tensor(signal: np.ndarray) -> torch.Tensor:
    """Direct float32 Hilbert Envelope-STFT (0-600 Hz) tensor (1, 52, 22) in [-1.0, 1.0]."""
    x_norm, _ = normalize_unit_rms(signal)
    if np.all(x_norm == 0.0):
        return torch.full((1, 52, 22), -1.0, dtype=torch.float32)
    env = np.abs(hilbert(x_norm)) ** 2
    env_ac = env - np.mean(env)
    freqs, _, Sxx = spectrogram(env_ac, fs=FS, nperseg=ENV_NPERSEG, noverlap=ENV_NOVERLAP)
    mask = freqs <= ENV_MAX_HZ
    Sxx_sub = Sxx[mask, :]
    peak = float(np.max(Sxx_sub))
    rel_db = 10.0 * np.log10(Sxx_sub / (peak + 1e-12) + 1e-12)
    rel_db = np.clip(rel_db, -60.0, 0.0)
    scaled = (rel_db + 60.0) / 30.0 - 1.0
    return torch.from_numpy(scaled.astype(np.float32)).unsqueeze(0)


def legacy_png_tensor(signal: np.ndarray, transform) -> torch.Tensor:
    """Frozen Phase 2.5 Matplotlib PNG preprocessing for apples-to-apples legacy eval."""
    seg = np.asarray(signal, dtype=np.float64)[:WINDOW_SIZE]
    frequencies, times, Sxx = spectrogram(seg, fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP)
    Sxx_log = np.log(Sxx + 1e-10)
    fig = plt.figure(figsize=(4, 4))
    plt.pcolormesh(times, frequencies, Sxx_log, shading="gouraud")
    plt.axis("off")
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    with Image.open(buf) as img:
        return transform(img)


def apply_physics_augmentation(signal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Raw-signal gain jitter, +-10% speed warp, and 5-20 dB SNR AWGN."""
    sig = np.asarray(signal, dtype=np.float64).copy()

    # 1. Gain jitter (0.1x to 10.0x)
    gain = 10.0 ** rng.uniform(-1.0, 1.0)
    sig = sig * gain

    # 2. Speed warp (+-10% time resampling, cropped/padded cleanly to WINDOW_SIZE)
    warp = rng.uniform(0.90, 1.10)
    warped_len = max(16, int(round(WINDOW_SIZE / warp)))
    old_grid = np.linspace(0.0, 1.0, WINDOW_SIZE)
    new_grid = np.linspace(0.0, 1.0, warped_len)
    sig_warped = np.interp(new_grid, old_grid, sig)
    if len(sig_warped) >= WINDOW_SIZE:
        sig = sig_warped[:WINDOW_SIZE]
    else:
        pad = WINDOW_SIZE - len(sig_warped)
        sig = np.pad(sig_warped, (0, pad), mode="constant")

    # 3. Calibrated AWGN (5 to 20 dB SNR)
    snr_db = rng.uniform(5.0, 20.0)
    sig = add_awgn_snr(sig, snr_db, rng)
    return sig


def add_awgn_snr(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add calibrated Gaussian noise at a given SNR (dB) relative to AC signal power."""
    sig = np.asarray(signal, dtype=np.float64)
    sig_ac = sig - np.mean(sig)
    power = float(np.mean(sig_ac ** 2))
    if power < 1e-24:
        return sig
    noise_power = power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=len(sig))
    return sig + noise


def spec_freq_mask(tensor: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """SpecAugment horizontal frequency masking in normalized tensor space."""
    if rng.random() > 0.5:
        return tensor
    out = tensor.clone()
    f_bins = out.shape[1]
    max_w = max(2, f_bins // 8)
    w = int(rng.integers(1, max_w + 1))
    f0 = int(rng.integers(0, max(1, f_bins - w + 1)))
    out[:, f0 : f0 + w, :] = 0.0
    return out


class DirectVibrationDataset(Dataset):
    """Dataset returning direct float32 STFT or Envelope tensors."""

    def __init__(self, items: list[dict], repr_fn, augment: bool = False, seed: int = 42):
        self.items = items
        self.repr_fn = repr_fn
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        if not augment:
            self.cached_tensors = [repr_fn(it["signal"]) for it in items]
        else:
            self.cached_tensors = None

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        label = self.items[idx]["label"]
        if not self.augment:
            return self.cached_tensors[idx], label
        sig_aug = apply_physics_augmentation(self.items[idx]["signal"], self.rng)
        ten = self.repr_fn(sig_aug)
        ten = spec_freq_mask(ten, self.rng)
        return ten, label


# ==============================================================================
# COMPACT GAP-CNN ARCHITECTURE (15,000 - 30,000 PARAMS)
# ==============================================================================

class CompactGAPCNN(nn.Module):
    """Lightweight GAP-CNN (~23.7k params) with zero dense spatial memorization."""

    def __init__(self, num_classes: int = 4, dropout: float = 0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x).flatten(1)
        x = self.dropout(x)
        return self.head(x)


# ==============================================================================
# TRAINING & METRICS HELPERS
# ==============================================================================

def train_one_model(
    train_items: list[dict],
    repr_fn,
    augment: bool,
    seed: int,
    ckpt_path: Path,
    device: torch.device,
) -> tuple[CompactGAPCNN, int, float]:
    set_seed(seed)
    ds = DirectVibrationDataset(train_items, repr_fn=repr_fn, augment=augment, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, generator=gen)

    model = CompactGAPCNN(num_classes=len(CLASS_NAMES), dropout=0.2).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 15000 <= param_count <= 30000, f"Param count {param_count} outside [15000, 30000]"

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    final_loss = 0.0
    for _epoch in range(EPOCHS):
        model.train()
        running = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item()
        final_loss = running / len(loader)

    model.eval()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    return model, param_count, final_loss


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (confs >= lo) & (confs <= hi) if b == 0 else (confs > lo) & (confs <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(accs[mask].mean()) - float(confs[mask].mean()))
    return float(ece)


def summarize_probs(probs: np.ndarray, labels: np.ndarray) -> dict:
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
    return {
        "accuracy_pct": float(accuracy_score(labels, preds) * 100.0),
        "macro_f1_pct": float(f1_score(labels, preds, average="macro", zero_division=0) * 100.0),
        "mcc": float(matthews_corrcoef(labels, preds)),
        "ece_10bin": compute_ece(probs, labels, 10),
        "mean_conf_pct": float(confs.mean() * 100.0),
        "mean_entropy_nats": float(ent.mean()),
    }


def predict_batch(model: nn.Module, x_all: torch.Tensor, device: torch.device) -> np.ndarray:
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x_all), 32):
            logits = model(x_all[i : i + 32].to(device))
            out.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


# ==============================================================================
# UNIFIED 5-PART EVALUATION SUITE FOR A MODEL INSTANCE
# ==============================================================================

def evaluate_single_model(
    model: nn.Module,
    variant_kind: str,
    test_items: list[dict],
    legacy_transform,
    ims_signals: dict,
    device: torch.device,
) -> dict:
    """Run all 5 evaluation probes on one trained/loaded model."""
    if variant_kind == "frozen_legacy":
        def prep_fn(sig):
            return legacy_png_tensor(sig, legacy_transform)
        f_bins = 128
        top_is_high = True
        nyquist = 6000.0
        band_names = ["0-1.5 kHz", "1.5-3.0 kHz", "3.0-4.5 kHz", "4.5-6.0 kHz"]
    elif variant_kind == "ablation_a_log_stft_aug":
        prep_fn = stft_relative_db_tensor
        f_bins = 129
        top_is_high = False
        nyquist = 6000.0
        band_names = ["0-1.5 kHz", "1.5-3.0 kHz", "3.0-4.5 kHz", "4.5-6.0 kHz"]
    elif variant_kind == "ablation_b_hilbert_env_aug":
        prep_fn = envelope_relative_db_tensor
        f_bins = 52
        top_is_high = False
        nyquist = 600.0
        band_names = ["0-150 Hz", "150-300 Hz", "300-450 Hz", "450-600 Hz"]
    else:
        raise ValueError(f"Unknown variant_kind: {variant_kind}")

    y_test = np.array([it["label"] for it in test_items], dtype=np.int64)
    x_test = torch.stack([prep_fn(it["signal"]) for it in test_items], dim=0)

    # 1. Clean 117
    probs_clean = predict_batch(model, x_test, device)
    clean_metrics = summarize_probs(probs_clean, y_test)

    # 2. Gain-scaling invariance (0.01x, 1.0x, 100.0x on 4 files)
    scale_files = [
        ("normal", "test/normal/Normal_3hp.mat", "X100_DE_time"),
        ("ball", "test/ball/B007_3.mat", "X121_DE_time"),
        ("inner", "test/inner/IR007_3.mat", "X108_DE_time"),
        ("outer", "test/outer/OR007@6_3.mat", "X133_DE_time"),
    ]
    flips = 0
    l1s = []
    for _cls, rel_p, mkey in scale_files:
        raw = sio.loadmat(CWRU_RAW_DIR / rel_p)[mkey].squeeze()[:WINDOW_SIZE]
        p_lo = predict_batch(model, prep_fn(raw * 0.01).unsqueeze(0), device)[0]
        p_hi = predict_batch(model, prep_fn(raw * 100.0).unsqueeze(0), device)[0]
        if int(np.argmax(p_lo)) != int(np.argmax(p_hi)):
            flips += 1
        l1s.append(float(np.sum(np.abs(p_lo - p_hi))))
    gain_metrics = {
        "flip_count": flips,
        "total_tested": 4,
        "mean_l1_diff": float(np.mean(l1s)),
        "max_l1_diff": float(np.max(l1s)),
    }

    # 3a. Frequency-band occlusion (4 equal bands)
    q = f_bins // 4
    if top_is_high:
        slices = {
            band_names[0]: (3 * q, f_bins),
            band_names[1]: (2 * q, 3 * q),
            band_names[2]: (q, 2 * q),
            band_names[3]: (0, q),
        }
    else:
        slices = {
            band_names[0]: (0, q),
            band_names[1]: (q, 2 * q),
            band_names[2]: (2 * q, 3 * q),
            band_names[3]: (3 * q, f_bins),
        }
    occlusion = {}
    worst_band = None
    worst_acc = 101.0
    for bname, (r0, r1) in slices.items():
        x_occ = x_test.clone()
        x_occ[:, :, r0:r1, :] = 0.0
        res = summarize_probs(predict_batch(model, x_occ, device), y_test)
        res["delta_acc_pct"] = res["accuracy_pct"] - clean_metrics["accuracy_pct"]
        res["delta_mcc"] = res["mcc"] - clean_metrics["mcc"]
        occlusion[bname] = res
        if res["accuracy_pct"] < worst_acc:
            worst_acc = res["accuracy_pct"]
            worst_band = bname

    # 3b. Vertical frequency-shift stress proportional to [-16,-8,-4,0,4,8,16] on 128-grid
    ref_shifts = [-16, -8, -4, 0, 4, 8, 16]
    shift_out = {}
    worst_shift_acc = 101.0
    worst_shift_key = None
    for rs in ref_shifts:
        bin_s = int(round(rs * f_bins / 128.0))
        hz_s = round(bin_s * (nyquist / f_bins), 2)
        x_sh = torch.zeros_like(x_test)
        if bin_s == 0:
            x_sh = x_test.clone()
        elif bin_s > 0:
            x_sh[:, :, bin_s:, :] = x_test[:, :, :-bin_s, :]
        else:
            k = -bin_s
            x_sh[:, :, :-k, :] = x_test[:, :, k:, :]
        res = summarize_probs(predict_batch(model, x_sh, device), y_test)
        res["bin_shift"] = bin_s
        res["hz_shift"] = hz_s
        shift_out[str(rs)] = res
        if res["accuracy_pct"] < worst_shift_acc:
            worst_shift_acc = res["accuracy_pct"]
            worst_shift_key = str(rs)

    # 3c. Raw-signal AWGN SNR stress (20, 10, 5, 0 dB)
    snr_out = {}
    for snr_db in (20, 10, 5, 0):
        rng_snr = np.random.default_rng(EVAL_SEED + snr_db)
        x_noisy = torch.stack(
            [prep_fn(add_awgn_snr(it["signal"], float(snr_db), rng_snr)) for it in test_items],
            dim=0,
        )
        snr_out[str(snr_db)] = summarize_probs(predict_batch(model, x_noisy, device), y_test)

    # 3d. Time-column vs Frequency-row permutation (5 eval seeds)
    t_bins = x_test.shape[3]
    perm_t_runs, perm_f_runs = [], []
    for sd in PERM_SEEDS:
        g1 = torch.Generator().manual_seed(sd)
        pt = torch.randperm(t_bins, generator=g1)
        perm_t_runs.append(summarize_probs(predict_batch(model, x_test[:, :, :, pt], device), y_test))

        g2 = torch.Generator().manual_seed(sd)
        pf = torch.randperm(f_bins, generator=g2)
        perm_f_runs.append(summarize_probs(predict_batch(model, x_test[:, :, pf, :], device), y_test))

    perm_out = {
        "time_acc_mean": float(np.mean([r["accuracy_pct"] for r in perm_t_runs])),
        "time_acc_std": float(np.std([r["accuracy_pct"] for r in perm_t_runs])),
        "time_mcc_mean": float(np.mean([r["mcc"] for r in perm_t_runs])),
        "freq_acc_mean": float(np.mean([r["accuracy_pct"] for r in perm_f_runs])),
        "freq_acc_std": float(np.std([r["accuracy_pct"] for r in perm_f_runs])),
        "freq_mcc_mean": float(np.mean([r["mcc"] for r in perm_f_runs])),
    }

    # 4. OOD Honesty Probe
    def eval_raw_one(sig):
        p = predict_batch(model, prep_fn(sig).unsqueeze(0), device)[0]
        idx = int(np.argmax(p))
        return CLASS_NAMES[idx], float(p[idx] * 100.0)

    dead_z_cls, dead_z_conf = eval_raw_one(np.zeros(WINDOW_SIZE))
    dead_e_cls, dead_e_conf = eval_raw_one(np.full(WINDOW_SIZE, 1e-12))

    rng_ood = np.random.default_rng(EVAL_SEED)
    noise_preds = [eval_raw_one(rng_ood.standard_normal(WINDOW_SIZE)) for _ in range(20)]
    noise_confs = np.array([c for _, c in noise_preds])
    noise_counts = {c: sum(1 for cl, _ in noise_preds if cl == c) for c in CLASS_NAMES}

    t_grid = np.arange(WINDOW_SIZE, dtype=np.float64) / float(FS)
    sine_preds = {str(a): eval_raw_one(a * np.sin(2.0 * np.pi * 1000.0 * t_grid)) for a in (0.1, 1.0, 10.0)}

    ood_out = {
        "dead_zeros": {"pred": dead_z_cls, "conf_pct": dead_z_conf},
        "dead_1e_12": {"pred": dead_e_cls, "conf_pct": dead_e_conf},
        "white_noise_n20": {
            "counts": noise_counts,
            "mean_conf_pct": float(noise_confs.mean()),
            "gt_0_80_pct": float((noise_confs > 80.0).mean() * 100.0),
            "gt_0_95_pct": float((noise_confs > 95.0).mean() * 100.0),
        },
        "sine_1000hz": {k: {"pred": v[0], "conf_pct": v[1]} for k, v in sine_preds.items()},
    }

    # 5. IMS Zero-Shot Diagnostic Behavior (30 files x 2 bearings)
    ims_out = {}
    t_idx = np.arange(30)
    for bkey in ("bearing_3_ch4", "bearing_4_ch6"):
        recs = ims_signals[bkey]
        if variant_kind == "frozen_legacy":
            # Use exact src/ims_adapter.py output for Frozen Legacy
            x_ims = torch.stack([legacy_transform(generate_ims_spectrogram(r["path"], channel=r["channel"])) for r in recs], dim=0)
        else:
            x_ims = torch.stack([prep_fn(r["sig_12k"]) for r in recs], dim=0)
        probs_ims = predict_batch(model, x_ims, device)
        preds_ims = probs_ims.argmax(axis=1)
        confs_ims = probs_ims.max(axis=1) * 100.0
        ent_ims = -np.sum(probs_ims * np.log(np.clip(probs_ims, 1e-12, 1.0)), axis=1)
        rms_ims = np.array([r["raw_rms"] for r in recs])

        rho_ent, p_ent = spearmanr(t_idx, ent_ims)
        rho_rms, p_rms = spearmanr(t_idx, rms_ims)

        stages = {}
        for sname, s0, s1 in [("early", 0, 10), ("mid", 10, 20), ("late", 20, 30)]:
            cnt = {c: int(np.sum(preds_ims[s0:s1] == ci)) for ci, c in enumerate(CLASS_NAMES)}
            stages[sname] = {
                "counts": cnt,
                "mean_conf_pct": float(confs_ims[s0:s1].mean()),
                "mean_entropy_nats": float(ent_ims[s0:s1].mean()),
            }

        ims_out[bkey] = {
            "overall_counts": {c: int(np.sum(preds_ims == ci)) for ci, c in enumerate(CLASS_NAMES)},
            "mean_conf_pct": float(confs_ims.mean()),
            "mean_entropy_nats": float(ent_ims.mean()),
            "spearman_entropy_vs_time": {"rho": float(rho_ent), "p": float(p_ent)},
            "spearman_rms_vs_time": {"rho": float(rho_rms), "p": float(p_rms)},
            "stages": stages,
            "per_step_pred_idx": preds_ims.tolist(),
            "per_step_conf_pct": [round(float(x), 2) for x in confs_ims],
            "per_step_entropy": [round(float(x), 4) for x in ent_ims],
        }

    return {
        "clean_117": clean_metrics,
        "gain_scaling": gain_metrics,
        "occlusion": occlusion,
        "worst_occlusion": {"band": worst_band, **occlusion[worst_band]},
        "vertical_shift": shift_out,
        "worst_shift": {"ref_shift": worst_shift_key, **shift_out[worst_shift_key]},
        "raw_snr": snr_out,
        "permutation": perm_out,
        "ood": ood_out,
        "ims": ims_out,
    }


def aggregate_seed_runs(seed_runs: list[dict]) -> dict:
    """Compute mean and std across the 3 training seeds [42, 123, 999]."""
    def mean_std(vals):
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    agg = {
        "clean_117": {
            k: mean_std([r["clean_117"][k] for r in seed_runs])
            for k in ("accuracy_pct", "macro_f1_pct", "mcc", "ece_10bin", "mean_conf_pct", "mean_entropy_nats")
        },
        "gain_scaling": {
            "flip_count": mean_std([r["gain_scaling"]["flip_count"] for r in seed_runs]),
            "mean_l1_diff": mean_std([r["gain_scaling"]["mean_l1_diff"] for r in seed_runs]),
        },
        "worst_occlusion": {
            "bands": [r["worst_occlusion"]["band"] for r in seed_runs],
            "accuracy_pct": mean_std([r["worst_occlusion"]["accuracy_pct"] for r in seed_runs]),
            "delta_acc_pct": mean_std([r["worst_occlusion"]["delta_acc_pct"] for r in seed_runs]),
            "delta_mcc": mean_std([r["worst_occlusion"]["delta_mcc"] for r in seed_runs]),
            "ece_10bin": mean_std([r["worst_occlusion"]["ece_10bin"] for r in seed_runs]),
        },
        "vertical_shift": {
            str(rs): {
                "bin_shift": seed_runs[0]["vertical_shift"][str(rs)]["bin_shift"],
                "hz_shift": seed_runs[0]["vertical_shift"][str(rs)]["hz_shift"],
                "accuracy_pct": mean_std([r["vertical_shift"][str(rs)]["accuracy_pct"] for r in seed_runs]),
                "mcc": mean_std([r["vertical_shift"][str(rs)]["mcc"] for r in seed_runs]),
                "ece_10bin": mean_std([r["vertical_shift"][str(rs)]["ece_10bin"] for r in seed_runs]),
                "mean_conf_pct": mean_std([r["vertical_shift"][str(rs)]["mean_conf_pct"] for r in seed_runs]),
            }
            for rs in (-16, -8, -4, 0, 4, 8, 16)
        },
        "worst_shift": {
            "ref_shifts": [r["worst_shift"]["ref_shift"] for r in seed_runs],
            "accuracy_pct": mean_std([r["worst_shift"]["accuracy_pct"] for r in seed_runs]),
            "mcc": mean_std([r["worst_shift"]["mcc"] for r in seed_runs]),
            "ece_10bin": mean_std([r["worst_shift"]["ece_10bin"] for r in seed_runs]),
        },
        "raw_snr": {
            str(s): {
                k: mean_std([r["raw_snr"][str(s)][k] for r in seed_runs])
                for k in ("accuracy_pct", "macro_f1_pct", "mcc", "ece_10bin")
            }
            for s in (20, 10, 5, 0)
        },
        "permutation": {
            k: mean_std([r["permutation"][k] for r in seed_runs])
            for k in ("time_acc_mean", "time_mcc_mean", "freq_acc_mean", "freq_mcc_mean")
        },
        "ood": {
            "white_noise_gt_0_80_pct": mean_std([r["ood"]["white_noise_n20"]["gt_0_80_pct"] for r in seed_runs]),
            "white_noise_mean_conf_pct": mean_std([r["ood"]["white_noise_n20"]["mean_conf_pct"] for r in seed_runs]),
            "dead_zeros_conf_pct": mean_std([r["ood"]["dead_zeros"]["conf_pct"] for r in seed_runs]),
            "dead_zeros_preds": [r["ood"]["dead_zeros"]["pred"] for r in seed_runs],
            "sine_1000hz_1_preds": [r["ood"]["sine_1000hz"]["1.0"]["pred"] for r in seed_runs],
            "sine_1000hz_1_conf_pct": mean_std([r["ood"]["sine_1000hz"]["1.0"]["conf_pct"] for r in seed_runs]),
        },
        "ims": {
            bk: {
                "mean_conf_pct": mean_std([r["ims"][bk]["mean_conf_pct"] for r in seed_runs]),
                "mean_entropy_nats": mean_std([r["ims"][bk]["mean_entropy_nats"] for r in seed_runs]),
                "spearman_entropy_rho": mean_std([r["ims"][bk]["spearman_entropy_vs_time"]["rho"] for r in seed_runs]),
                "spearman_rms_rho": seed_runs[0]["ims"][bk]["spearman_rms_vs_time"]["rho"],
                "overall_counts_seed42": seed_runs[0]["ims"][bk]["overall_counts"],
                "seed_overall_counts": [r["ims"][bk]["overall_counts"] for r in seed_runs],
            }
            for bk in ("bearing_3_ch4", "bearing_4_ch6")
        },
    }
    return agg


# ==============================================================================
# PLOTTING
# ==============================================================================

def plot_ablation_robustness(summary: dict, out_path: Path) -> None:
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13, 9))

    models = [
        ("Frozen Legacy (PNG, 4.20M)", "frozen_legacy", "#4A4A4A", "o"),
        ("Ablation A: Log-STFT + Phys Aug (23.7k)", "ablation_a_log_stft_aug", "#1B365D", "s"),
        ("Ablation B: Hilbert Env + Phys Aug (23.7k)", "ablation_b_hilbert_env_aug", "#7C4718", "D"),
    ]

    # (a) Raw AWGN SNR MCC curve
    snrs = [20, 10, 5, 0]
    for label, key, col, mk in models:
        if key == "frozen_legacy":
            vals = [summary[key]["raw_snr"][str(s)]["mcc"] for s in snrs]
            ax1.plot(snrs, vals, marker=mk, linewidth=1.8, label=label, color=col)
        else:
            means = [summary[key]["aggregate"]["raw_snr"][str(s)]["mcc"]["mean"] for s in snrs]
            stds = [summary[key]["aggregate"]["raw_snr"][str(s)]["mcc"]["std"] for s in snrs]
            ax1.errorbar(snrs, means, yerr=stds, marker=mk, linewidth=1.8, capsize=3, label=label, color=col)
    ax1.invert_xaxis()
    ax1.set_xlabel("Raw Signal SNR (dB)")
    ax1.set_ylabel("MCC")
    ax1.set_ylim(-0.05, 1.08)
    ax1.set_title("(a) Raw-Signal AWGN Robustness (n=117)")
    ax1.grid(True, color="#4A4A4A", alpha=0.2)
    ax1.legend(fontsize=8)

    # (b) Vertical Shift Accuracy decay curve
    shifts = [-16, -8, -4, 0, 4, 8, 16]
    for label, key, col, mk in models:
        if key == "frozen_legacy":
            vals = [summary[key]["vertical_shift"][str(s)]["accuracy_pct"] for s in shifts]
            ax2.plot(shifts, vals, marker=mk, linewidth=1.8, label=label, color=col)
        else:
            means = [summary[key]["aggregate"]["vertical_shift"][str(s)]["accuracy_pct"]["mean"] for s in shifts]
            stds = [summary[key]["aggregate"]["vertical_shift"][str(s)]["accuracy_pct"]["std"] for s in shifts]
            ax2.errorbar(shifts, means, yerr=stds, marker=mk, linewidth=1.8, capsize=3, label=label, color=col)
    ax2.set_xticks(shifts)
    ax2.set_xlabel("Proportional Vertical Shift (128-bin ref px)")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 110)
    ax2.set_title("(b) Vertical Frequency-Shift Stress")
    ax2.grid(True, color="#4A4A4A", alpha=0.2)
    ax2.legend(fontsize=8)

    # (c) Worst Band Occlusion Accuracy
    labels_short = ["Frozen Legacy", "Abl A (Log-STFT)", "Abl B (Hilbert Env)"]
    occ_vals = [
        summary["frozen_legacy"]["worst_occlusion"]["accuracy_pct"],
        summary["ablation_a_log_stft_aug"]["aggregate"]["worst_occlusion"]["accuracy_pct"]["mean"],
        summary["ablation_b_hilbert_env_aug"]["aggregate"]["worst_occlusion"]["accuracy_pct"]["mean"],
    ]
    occ_errs = [
        0.0,
        summary["ablation_a_log_stft_aug"]["aggregate"]["worst_occlusion"]["accuracy_pct"]["std"],
        summary["ablation_b_hilbert_env_aug"]["aggregate"]["worst_occlusion"]["accuracy_pct"]["std"],
    ]
    bar_fills = ["#F4F4F4", "#EEF3F8", "#FBF5EE"]
    bar_edges = [m[2] for m in models]
    bars = ax3.bar(
        labels_short,
        occ_vals,
        yerr=occ_errs,
        capsize=4,
        color=bar_fills,
        edgecolor=bar_edges,
        linewidth=1.8,
        ecolor="#4A4A4A",
    )
    ax3.set_ylim(0, 112)
    ax3.set_ylabel("Worst-Band Accuracy (%)")
    ax3.set_title("(c) Worst-Case Frequency-Band Occlusion")
    ax3.grid(True, axis="y", color="#4A4A4A", alpha=0.2)
    for b, v, err in zip(bars, occ_vals, occ_errs):
        ax3.text(b.get_x() + b.get_width() / 2.0, v + err + 2.2, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    # (d) Gain-Scaling Softmax L1 Diff (0.01x vs 100x)
    l1_vals = [
        summary["frozen_legacy"]["gain_scaling"]["mean_l1_diff"],
        summary["ablation_a_log_stft_aug"]["aggregate"]["gain_scaling"]["mean_l1_diff"]["mean"],
        summary["ablation_b_hilbert_env_aug"]["aggregate"]["gain_scaling"]["mean_l1_diff"]["mean"],
    ]
    l1_fills = ["#FDF2F2" if v > 0.0 else "#EEF3F8" for v in l1_vals]
    l1_edges = ["#8B1E1E" if v > 0.0 else ec for v, ec in zip(l1_vals, bar_edges)]
    bars4 = ax4.bar(labels_short, l1_vals, color=l1_fills, edgecolor=l1_edges, linewidth=1.8)
    ax4.set_ylabel("Mean Softmax L1 Diff (0.01x vs 100x)")
    ax4.set_title("(d) Gain-Scaling Instability (Lower = Invariant)")
    ax4.set_ylim(0, max(max(l1_vals) * 1.2, 0.25))
    ax4.grid(True, axis="y", color="#4A4A4A", alpha=0.2)
    for b, v in zip(bars4, l1_vals):
        ax4.text(b.get_x() + b.get_width() / 2.0, v + 0.03, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ims_failure_behavior(summary: dict, ims_signals: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.2))
    t_idx = np.arange(30)

    for col_idx, (bkey, gt_idx, title_prefix) in enumerate([
        ("bearing_3_ch4", 1, "IMS Bearing 3 (ch=4, GT inner)"),
        ("bearing_4_ch6", 0, "IMS Bearing 4 (ch=6, GT ball)"),
    ]):
        rms_vals = [r["raw_rms"] for r in ims_signals[bkey]]
        ax_top = axes[0, col_idx]
        ax_top.plot(
            t_idx, rms_vals, color="#8B1E1E", linewidth=2.5, marker="o", markersize=3.8,
            label="Physical Raw RMS (g)", zorder=5,
        )
        ax_top.set_ylabel("Raw RMS (g)", color="#8B1E1E", fontweight="bold")
        ax_top.tick_params(axis="y", colors="#8B1E1E")
        ax_top.set_title(f"{title_prefix}: Physical Raw RMS vs. Softmax Entropy", fontweight="bold")
        ax_top.grid(True, color="#4A4A4A", alpha=0.2)
        ax_top_r = ax_top.twinx()

        for label, key, col, ls in [
            ("Frozen Legacy", "frozen_legacy", "#4A4A4A", "--"),
            ("Abl A (Log-STFT+Aug, s42)", "ablation_a_log_stft_aug", "#1B365D", "-"),
            ("Abl B (Hilbert Env+Aug, s42)", "ablation_b_hilbert_env_aug", "#7C4718", "-."),
        ]:
            src_dict = summary[key]["ims"] if key == "frozen_legacy" else summary[key]["seed_runs"][0]["ims"]
            ent = src_dict[bkey]["per_step_entropy"]
            ax_top_r.plot(t_idx, ent, linestyle=ls, linewidth=1.4, color=col, alpha=0.85, label=f"{label} Entropy")
        ax_top_r.set_ylabel("Shannon Entropy (nats)", color="#4A4A4A")
        l1, lb1 = ax_top.get_legend_handles_labels()
        l2, lb2 = ax_top_r.get_legend_handles_labels()
        ax_top.legend(l1 + l2, lb1 + lb2, fontsize=7.5, loc="upper left", framealpha=0.92)

        ax_bot = axes[1, col_idx]
        ax_bot.axhline(gt_idx, color="#8B1E1E", linestyle="--", linewidth=1.3, alpha=0.8, label=f"Ground Truth ({CLASS_NAMES[gt_idx]})")
        offsets = {"frozen_legacy": 0.11, "ablation_a_log_stft_aug": 0.0, "ablation_b_hilbert_env_aug": -0.11}
        for label, key, col, mk in [
            ("Frozen Legacy", "frozen_legacy", "#4A4A4A", "o"),
            ("Abl A (Log-STFT+Aug, s42)", "ablation_a_log_stft_aug", "#1B365D", "s"),
            ("Abl B (Hilbert Env+Aug, s42)", "ablation_b_hilbert_env_aug", "#7C4718", "D"),
        ]:
            src_dict = summary[key]["ims"] if key == "frozen_legacy" else summary[key]["seed_runs"][0]["ims"]
            preds = np.array(src_dict[bkey]["per_step_pred_idx"], dtype=float) + offsets[key]
            ax_bot.plot(t_idx, preds, marker=mk, markersize=4.5, linestyle="none", color=col, label=label)
        ax_bot.set_yticks([0, 1, 2, 3])
        ax_bot.set_yticklabels(CLASS_NAMES)
        ax_bot.set_ylim(-0.45, 3.45)
        ax_bot.set_xlabel("IMS Timeline Sample (0=Oct 22 .. 29=Nov 25)")
        ax_bot.set_ylabel("Predicted Class")
        ax_bot.set_title(f"{title_prefix}: Zero-Shot Predicted Class Trajectory", fontweight="bold")
        ax_bot.grid(True, color="#4A4A4A", alpha=0.2)
        ax_bot.legend(fontsize=7.5, loc="best", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    out_dir = OUTPUTS_DIR / "phase3"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    train_items, test_items = load_manifest_raw_windows()
    print(f"Loaded manifest windows: train={len(train_items)}, test={len(test_items)}")

    # Preload 30 evenly spaced IMS signals
    all_ims = sorted([f for f in IMS_1ST_TEST_DIR.iterdir() if f.is_file()])
    indices = np.linspace(0, len(all_ims) - 1, 30, dtype=int).tolist()
    ims_signals = {}
    for bkey, ch in [("bearing_3_ch4", 4), ("bearing_4_ch6", 6)]:
        recs = []
        for idx in indices:
            fpath = all_ims[idx]
            raw = pd.read_csv(fpath, sep="\t", header=None)[ch].values
            target_len = int(len(raw) * FS / IMS_FS)
            sig_12k = resample(raw, target_len)[:WINDOW_SIZE]
            sig_ac = sig_12k - np.mean(sig_12k)
            recs.append({
                "index": idx,
                "path": fpath,
                "channel": ch,
                "sig_12k": sig_12k,
                "raw_rms": float(np.sqrt(np.mean(sig_ac ** 2))),
            })
        ims_signals[bkey] = recs

    # 1. Frozen Legacy evaluation (reference)
    legacy_transform = get_test_transform()
    legacy_model = BearingCNN().to(device)
    legacy_model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device, weights_only=True))
    legacy_model.eval()
    legacy_params = sum(p.numel() for p in legacy_model.parameters())
    print("Evaluating Frozen Legacy CNN...")
    legacy_res = evaluate_single_model(legacy_model, "frozen_legacy", test_items, legacy_transform, ims_signals, device)
    legacy_res["param_count"] = legacy_params

    # 2. Strictly 2 direct-tensor ablations across 3 seeds [42, 123, 999]
    configs = [
        ("ablation_a_log_stft_aug", "Direct float32 Log-STFT + Physics Aug + Compact GAP-CNN", stft_relative_db_tensor, True),
        ("ablation_b_hilbert_env_aug", "Direct float32 Hilbert Envelope (0-600 Hz) + Physics Aug + Compact GAP-CNN", envelope_relative_db_tensor, True),
    ]

    summary = {
        "protocol": {
            "train_seeds": TRAIN_SEEDS,
            "perm_seeds": PERM_SEEDS,
            "eval_seed": EVAL_SEED,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "optimizer": "Adam",
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "train_windows": len(train_items),
            "test_windows": len(test_items),
        },
        "frozen_legacy": legacy_res,
    }

    for key, desc, repr_fn, use_aug in configs:
        print(f"\n=== Running {key}: {desc} ===")
        seed_runs = []
        param_count = None
        for sd in TRAIN_SEEDS:
            ckpt_p = ckpt_dir / f"{key}_seed{sd}.pth"
            model, pcount, floss = train_one_model(train_items, repr_fn, use_aug, sd, ckpt_p, device)
            param_count = pcount
            print(f"  Seed {sd}: params={pcount}, final_loss={floss:.4f}")
            eval_res = evaluate_single_model(model, key, test_items, legacy_transform, ims_signals, device)
            eval_res["seed"] = sd
            eval_res["final_train_loss"] = round(floss, 6)
            eval_res["checkpoint"] = str(ckpt_p.relative_to(_ROOT))
            seed_runs.append(eval_res)

        agg = aggregate_seed_runs(seed_runs)
        reduction_pct = round((1.0 - param_count / legacy_params) * 100.0, 4)
        summary[key] = {
            "description": desc,
            "param_count": param_count,
            "param_reduction_vs_legacy_pct": reduction_pct,
            "aggregate": agg,
            "seed_runs": seed_runs,
        }
        print(
            f"  {key} summary: params={param_count} (-{reduction_pct}%), "
            f"clean_acc={agg['clean_117']['accuracy_pct']['mean']:.2f}+/-{agg['clean_117']['accuracy_pct']['std']:.2f}%, "
            f"gain_flips={agg['gain_scaling']['flip_count']['mean']}, "
            f"snr5_mcc={agg['raw_snr']['5']['mcc']['mean']:.3f}, "
            f"snr0_mcc={agg['raw_snr']['0']['mcc']['mean']:.3f}, "
            f"worst_occ_acc={agg['worst_occlusion']['accuracy_pct']['mean']:.2f}%, "
            f"worst_shift_acc={agg['worst_shift']['accuracy_pct']['mean']:.2f}%"
        )

    metrics_path = out_dir / "ablation_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_ablation_robustness(summary, out_dir / "phase3_ablation_robustness.png")
    plot_ims_failure_behavior(summary, ims_signals, out_dir / "phase3_ims_failure_behavior.png")
    print("\nSaved Phase 3 metrics and figures to:", out_dir)


if __name__ == "__main__":
    main()
