import io
import json
import math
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
from PIL import Image
import scipy.io as sio
from scipy.signal import spectrogram
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    recall_score,
)
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets

from src.config import (
    CLASS_NAMES,
    CLEAN_TEST_DIR,
    CWRU_RAW_DIR,
    FS,
    HARD_TEST_DIR,
    IMS_1ST_TEST_DIR,
    MEDIUM_TEST_DIR,
    MODEL_SAVE_PATH,
    NOVERLAP,
    NPERSEG,
    OUTPUTS_DIR,
    TEST_DIR,
    WINDOW_SIZE,
)
from src.dataloader import get_test_transform
from src.ims_adapter import generate_ims_spectrogram
from src.model import BearingCNN


SEED = 42
PERM_SEEDS = [42, 43, 44, 45, 46]
BAND_NAMES = ["0-1.5 kHz", "1.5-3.0 kHz", "3.0-4.5 kHz", "4.5-6.0 kHz"]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def signal_to_model_tensor(signal: np.ndarray, transform) -> tuple[torch.Tensor, np.ndarray]:
    """Run raw 1D signal through exact STFT -> PNG -> Grayscale -> Normalize pipeline."""
    segment = np.asarray(signal, dtype=np.float64)[:WINDOW_SIZE]
    frequencies, times, Sxx = spectrogram(
        segment,
        fs=FS,
        nperseg=NPERSEG,
        noverlap=NOVERLAP,
    )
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
        gray_arr = np.asarray(img.convert("L"), dtype=np.uint8)
        tensor = transform(img).unsqueeze(0)
    return tensor, gray_arr


def verify_frequency_axis_orientation(transform) -> dict:
    """Programmatically verify vertical row-to-frequency orientation via 1000 Hz sine."""
    t = np.arange(WINDOW_SIZE, dtype=np.float64) / float(FS)
    sine_1khz = np.sin(2.0 * np.pi * 1000.0 * t)
    tensor, _ = signal_to_model_tensor(sine_1khz, transform)
    row_profile = tensor[0, 0].mean(dim=1).numpy()
    peak_row = int(np.argmax(row_profile))
    top_is_high_freq = peak_row > 64
    approx_freq_if_top_high = ((127.0 - peak_row) / 127.0) * (FS / 2.0)

    assert top_is_high_freq, (
        f"Unexpected axis orientation: 1000 Hz sine peaked at row={peak_row} (<=64)"
    )
    assert 96 <= peak_row < 128, (
        f"1000 Hz peak_row={peak_row} outside expected 0-1.5 kHz band [96, 128)"
    )
    return {
        "test_frequency_hz": 1000.0,
        "peak_row_index_128": peak_row,
        "top_row_0_is_6000hz": top_is_high_freq,
        "bottom_row_127_is_0hz": top_is_high_freq,
        "approx_freq_hz_from_row": round(float(approx_freq_if_top_high), 2),
    }


def band_row_slices(size: int, top_is_high_freq: bool) -> dict[str, tuple[int, int]]:
    """Return vertical [r_start, r_end) slices ordered from 0-1.5 kHz to 4.5-6.0 kHz."""
    q = size // 4
    if top_is_high_freq:
        return {
            "0-1.5 kHz": (3 * q, size),
            "1.5-3.0 kHz": (2 * q, 3 * q),
            "3.0-4.5 kHz": (q, 2 * q),
            "4.5-6.0 kHz": (0, q),
        }
    return {
        "0-1.5 kHz": (0, q),
        "1.5-3.0 kHz": (q, 2 * q),
        "3.0-4.5 kHz": (2 * q, 3 * q),
        "4.5-6.0 kHz": (3 * q, size),
    }


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin equal-width Expected Calibration Error."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            bin_acc = float(accuracies[mask].mean())
            bin_conf = float(confidences[mask].mean())
            ece += (count / n) * abs(bin_acc - bin_conf)
    return float(ece)


def summarize_predictions(probs: np.ndarray, labels: np.ndarray) -> dict:
    """Compute Accuracy, Macro-F1, MCC, ECE, entropy, confidence splits, and CM."""
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    correct_mask = preds == labels
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)

    recalls = recall_score(labels, preds, labels=list(range(len(CLASS_NAMES))), average=None, zero_division=0)
    return {
        "n_samples": int(len(labels)),
        "accuracy_pct": round(float(accuracy_score(labels, preds) * 100.0), 4),
        "macro_f1_pct": round(float(f1_score(labels, preds, average="macro", zero_division=0) * 100.0), 4),
        "mcc": round(float(matthews_corrcoef(labels, preds)), 4),
        "ece_10bin": round(compute_ece(probs, labels, n_bins=10), 6),
        "mean_conf_pct": round(float(confs.mean() * 100.0), 4),
        "mean_conf_correct_pct": round(float(confs[correct_mask].mean() * 100.0), 4) if correct_mask.any() else "N/A",
        "mean_conf_incorrect_pct": round(float(confs[~correct_mask].mean() * 100.0), 4) if (~correct_mask).any() else "N/A",
        "mean_entropy_nats": round(float(entropy.mean()), 6),
        "per_class_recall_pct": {CLASS_NAMES[i]: round(float(recalls[i] * 100.0), 2) for i in range(len(CLASS_NAMES))},
        "confusion_matrix": confusion_matrix(labels, preds, labels=list(range(len(CLASS_NAMES)))).tolist(),
    }


def load_dataset_tensors(dataset_dir: Path, transform) -> tuple[torch.Tensor, np.ndarray, list[str], dict]:
    """Load an entire ImageFolder dataset deterministically in sorted order."""
    ds = datasets.ImageFolder(root=str(dataset_dir), transform=transform)
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    xs, ys = [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    x_all = torch.cat(xs, dim=0)
    y_all = torch.cat(ys, dim=0).numpy()
    paths = [p for p, _ in ds.samples]
    return x_all, y_all, paths, ds.class_to_idx


def predict_probs(model: BearingCNN, x_all: torch.Tensor, device: torch.device, batch_size: int = 32) -> np.ndarray:
    probs_list = []
    with torch.no_grad():
        for i in range(0, len(x_all), batch_size):
            logits = model(x_all[i : i + batch_size].to(device))
            probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs_list, axis=0)


# ==============================================================================
# PROBE 1: INTERNAL MODEL MECHANICS & MEMORIZATION CAPACITY
# ==============================================================================

def probe_internal_mechanics(
    model: BearingCNN,
    x_clean: torch.Tensor,
    device: torch.device,
    axis_info: dict,
    out_dir: Path,
) -> dict:
    trace = []
    hooks = []

    named_layers = [
        ("features.0 (Conv2d 1->16, 3x3)", model.features[0]),
        ("features.1 (ReLU)", model.features[1]),
        ("features.2 (MaxPool2d 2x2)", model.features[2]),
        ("features.3 (Conv2d 16->32, 3x3)", model.features[3]),
        ("features.4 (ReLU)", model.features[4]),
        ("features.5 (MaxPool2d 2x2)", model.features[5]),
        ("classifier.0 (Flatten)", model.classifier[0]),
        ("classifier.1 (Linear 32768->128)", model.classifier[1]),
        ("classifier.2 (ReLU)", model.classifier[2]),
        ("classifier.3 (Linear 128->4)", model.classifier[3]),
    ]

    for label, mod in named_layers:
        def make_hook(layer_label):
            def hook_fn(_m, inp, out):
                trace.append({
                    "layer": layer_label,
                    "input_shape": list(inp[0].shape),
                    "output_shape": list(out.shape),
                })
            return hook_fn
        hooks.append(mod.register_forward_hook(make_hook(label)))

    dummy = torch.zeros(1, 1, 128, 128, device=device)
    with torch.no_grad():
        logits = model(dummy)
        probs = torch.softmax(logits, dim=1)
    for h in hooks:
        h.remove()
    trace.append({
        "layer": "Softmax(dim=1)",
        "input_shape": list(logits.shape),
        "output_shape": list(probs.shape),
    })

    conv1_p = sum(p.numel() for p in model.features[0].parameters())
    conv2_p = sum(p.numel() for p in model.features[3].parameters())
    fc1_p = sum(p.numel() for p in model.classifier[1].parameters())
    fc2_p = sum(p.numel() for p in model.classifier[3].parameters())
    total_p = conv1_p + conv2_p + fc1_p + fc2_p

    layer_params = {
        "conv1": {"params": conv1_p, "pct": round(100.0 * conv1_p / total_p, 4)},
        "conv2": {"params": conv2_p, "pct": round(100.0 * conv2_p / total_p, 4)},
        "fc1": {"params": fc1_p, "pct": round(100.0 * fc1_p / total_p, 4)},
        "fc2": {"params": fc2_p, "pct": round(100.0 * fc2_p / total_p, 4)},
        "total": total_p,
        "params_per_train_mat_file_21": round(total_p / 21.0, 2),
        "params_per_train_window_312": round(total_p / 312.0, 2),
    }

    # fc1 spatial coordinate-memorization map (32x32)
    w_fc1 = model.classifier[1].weight.detach().cpu().reshape(128, 32, 32, 32)
    spatial_l2 = torch.sqrt((w_fc1 ** 2).sum(dim=(0, 1))).numpy()
    spatial_energy = spatial_l2 ** 2
    total_energy = float(spatial_energy.sum())

    band_slices_32 = band_row_slices(32, axis_info["top_row_0_is_6000hz"])
    band_energy_pct = {}
    for bname in BAND_NAMES:
        r0, r1 = band_slices_32[bname]
        band_energy_pct[bname] = round(100.0 * float(spatial_energy[r0:r1, :].sum()) / total_energy, 4)

    row_profile = spatial_l2.mean(axis=1)
    col_profile = spatial_l2.mean(axis=0)

    # Dead-ReLU & activation sparsity across all 117 clean test windows
    act_stats = {}
    act_buffers = {"conv1_relu": [], "conv2_relu": [], "fc1_relu": []}
    h1 = model.features[1].register_forward_hook(lambda _m, _i, o: act_buffers["conv1_relu"].append(o.detach().cpu()))
    h2 = model.features[4].register_forward_hook(lambda _m, _i, o: act_buffers["conv2_relu"].append(o.detach().cpu()))
    h3 = model.classifier[2].register_forward_hook(lambda _m, _i, o: act_buffers["fc1_relu"].append(o.detach().cpu()))
    with torch.no_grad():
        for i in range(0, len(x_clean), 32):
            _ = model(x_clean[i : i + 32].to(device))
    for h in (h1, h2, h3):
        h.remove()

    for key in ("conv1_relu", "conv2_relu", "fc1_relu"):
        t_act = torch.cat(act_buffers[key], dim=0)
        zero_frac = float((t_act == 0).float().mean().item())
        if t_act.ndim == 4:
            unit_max = t_act.amax(dim=(0, 2, 3))
        else:
            unit_max = t_act.amax(dim=0)
        dead_count = int((unit_max == 0).sum().item())
        act_stats[key] = {
            "shape": list(t_act.shape),
            "zero_activation_fraction": round(zero_frac, 6),
            "zero_activation_pct": round(zero_frac * 100.0, 2),
            "dead_units": dead_count,
            "total_units": int(unit_max.numel()),
        }

    # Plot Phase 2.5 internal mechanics figure
    fig = plt.figure(figsize=(15, 4.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.2, 1.0])

    # Panel (a): 16 learned 3x3 conv1 kernels
    sub_gs = gs[0].subgridspec(4, 4, wspace=0.15, hspace=0.25)
    kernels = model.features[0].weight.detach().cpu().squeeze(1).numpy()
    vmax = float(np.max(np.abs(kernels)))
    for idx in range(16):
        ax_k = fig.add_subplot(sub_gs[idx // 4, idx % 4])
        ax_k.imshow(kernels[idx], cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax_k.set_xticks([])
        ax_k.set_yticks([])
        ax_k.set_title(f"K{idx}", fontsize=7, pad=1)
    ax_a_title = fig.add_subplot(gs[0], frameon=False)
    ax_a_title.set_xticks([])
    ax_a_title.set_yticks([])
    ax_a_title.set_title("(a) Learned 3×3 Conv1 Kernels (16)", fontsize=11, pad=16)

    # Panel (b): fc1 32x32 spatial weight-norm heatmap
    ax_b = fig.add_subplot(gs[1])
    im_b = ax_b.imshow(
        spatial_l2,
        aspect="auto",
        cmap="inferno",
        extent=[0.0, 1.0, 0.0, 6.0] if axis_info["top_row_0_is_6000hz"] else [0.0, 1.0, 6.0, 0.0],
    )
    ax_b.set_title("(b) fc1 Spatial Weight L2-Norm (32×32)", fontsize=11)
    ax_b.set_xlabel("Time (s)")
    ax_b.set_ylabel("Frequency (kHz)")
    fig.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.04)

    # Panel (c): per-band fc1 weight energy distribution
    ax_c = fig.add_subplot(gs[2])
    vals = [band_energy_pct[b] for b in BAND_NAMES]
    bars = ax_c.bar(BAND_NAMES, vals, color=["#2b5c8f", "#3d85c6", "#e69138", "#cc0000"])
    ax_c.set_title("(c) fc1 Weight Energy by Frequency Band", fontsize=11)
    ax_c.set_ylabel("% of fc1 Weight Energy (L2²)")
    ax_c.set_ylim(0, max(vals) * 1.25)
    ax_c.tick_params(axis="x", rotation=18)
    for bar, v in zip(bars, vals):
        ax_c.text(bar.get_x() + bar.get_width() / 2.0, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "phase2_5_internal_mechanics.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    return {
        "forward_trace": trace,
        "layer_params": layer_params,
        "fc1_spatial_map": {
            "shape": [32, 32],
            "row_freq_profile_var": round(float(np.var(row_profile)), 6),
            "col_time_profile_var": round(float(np.var(col_profile)), 6),
            "freq_to_time_var_ratio": round(float(np.var(row_profile) / (np.var(col_profile) + 1e-12)), 2),
            "band_energy_pct": band_energy_pct,
        },
        "activation_sparsity_clean_test_117": act_stats,
    }


# ==============================================================================
# PROBE 2: CALIBRATION, GENERALIZATION & IMS COLLAPSE AUDIT
# ==============================================================================

def probe_calibration_and_collapse(
    model: BearingCNN,
    transform,
    device: torch.device,
) -> tuple[dict, dict]:
    cwru_sets = {
        "cwru_clean_117": CLEAN_TEST_DIR,
        "cwru_legacy_clean_104": Path(TEST_DIR),
        "cwru_legacy_medium_104": Path(MEDIUM_TEST_DIR),
        "cwru_legacy_hard_104": Path(HARD_TEST_DIR),
    }

    cwru_results = {}
    cached_clean = None
    for name, path in cwru_sets.items():
        x_all, y_all, paths, class_to_idx = load_dataset_tensors(path, transform)
        probs = predict_probs(model, x_all, device)
        metrics = summarize_predictions(probs, y_all)
        metrics["class_to_idx"] = class_to_idx
        cwru_results[name] = metrics
        if name == "cwru_clean_117":
            cached_clean = (x_all, y_all, paths, probs)

    # IMS 30 evenly spaced files across 2,156-file timeline
    all_ims = sorted([f for f in IMS_1ST_TEST_DIR.iterdir() if f.is_file()])
    indices = np.linspace(0, len(all_ims) - 1, 30, dtype=int).tolist()
    stages = [("early", indices[:10]), ("mid", indices[10:20]), ("late", indices[20:30])]

    ims_results = {
        "total_files": len(all_ims),
        "sampled_indices": indices,
        "bearings": {},
    }
    ims_tensors_by_bearing = {}

    for bearing_key, ch, target_fault in [
        ("bearing_3_ch4", 4, "inner"),
        ("bearing_4_ch6", 6, "ball"),
    ]:
        stage_out = {}
        all_probs = []
        all_confs = []
        all_preds = []
        sample_records = []
        for stage_name, st_idx in stages:
            st_probs = []
            st_preds = []
            st_counts = {c: 0 for c in CLASS_NAMES}
            for idx in st_idx:
                fpath = all_ims[idx]
                img = generate_ims_spectrogram(fpath, channel=ch)
                ten = transform(img).unsqueeze(0)
                probs = predict_probs(model, ten, device)[0]
                pred_idx = int(np.argmax(probs))
                pred_name = CLASS_NAMES[pred_idx]
                st_counts[pred_name] += 1
                st_probs.append(probs)
                st_preds.append(pred_name)
                sample_records.append({
                    "index": idx,
                    "stage": stage_name,
                    "filename": fpath.name,
                    "tensor": ten,
                    "pred_class": pred_name,
                    "confidence": float(probs[pred_idx]),
                })

            st_probs_arr = np.stack(st_probs, axis=0)
            st_confs = st_probs_arr.max(axis=1)
            st_ent = -np.sum(st_probs_arr * np.log(np.clip(st_probs_arr, 1e-12, 1.0)), axis=1)
            wrong_mask = np.array([p != target_fault for p in st_preds])

            stage_out[stage_name] = {
                "file_range": f"{all_ims[st_idx[0]].name}..{all_ims[st_idx[-1]].name}",
                "counts": st_counts,
                "mean_conf_pct": round(float(st_confs.mean() * 100.0), 4),
                "min_conf_pct": round(float(st_confs.min() * 100.0), 4),
                "max_conf_pct": round(float(st_confs.max() * 100.0), 4),
                "mean_entropy_nats": round(float(st_ent.mean()), 6),
                "wrong_fault_gt_0_80_pct": round(float((wrong_mask & (st_confs > 0.80)).mean() * 100.0), 2),
                "wrong_fault_gt_0_95_pct": round(float((wrong_mask & (st_confs > 0.95)).mean() * 100.0), 2),
            }
            all_probs.append(st_probs_arr)
            all_confs.append(st_confs)
            all_preds.extend(st_preds)

        full_probs = np.concatenate(all_probs, axis=0)
        full_confs = np.concatenate(all_confs, axis=0)
        full_ent = -np.sum(full_probs * np.log(np.clip(full_probs, 1e-12, 1.0)), axis=1)
        full_wrong = np.array([p != target_fault for p in all_preds])

        ims_results["bearings"][bearing_key] = {
            "channel": ch,
            "ground_truth_run_fault": target_fault,
            "stages": stage_out,
            "overall_30": {
                "counts": {c: all_preds.count(c) for c in CLASS_NAMES},
                "mean_conf_pct": round(float(full_confs.mean() * 100.0), 4),
                "mean_entropy_nats": round(float(full_ent.mean()), 6),
                "wrong_fault_gt_0_80_pct": round(float((full_wrong & (full_confs > 0.80)).mean() * 100.0), 2),
                "wrong_fault_gt_0_95_pct": round(float((full_wrong & (full_confs > 0.95)).mean() * 100.0), 2),
            },
        }
        ims_tensors_by_bearing[bearing_key] = sample_records

    return {"cwru": cwru_results, "ims": ims_results}, {"cwru_clean": cached_clean, "ims_records": ims_tensors_by_bearing}


# ==============================================================================
# PROBE 3: SPATIAL ATTRIBUTION / GRAD-CAM AUDIT
# ==============================================================================

def compute_gradcam(model: BearingCNN, x_one: torch.Tensor, device: torch.device) -> tuple[np.ndarray, int, float]:
    """Compute raw non-negative 128x128 Grad-CAM map for predicted class."""
    activations = []
    gradients = []

    fwd_h = model.features[4].register_forward_hook(lambda _m, _i, out: activations.append(out))
    bwd_h = model.features[4].register_full_backward_hook(lambda _m, _gin, gout: gradients.append(gout[0]))

    x_in = x_one.to(device).requires_grad_(False)
    model.zero_grad(set_to_none=True)
    logits = model(x_in)
    probs = torch.softmax(logits, dim=1)
    pred_idx = int(torch.argmax(probs, dim=1).item())
    conf = float(probs[0, pred_idx].item())

    logits[0, pred_idx].backward()
    fwd_h.remove()
    bwd_h.remove()

    act = activations[0]
    grad = gradients[0]
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    cam_up = F.interpolate(cam, size=(128, 128), mode="bilinear", align_corners=False)
    cam_np = cam_up.detach().cpu().squeeze().numpy()
    return cam_np, pred_idx, conf


def cam_band_mass_pct(cam_np: np.ndarray, band_slices_128: dict[str, tuple[int, int]]) -> dict[str, float]:
    total = float(cam_np.sum()) + 1e-12
    return {
        b: float(cam_np[r0:r1, :].sum()) / total * 100.0
        for b, (r0, r1) in band_slices_128.items()
    }


def probe_gradcam(
    model: BearingCNN,
    cached_clean: tuple,
    ims_records: dict,
    device: torch.device,
    axis_info: dict,
    out_dir: Path,
) -> dict:
    x_all, y_all, _paths, probs_all = cached_clean
    band_slices_128 = band_row_slices(128, axis_info["top_row_0_is_6000hz"])

    cwru_band_masses = {c: [] for c in CLASS_NAMES}
    rep_cwru = {}
    misclassified = []

    preds_all = probs_all.argmax(axis=1)
    for i in range(len(x_all)):
        cam_np, pred_idx, conf = compute_gradcam(model, x_all[i : i + 1], device)
        true_cls = CLASS_NAMES[int(y_all[i])]
        masses = cam_band_mass_pct(cam_np, band_slices_128)
        cwru_band_masses[true_cls].append(masses)
        if true_cls not in rep_cwru:
            rep_cwru[true_cls] = (x_all[i, 0].numpy(), cam_np, true_cls, CLASS_NAMES[pred_idx], conf)
        if preds_all[i] != y_all[i] and len(misclassified) < 2:
            misclassified.append((x_all[i, 0].numpy(), cam_np, true_cls, CLASS_NAMES[pred_idx], conf))

    cwru_band_avg = {
        c: {b: round(float(np.mean([m[b] for m in cwru_band_masses[c]])), 2) for b in BAND_NAMES}
        for c in CLASS_NAMES
    }

    ims_band_avg = {}
    rep_ims = {}
    for bkey in ("bearing_3_ch4", "bearing_4_ch6"):
        recs = ims_records[bkey]
        masses_list = []
        rep_ims[bkey] = {}
        stage_pick = {"early": 0, "mid": 15, "late": 29}
        for r_idx, rec in enumerate(recs):
            cam_np, pred_idx, conf = compute_gradcam(model, rec["tensor"], device)
            masses_list.append(cam_band_mass_pct(cam_np, band_slices_128))
            for sname, target_i in stage_pick.items():
                if r_idx == target_i:
                    rep_ims[bkey][sname] = (
                        rec["tensor"][0, 0].numpy(),
                        cam_np,
                        rec["filename"],
                        CLASS_NAMES[pred_idx],
                        conf,
                    )
        ims_band_avg[bkey] = {
            b: round(float(np.mean([m[b] for m in masses_list])), 2) for b in BAND_NAMES
        }

    # Plot 3x4 Grad-CAM audit figure
    fig, axes = plt.subplots(3, 4, figsize=(16, 11.5))
    extent = [0.0, 1.0, 0.0, 6.0] if axis_info["top_row_0_is_6000hz"] else [0.0, 1.0, 6.0, 0.0]

    def plot_cam(ax, spec_img, cam_np, title):
        cam_norm = cam_np / (float(cam_np.max()) + 1e-12)
        ax.imshow(spec_img, cmap="gray", aspect="auto", extent=extent)
        ax.imshow(cam_norm, cmap="jet", alpha=0.45, aspect="auto", extent=extent)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.set_ylabel("Freq (kHz)", fontsize=8)

    # Row 0: 4 CWRU classes
    for col, cls in enumerate(CLASS_NAMES):
        sp, cam, t_cls, p_cls, conf = rep_cwru[cls]
        plot_cam(axes[0, col], sp, cam, f"CWRU {t_cls}\nPred: {p_cls} ({conf*100:.1f}%)")

    # Row 1: IMS Bearing 3 (Early, Mid, Late) + Band Mass bar
    for col, sname in enumerate(["early", "mid", "late"]):
        sp, cam, fname, p_cls, conf = rep_ims["bearing_3_ch4"][sname]
        plot_cam(axes[1, col], sp, cam, f"IMS B3 {sname.upper()} ({fname})\nPred: {p_cls} ({conf*100:.1f}%)")
    ax_b3 = axes[1, 3]
    b3_vals = [ims_band_avg["bearing_3_ch4"][b] for b in BAND_NAMES]
    bars3 = ax_b3.bar(BAND_NAMES, b3_vals, color="#3d85c6")
    ax_b3.set_title("IMS B3 Mean Grad-CAM Mass (%)", fontsize=9)
    ax_b3.set_ylim(0, 100)
    ax_b3.tick_params(axis="x", rotation=20, labelsize=7)
    for bar, v in zip(bars3, b3_vals):
        ax_b3.text(bar.get_x() + bar.get_width() / 2.0, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)

    # Row 2: IMS Bearing 4 (Early, Mid, Late) + Band Mass bar
    for col, sname in enumerate(["early", "mid", "late"]):
        sp, cam, fname, p_cls, conf = rep_ims["bearing_4_ch6"][sname]
        plot_cam(axes[2, col], sp, cam, f"IMS B4 {sname.upper()} ({fname})\nPred: {p_cls} ({conf*100:.1f}%)")
    ax_b4 = axes[2, 3]
    b4_vals = [ims_band_avg["bearing_4_ch6"][b] for b in BAND_NAMES]
    bars4 = ax_b4.bar(BAND_NAMES, b4_vals, color="#e69138")
    ax_b4.set_title("IMS B4 Mean Grad-CAM Mass (%)", fontsize=9)
    ax_b4.set_ylim(0, 100)
    ax_b4.tick_params(axis="x", rotation=20, labelsize=7)
    for bar, v in zip(bars4, b4_vals):
        ax_b4.text(bar.get_x() + bar.get_width() / 2.0, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)

    fig.suptitle("Phase 2.5 Grad-CAM Spatial Attribution Audit (conv2 post-ReLU)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "phase2_5_gradcam_audit.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    return {
        "cwru_misclassified_count": len(misclassified),
        "cwru_mean_band_mass_pct_117": cwru_band_avg,
        "ims_mean_band_mass_pct_30": ims_band_avg,
    }


# ==============================================================================
# PROBE 4: OCCLUSION, VERTICAL SHIFT & AXIS PERMUTATION STRESS TESTS
# ==============================================================================

def probe_occlusion_shift_permutation(
    model: BearingCNN,
    cached_clean: tuple,
    device: torch.device,
    axis_info: dict,
    out_dir: Path,
) -> dict:
    x_all, y_all, _paths, probs_base = cached_clean
    baseline = summarize_predictions(probs_base, y_all)
    band_slices_128 = band_row_slices(128, axis_info["top_row_0_is_6000hz"])

    # 4A: Frequency-band occlusion
    occlusion_out = {}
    for bname in BAND_NAMES:
        r0, r1 = band_slices_128[bname]
        x_occ = x_all.clone()
        x_occ[:, :, r0:r1, :] = 0.0
        probs_occ = predict_probs(model, x_occ, device)
        res = summarize_predictions(probs_occ, y_all)
        res["delta_acc_pct"] = round(res["accuracy_pct"] - baseline["accuracy_pct"], 4)
        res["delta_macro_f1_pct"] = round(res["macro_f1_pct"] - baseline["macro_f1_pct"], 4)
        res["delta_mcc"] = round(res["mcc"] - baseline["mcc"], 4)
        res["per_class_recall_drop_pct"] = {
            c: round(baseline["per_class_recall_pct"][c] - res["per_class_recall_pct"][c], 2)
            for c in CLASS_NAMES
        }
        occlusion_out[bname] = res

    # 4B: Vertical frequency-shift stress (-16, -8, -4, 0, +4, +8, +16 px)
    shifts = [-16, -8, -4, 0, 4, 8, 16]
    shift_out = {}
    for s in shifts:
        x_sh = torch.zeros_like(x_all)
        if s == 0:
            x_sh = x_all.clone()
        elif s > 0:
            x_sh[:, :, s:, :] = x_all[:, :, :-s, :]
        else:
            k = -s
            x_sh[:, :, :-k, :] = x_all[:, :, k:, :]
        probs_sh = predict_probs(model, x_sh, device)
        res = summarize_predictions(probs_sh, y_all)
        res["approx_hz_shift"] = round(s * ((FS / 2.0) / 128.0), 2)
        shift_out[str(s)] = res

    # 4C: Time-column vs Frequency-row permutation across 5 seeds
    perm_out = {"seeds": PERM_SEEDS, "time_column_perm": {"runs": []}, "freq_row_perm": {"runs": []}}
    for sd in PERM_SEEDS:
        g = torch.Generator().manual_seed(sd)
        perm_t = torch.randperm(128, generator=g)
        x_t = x_all[:, :, :, perm_t]
        res_t = summarize_predictions(predict_probs(model, x_t, device), y_all)
        perm_out["time_column_perm"]["runs"].append({"seed": sd, **res_t})

        g2 = torch.Generator().manual_seed(sd)
        perm_f = torch.randperm(128, generator=g2)
        x_f = x_all[:, :, perm_f, :]
        res_f = summarize_predictions(predict_probs(model, x_f, device), y_all)
        perm_out["freq_row_perm"]["runs"].append({"seed": sd, **res_f})

    for key in ("time_column_perm", "freq_row_perm"):
        runs = perm_out[key]["runs"]
        for metric in ("accuracy_pct", "macro_f1_pct", "mcc", "mean_conf_pct"):
            vals = [r[metric] for r in runs]
            perm_out[key][f"{metric}_mean"] = round(float(np.mean(vals)), 4)
            perm_out[key][f"{metric}_std"] = round(float(np.std(vals)), 4)

    # Save 2-panel figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    occ_accs = [occlusion_out[b]["accuracy_pct"] for b in BAND_NAMES]
    occ_f1s = [occlusion_out[b]["macro_f1_pct"] for b in BAND_NAMES]
    x_pos = np.arange(len(BAND_NAMES))
    w = 0.36
    ax1.bar(x_pos - w / 2, occ_accs, width=w, label="Accuracy (%)", color="#2b5c8f")
    ax1.bar(x_pos + w / 2, occ_f1s, width=w, label="Macro-F1 (%)", color="#e69138")
    ax1.axhline(baseline["accuracy_pct"], color="gray", linestyle="--", linewidth=1, label="Unoccluded (100%)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(BAND_NAMES, rotation=15)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("(a) Frequency-Band Occlusion Sensitivity (n=117)")
    ax1.legend(fontsize=8)
    for i, (a, f) in enumerate(zip(occ_accs, occ_f1s)):
        ax1.text(i - w / 2, a + 1.5, f"{a:.1f}", ha="center", fontsize=8)
        ax1.text(i + w / 2, f + 1.5, f"{f:.1f}", ha="center", fontsize=8)

    sh_accs = [shift_out[str(s)]["accuracy_pct"] for s in shifts]
    sh_mccs = [shift_out[str(s)]["mcc"] * 100.0 for s in shifts]
    sh_confs = [shift_out[str(s)]["mean_conf_pct"] for s in shifts]
    ax2.plot(shifts, sh_accs, marker="o", label="Accuracy (%)")
    ax2.plot(shifts, sh_mccs, marker="s", label="MCC × 100")
    ax2.plot(shifts, sh_confs, marker="^", linestyle="--", label="Mean Softmax Conf (%)")
    ax2.set_xticks(shifts)
    ax2.set_ylim(-5, 108)
    ax2.set_xlabel("Vertical Row Shift (px; 16 px ≈ 750 Hz)")
    ax2.set_ylabel("Percentage / Scaled Score")
    ax2.set_title("(b) Vertical Frequency-Shift Stress Test")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "phase2_5_shift_occlusion.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    return {
        "baseline_clean_117": baseline,
        "band_occlusion": occlusion_out,
        "vertical_shift": shift_out,
        "axis_permutation": perm_out,
    }


# ==============================================================================
# PROBE 5: OOD & PHYSICAL AMPLITUDE-BLINDNESS STRESS TESTS
# ==============================================================================

def probe_ood_and_amplitude(
    model: BearingCNN,
    transform,
    device: torch.device,
) -> dict:
    def run_raw(sig: np.ndarray) -> dict:
        ten, _ = signal_to_model_tensor(sig, transform)
        with torch.no_grad():
            probs = torch.softmax(model(ten.to(device)), dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))
        ent = -float(np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
        return {
            "pred_class": CLASS_NAMES[pred_idx],
            "confidence_pct": round(float(probs[pred_idx] * 100.0), 4),
            "entropy_nats": round(ent, 6),
            "probs": [round(float(p), 6) for p in probs],
            "tensor_mean": round(float(ten.mean().item()), 6),
            "tensor_std": round(float(ten.std().item()), 6),
        }

    # 1. Dead sensor / flat signal
    dead_zeros = run_raw(np.zeros(WINDOW_SIZE, dtype=np.float64))
    dead_eps = run_raw(np.full(WINDOW_SIZE, 1e-12, dtype=np.float64))

    # 2. Pure Gaussian white noise (N=20 seeded draws)
    rng = np.random.default_rng(SEED)
    noise_runs = [run_raw(rng.standard_normal(WINDOW_SIZE)) for _ in range(20)]
    noise_confs = np.array([r["confidence_pct"] / 100.0 for r in noise_runs])
    noise_counts = {c: sum(1 for r in noise_runs if r["pred_class"] == c) for c in CLASS_NAMES}

    # 3. Pure 1000 Hz sine at amplitudes 0.1, 1.0, 10.0
    t = np.arange(WINDOW_SIZE, dtype=np.float64) / float(FS)
    sine_out = {}
    for amp in (0.1, 1.0, 10.0):
        sine_out[str(amp)] = run_raw(amp * np.sin(2.0 * np.pi * 1000.0 * t))

    # 4. Physical amplitude-scaling invariance on 1 window per CWRU 3HP test file
    cwru_scale_files = [
        ("normal", "test/normal/Normal_3hp.mat", "X100_DE_time"),
        ("ball", "test/ball/B007_3.mat", "X121_DE_time"),
        ("inner", "test/inner/IR007_3.mat", "X108_DE_time"),
        ("outer", "test/outer/OR007@6_3.mat", "X133_DE_time"),
    ]
    scaling_records = {}
    flip_count = 0
    l1_diffs = []
    for cls, rel_path, mat_key in cwru_scale_files:
        raw_sig = sio.loadmat(CWRU_RAW_DIR / rel_path)[mat_key].squeeze()[:WINDOW_SIZE]
        per_scale = {}
        for scale in (0.01, 1.0, 100.0):
            scaled = raw_sig * scale
            res = run_raw(scaled)
            res["raw_rms"] = round(float(np.sqrt(np.mean(scaled ** 2))), 6)
            per_scale[str(scale)] = res
        p_lo = np.array(per_scale["0.01"]["probs"])
        p_hi = np.array(per_scale["100.0"]["probs"])
        l1 = float(np.sum(np.abs(p_lo - p_hi)))
        flipped = per_scale["0.01"]["pred_class"] != per_scale["100.0"]["pred_class"]
        if flipped:
            flip_count += 1
        l1_diffs.append(l1)
        scaling_records[cls] = {
            "rel_path": rel_path,
            "mat_key": mat_key,
            "scales": per_scale,
            "softmax_l1_diff_0_01_vs_100": round(l1, 8),
            "prediction_flipped": flipped,
        }

    return {
        "dead_sensor_zeros": dead_zeros,
        "dead_sensor_1e_12": dead_eps,
        "gaussian_white_noise_n20": {
            "seed": SEED,
            "counts": noise_counts,
            "mean_conf_pct": round(float(noise_confs.mean() * 100.0), 4),
            "min_conf_pct": round(float(noise_confs.min() * 100.0), 4),
            "max_conf_pct": round(float(noise_confs.max() * 100.0), 4),
            "gt_0_80_pct": round(float((noise_confs > 0.80).mean() * 100.0), 2),
            "gt_0_95_pct": round(float((noise_confs > 0.95).mean() * 100.0), 2),
        },
        "sine_1000hz": sine_out,
        "amplitude_scaling_invariance": {
            "records": scaling_records,
            "flip_count": flip_count,
            "total_tested": len(cwru_scale_files),
            "mean_softmax_l1_diff_0_01_vs_100": round(float(np.mean(l1_diffs)), 8),
            "max_softmax_l1_diff_0_01_vs_100": round(float(np.max(l1_diffs)), 8),
        },
    }


def main():
    set_seed(SEED)
    out_dir = OUTPUTS_DIR / "phase2_5"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    model = BearingCNN().to(device)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device, weights_only=True))
    model.eval()
    transform = get_test_transform()

    axis_info = verify_frequency_axis_orientation(transform)
    print("AXIS ORIENTATION VERIFIED:", axis_info)

    probe2_metrics, caches = probe_calibration_and_collapse(model, transform, device)
    probe1_metrics = probe_internal_mechanics(model, caches["cwru_clean"][0], device, axis_info, out_dir)
    probe3_metrics = probe_gradcam(model, caches["cwru_clean"], caches["ims_records"], device, axis_info, out_dir)
    probe4_metrics = probe_occlusion_shift_permutation(model, caches["cwru_clean"], device, axis_info, out_dir)
    probe5_metrics = probe_ood_and_amplitude(model, transform, device)

    payload = {
        "seed": SEED,
        "permutation_seeds": PERM_SEEDS,
        "checkpoint": "models/bearing_cnn.pth",
        "class_names": CLASS_NAMES,
        "axis_orientation": axis_info,
        "probe1_internal_mechanics": probe1_metrics,
        "probe2_calibration_and_ims": probe2_metrics,
        "probe3_gradcam": probe3_metrics,
        "probe4_occlusion_shift_permutation": probe4_metrics,
        "probe5_ood_and_amplitude": probe5_metrics,
    }

    metrics_path = out_dir / "phase2_5_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== HEADLINE SUMMARY ===")
    print("Params:", probe1_metrics["layer_params"])
    print("fc1 band energy (%):", probe1_metrics["fc1_spatial_map"]["band_energy_pct"])
    print("Dead-ReLU stats:", probe1_metrics["activation_sparsity_clean_test_117"])
    for k, v in probe2_metrics["cwru"].items():
        print(f"CWRU {k}: acc={v['accuracy_pct']}%, f1={v['macro_f1_pct']}%, mcc={v['mcc']}, ece={v['ece_10bin']}, ent={v['mean_entropy_nats']}")
    for bk, bv in probe2_metrics["ims"]["bearings"].items():
        print(f"IMS {bk} overall_30:", bv["overall_30"])
    print("Grad-CAM CWRU band mass:", probe3_metrics["cwru_mean_band_mass_pct_117"])
    print("Grad-CAM IMS band mass:", probe3_metrics["ims_mean_band_mass_pct_30"])
    print("Occlusion:", {b: (r["accuracy_pct"], r["macro_f1_pct"], r["mcc"]) for b, r in probe4_metrics["band_occlusion"].items()})
    print("Vertical shift:", {s: (r["accuracy_pct"], r["mcc"], r["mean_conf_pct"]) for s, r in probe4_metrics["vertical_shift"].items()})
    print("Perm time:", probe4_metrics["axis_permutation"]["time_column_perm"]["accuracy_pct_mean"], "±", probe4_metrics["axis_permutation"]["time_column_perm"]["accuracy_pct_std"])
    print("Perm freq:", probe4_metrics["axis_permutation"]["freq_row_perm"]["accuracy_pct_mean"], "±", probe4_metrics["axis_permutation"]["freq_row_perm"]["accuracy_pct_std"])
    print("OOD dead zeros:", probe5_metrics["dead_sensor_zeros"])
    print("OOD white noise:", probe5_metrics["gaussian_white_noise_n20"])
    print("OOD 1kHz sine:", probe5_metrics["sine_1000hz"])
    print("Amplitude scaling:", {
        "flip_count": probe5_metrics["amplitude_scaling_invariance"]["flip_count"],
        "mean_l1": probe5_metrics["amplitude_scaling_invariance"]["mean_softmax_l1_diff_0_01_vs_100"],
        "max_l1": probe5_metrics["amplitude_scaling_invariance"]["max_softmax_l1_diff_0_01_vs_100"],
    })
    print("Saved JSON:", metrics_path)


if __name__ == "__main__":
    main()
