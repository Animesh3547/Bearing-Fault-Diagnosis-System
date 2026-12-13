import json
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import periodogram, resample
from scipy.stats import kurtosis

from src.config import (
    CLASS_NAMES,
    CWRU_MANIFEST_PATH,
    CWRU_RAW_DIR,
    FS,
    IMS_1ST_TEST_DIR,
    IMS_FS,
    OUTPUTS_DIR,
    STEP_SIZE,
    WINDOW_SIZE,
)


BANDS_HZ = [
    ("0-1.5 kHz", 0.0, 1500.0),
    ("1.5-3.0 kHz", 1500.0, 3000.0),
    ("3.0-4.5 kHz", 3000.0, 4500.0),
    ("4.5-6.0 kHz", 4500.0, 6000.0),
]


def compute_window_stats(sig: np.ndarray, fs: int = FS) -> dict:
    """Compute time-domain and spectral statistics for one 1-second window."""
    sig = np.asarray(sig, dtype=np.float64)
    sig_ac = sig - np.mean(sig)
    rms = float(np.sqrt(np.mean(sig_ac ** 2)))
    peak = float(np.max(np.abs(sig_ac)))
    crest = float(peak / (rms + 1e-12))
    kurt_pearson = float(kurtosis(sig_ac, fisher=False))

    freqs, psd = periodogram(sig_ac, fs=fs, window="hann")
    total_power = float(np.sum(psd)) + 1e-18
    centroid_hz = float(np.sum(freqs * psd) / total_power)

    band_fracs = {}
    for bname, flo, fhi in BANDS_HZ:
        if fhi >= fs / 2.0:
            mask = (freqs >= flo) & (freqs <= fhi)
        else:
            mask = (freqs >= flo) & (freqs < fhi)
        band_fracs[bname] = float(np.sum(psd[mask]) / total_power * 100.0)

    p10_db = float(10.0 * np.log10(np.percentile(psd, 10) + 1e-15))
    hi_mask = (freqs >= 4500.0) & (freqs <= 6000.0)
    hi_median_db = float(10.0 * np.log10(np.median(psd[hi_mask]) + 1e-15))

    return {
        "rms_g": rms,
        "kurtosis_pearson": kurt_pearson,
        "crest_factor": crest,
        "spectral_centroid_hz": centroid_hz,
        "band_pct": band_fracs,
        "psd_p10_db": p10_db,
        "hf_4_5_6k_median_db": hi_median_db,
    }


def aggregate_stats(rows: list[dict]) -> dict:
    """Aggregate mean and std across a list of window stat dicts."""
    keys = ["rms_g", "kurtosis_pearson", "crest_factor", "spectral_centroid_hz", "psd_p10_db", "hf_4_5_6k_median_db"]
    out = {"n_windows": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows]
        out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        out[f"{k}_std"] = round(float(np.std(vals)), 4)
    out["band_pct_mean"] = {
        b: round(float(np.mean([r["band_pct"][b] for r in rows])), 2)
        for b, _, _ in BANDS_HZ
    }
    return out


def compute_kinematics_table() -> dict:
    """Compute theoretical bearing fault frequencies for CWRU SKF 6205-2RS vs IMS ZA-2115."""
    cwru_orders = {"BPFO": 3.5848, "BPFI": 5.4152, "BSF": 2.357, "FTF": 0.3983}
    ims_orders = {"BPFO": 7.09, "BPFI": 8.91, "BSF": 4.19, "FTF": 0.443}
    cwru_rpms = {"0hp": 1797.0, "1hp": 1772.0, "2hp": 1750.0, "3hp": 1730.0}
    ims_rpm = 2000.0

    cwru_freqs = {}
    for load, rpm in cwru_rpms.items():
        fr = rpm / 60.0
        cwru_freqs[load] = {
            "rpm": rpm,
            "shaft_hz": round(fr, 4),
            **{k: round(v * fr, 2) for k, v in cwru_orders.items()},
        }

    ims_fr = ims_rpm / 60.0
    ims_freqs = {
        "rpm": ims_rpm,
        "shaft_hz": round(ims_fr, 4),
        **{k: round(v * ims_fr, 2) for k, v in ims_orders.items()},
    }

    ratios_vs_3hp = {
        k: round(ims_freqs[k] / cwru_freqs["3hp"][k], 4)
        for k in ("BPFO", "BPFI", "BSF", "FTF")
    }
    ratios_vs_0hp = {
        k: round(ims_freqs[k] / cwru_freqs["0hp"][k], 4)
        for k in ("BPFO", "BPFI", "BSF", "FTF")
    }

    return {
        "cwru_bearing": "SKF 6205-2RS (Drive End, 9 balls)",
        "ims_bearing": "Rexnord ZA-2115 (16 rollers/row)",
        "cwru_orders": cwru_orders,
        "ims_orders": ims_orders,
        "cwru_by_load": cwru_freqs,
        "ims_2000rpm": ims_freqs,
        "ratio_ims_over_cwru_3hp": ratios_vs_3hp,
        "ratio_ims_over_cwru_0hp": ratios_vs_0hp,
    }


def main():
    out_dir = OUTPUTS_DIR / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(CWRU_MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # 1. Bandwidth & kinematics
    bandwidth_ledger = {
        "cwru": {"native_fs_hz": FS, "nyquist_hz": FS / 2.0, "window_samples": WINDOW_SIZE, "window_sec": WINDOW_SIZE / FS},
        "ims_native": {"native_fs_hz": IMS_FS, "nyquist_hz": IMS_FS / 2.0, "raw_file_samples": 20480, "raw_sec": 20480 / IMS_FS},
        "ims_aligned": {"resampled_fs_hz": FS, "nyquist_hz": FS / 2.0, "window_samples": WINDOW_SIZE, "window_sec": WINDOW_SIZE / FS},
    }
    kinematics = compute_kinematics_table()

    # 2. CWRU on-disk statistics across all 29 manifest files (429 windows)
    cwru_grouped = {
        "train": {c: [] for c in CLASS_NAMES},
        "test": {c: [] for c in CLASS_NAMES},
    }
    for entry in manifest["entries"]:
        mat_data = sio.loadmat(CWRU_RAW_DIR / entry["rel_path"])
        sig = mat_data[entry["mat_key"]].squeeze()[: entry["used_length"]]
        num_win = ((len(sig) - WINDOW_SIZE) // STEP_SIZE) + 1
        for i in range(num_win):
            seg = sig[i * STEP_SIZE : i * STEP_SIZE + WINDOW_SIZE]
            cwru_grouped[entry["split"]][entry["class_name"]].append(compute_window_stats(seg, fs=FS))

    cwru_stats = {
        split: {cls: aggregate_stats(rows) for cls, rows in cls_map.items()}
        for split, cls_map in cwru_grouped.items()
    }
    cwru_all_train = aggregate_stats([r for c in CLASS_NAMES for r in cwru_grouped["train"][c]])
    cwru_all_test = aggregate_stats([r for c in CLASS_NAMES for r in cwru_grouped["test"][c]])

    # 3. IMS on-disk statistics across 30 evenly spaced files
    all_ims = sorted([f for f in IMS_1ST_TEST_DIR.iterdir() if f.is_file()])
    indices = np.linspace(0, len(all_ims) - 1, 30, dtype=int).tolist()
    stages = [("early", indices[:10]), ("mid", indices[10:20]), ("late", indices[20:30])]

    ims_stats = {"total_files": len(all_ims), "sampled_indices": indices, "bearings": {}}
    ims_trajectories = {}
    for bname, ch in [("bearing_3_ch4", 4), ("bearing_4_ch6", 6)]:
        stage_agg = {}
        traj_rows = []
        for sname, st_idx in stages:
            st_rows = []
            for idx in st_idx:
                fpath = all_ims[idx]
                df = pd.read_csv(fpath, sep="\t", header=None)
                raw = df[ch].values
                target_len = int(len(raw) * FS / IMS_FS)
                sig_resamp = resample(raw, target_len)[:WINDOW_SIZE]
                wstat = compute_window_stats(sig_resamp, fs=FS)
                wstat["index"] = idx
                wstat["filename"] = fpath.name
                st_rows.append(wstat)
                traj_rows.append(wstat)
            stage_agg[sname] = aggregate_stats(st_rows)
        ims_stats["bearings"][bname] = {
            "channel": ch,
            "stages": stage_agg,
            "overall_30": aggregate_stats(traj_rows),
        }
        ims_trajectories[bname] = traj_rows

    fault_origin_gap = {
        "cwru": "Stationary artificial single-point EDM slots (0.007-0.021 in) at fixed 0-3 HP motor loads in controlled lab rig.",
        "ims": "Non-stationary natural subsurface fatigue spall initiation and progressive run-to-failure degradation under constant 2000 RPM / 6000 lbs radial load.",
    }

    payload = {
        "bandwidth_ledger": bandwidth_ledger,
        "kinematics": kinematics,
        "cwru_stats": cwru_stats,
        "cwru_overall": {"train_312": cwru_all_train, "test_117": cwru_all_test},
        "ims_stats": ims_stats,
        "fault_origin_gap": fault_origin_gap,
    }
    json_path = out_dir / "domain_shift_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # 4. Plot 3-panel domain-shift figure
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel (a): CWRU vs IMS fractional PSD energy
    band_labels = [b for b, _, _ in BANDS_HZ]
    x_pos = np.arange(len(band_labels))
    w = 0.25
    cwru_band = [cwru_all_test["band_pct_mean"][b] for b in band_labels]
    ims_b3_band = [ims_stats["bearings"]["bearing_3_ch4"]["overall_30"]["band_pct_mean"][b] for b in band_labels]
    ims_b4_band = [ims_stats["bearings"]["bearing_4_ch6"]["overall_30"]["band_pct_mean"][b] for b in band_labels]
    ax1.bar(x_pos - w, cwru_band, width=w, label="CWRU 3 HP (n=117)", color="#2b5c8f")
    ax1.bar(x_pos, ims_b3_band, width=w, label="IMS B3 ch4 (n=30)", color="#3d85c6")
    ax1.bar(x_pos + w, ims_b4_band, width=w, label="IMS B4 ch6 (n=30)", color="#e69138")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(band_labels, rotation=15)
    ax1.set_ylabel("PSD Energy Share (%)")
    ax1.set_title("(a) Spectral Energy Distribution (0-6 kHz)")
    ax1.legend(fontsize=8)

    # Panel (b): IMS RMS & Kurtosis trajectory across 30-point timeline
    t_idx = np.arange(30)
    b3_rms = [r["rms_g"] for r in ims_trajectories["bearing_3_ch4"]]
    b4_rms = [r["rms_g"] for r in ims_trajectories["bearing_4_ch6"]]
    b3_kurt = [r["kurtosis_pearson"] for r in ims_trajectories["bearing_3_ch4"]]
    b4_kurt = [r["kurtosis_pearson"] for r in ims_trajectories["bearing_4_ch6"]]
    ax2.plot(t_idx, b3_rms, marker="o", markersize=3, label="B3 RMS (g)", color="#2b5c8f")
    ax2.plot(t_idx, b4_rms, marker="s", markersize=3, label="B4 RMS (g)", color="#e69138")
    ax2.set_xlabel("IMS Timeline Sample (0=Oct 22 .. 29=Nov 25)")
    ax2.set_ylabel("RMS (g)")
    ax2_r = ax2.twinx()
    ax2_r.plot(t_idx, b3_kurt, linestyle="--", alpha=0.8, label="B3 Kurtosis", color="#114477")
    ax2_r.plot(t_idx, b4_kurt, linestyle=":", alpha=0.8, label="B4 Kurtosis", color="#993300")
    ax2_r.set_ylabel("Pearson Kurtosis")
    ax2.set_title("(b) IMS Degradation Trajectory (RMS & Kurtosis)")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc="upper left")

    # Panel (c): Bearing Characteristic Frequencies (Hz)
    fault_types = ["FTF", "BSF", "BPFO", "BPFI"]
    xf = np.arange(len(fault_types))
    cwru_0 = [kinematics["cwru_by_load"]["0hp"][k] for k in fault_types]
    cwru_3 = [kinematics["cwru_by_load"]["3hp"][k] for k in fault_types]
    ims_f = [kinematics["ims_2000rpm"][k] for k in fault_types]
    ax3.bar(xf - w, cwru_0, width=w, label="CWRU 0 HP (1797 RPM)", color="#6fa8dc")
    ax3.bar(xf, cwru_3, width=w, label="CWRU 3 HP (1730 RPM)", color="#2b5c8f")
    ax3.bar(xf + w, ims_f, width=w, label="IMS ZA-2115 (2000 RPM)", color="#cc0000")
    ax3.set_xticks(xf)
    ax3.set_xticklabels(fault_types)
    ax3.set_ylabel("Characteristic Frequency (Hz)")
    ax3.set_title("(c) Kinematic Fault Frequency Mismatch")
    ax3.legend(fontsize=8)
    for i, val in enumerate(ims_f):
        ax3.text(i + w, val + 4, f"{val:.0f}", ha="center", fontsize=8)

    fig.tight_layout()
    fig_path = out_dir / "phase3_domain_shift.png"
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("=== PART A: DOMAIN-SHIFT SUMMARY ===")
    print("Kinematics ratios (IMS / CWRU 3HP):", kinematics["ratio_ims_over_cwru_3hp"])
    print("CWRU train_312 overall:", cwru_all_train)
    print("CWRU test_117 overall:", cwru_all_test)
    for bk, bv in ims_stats["bearings"].items():
        print(f"IMS {bk} overall_30:", bv["overall_30"])
        for sn, sv in bv["stages"].items():
            print(f"  {sn}: rms={sv['rms_g_mean']}, kurt={sv['kurtosis_pearson_mean']}, centroid={sv['spectral_centroid_hz_mean']}, bands={sv['band_pct_mean']}")
    print("Saved:", json_path, "and", fig_path)


if __name__ == "__main__":
    main()
