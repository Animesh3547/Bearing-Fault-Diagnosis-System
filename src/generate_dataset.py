import argparse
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
import scipy.io as sio
from scipy.signal import spectrogram

from src.config import (
    CLASS_NAMES,
    CLEAN_SPECTROGRAM_DIR,
    CWRU_MANIFEST_PATH,
    CWRU_RAW_DIR,
    FS,
    NOVERLAP,
    NPERSEG,
    STEP_SIZE,
    WINDOW_SIZE,
)


def load_manifest(manifest_path: Path = CWRU_MANIFEST_PATH) -> dict:
    """Load the CWRU split manifest JSON."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def verify_manifest(
    manifest: dict,
    cwru_root: Path = CWRU_RAW_DIR,
) -> dict:
    """Assert split isolation, unique mat_keys, disjoint loads, and disk integrity."""
    entries = manifest["entries"]
    window_size = manifest["window_size"]
    step_size = manifest["step_size"]

    train_entries = [e for e in entries if e["split"] == "train"]
    test_entries = [e for e in entries if e["split"] == "test"]

    train_filenames = {Path(e["rel_path"]).name for e in train_entries}
    test_filenames = {Path(e["rel_path"]).name for e in test_entries}
    assert train_filenames.isdisjoint(test_filenames), (
        f"Filename overlap between train and test: {train_filenames & test_filenames}"
    )

    train_keys = [e["mat_key"] for e in train_entries]
    test_keys = [e["mat_key"] for e in test_entries]
    assert len(train_keys) == len(set(train_keys)), (
        f"Duplicate mat_key within train: {train_keys}"
    )
    assert len(test_keys) == len(set(test_keys)), (
        f"Duplicate mat_key within test: {test_keys}"
    )
    assert set(train_keys).isdisjoint(set(test_keys)), (
        f"mat_key overlap between train and test: {set(train_keys) & set(test_keys)}"
    )

    train_loads = {e["load_hp"] for e in train_entries}
    test_loads = {e["load_hp"] for e in test_entries}
    assert train_loads == {0, 1, 2}, f"Unexpected train loads: {train_loads}"
    assert test_loads == {3}, f"Unexpected test loads: {test_loads}"
    assert train_loads.isdisjoint(test_loads), "Load overlap between train and test"

    per_split_counts = {
        "train": {c: 0 for c in CLASS_NAMES},
        "test": {c: 0 for c in CLASS_NAMES},
    }

    for entry in entries:
        mat_path = Path(cwru_root) / entry["rel_path"]
        assert mat_path.exists(), f"Missing .mat file on disk: {mat_path}"

        vars_info = {name: shape for name, shape, _ in sio.whosmat(mat_path)}
        mat_key = entry["mat_key"]
        assert mat_key in vars_info, f"{mat_key} not found in {mat_path}"

        raw_len = max(vars_info[mat_key])
        used_len = entry["used_length"]
        assert raw_len >= used_len, (
            f"{mat_path} key {mat_key} has length {raw_len} < {used_len}"
        )

        computed_win = ((used_len - window_size) // step_size) + 1
        assert computed_win == entry["expected_windows"], (
            f"Window mismatch for {mat_path}: {computed_win} != {entry['expected_windows']}"
        )
        per_split_counts[entry["split"]][entry["class_name"]] += computed_win

    expected = manifest["expected_totals"]
    for split in ("train", "test"):
        split_entries = train_entries if split == "train" else test_entries
        assert len(split_entries) == expected[split]["files"], (
            f"{split} file count mismatch: {len(split_entries)} != {expected[split]['files']}"
        )
        total_windows = sum(per_split_counts[split].values())
        assert total_windows == expected[split]["windows"], (
            f"{split} window count mismatch: {total_windows} != {expected[split]['windows']}"
        )
        for cls, exp_win in expected[split]["per_class"].items():
            assert per_split_counts[split][cls] == exp_win, (
                f"{split}/{cls} window mismatch: {per_split_counts[split][cls]} != {exp_win}"
            )

    return {
        "train_files": len(train_entries),
        "test_files": len(test_entries),
        "train_loads": sorted(train_loads),
        "test_loads": sorted(test_loads),
        "per_split_counts": per_split_counts,
        "train_windows": sum(per_split_counts["train"].values()),
        "test_windows": sum(per_split_counts["test"].values()),
    }


def generate_from_manifest(
    manifest_path: Path = CWRU_MANIFEST_PATH,
    cwru_root: Path = CWRU_RAW_DIR,
    output_base_dir: Path = CLEAN_SPECTROGRAM_DIR,
) -> dict:
    """Verify CWRU manifest and render STFT spectrogram PNGs into output_base_dir."""
    manifest = load_manifest(manifest_path)
    summary = verify_manifest(manifest, cwru_root=cwru_root)

    fs = manifest.get("sampling_rate_hz", FS)
    window_size = manifest.get("window_size", WINDOW_SIZE)
    step_size = manifest.get("step_size", STEP_SIZE)
    nperseg = manifest.get("nperseg", NPERSEG)
    noverlap = manifest.get("noverlap", NOVERLAP)

    output_base_dir = Path(output_base_dir)
    image_counter = {
        split: {cls: 0 for cls in CLASS_NAMES}
        for split in ("train", "test")
    }

    for split in ("train", "test"):
        for cls in CLASS_NAMES:
            (output_base_dir / split / cls).mkdir(parents=True, exist_ok=True)

    for entry in manifest["entries"]:
        split = entry["split"]
        cls = entry["class_name"]
        mat_path = Path(cwru_root) / entry["rel_path"]
        data = sio.loadmat(mat_path)
        signal = data[entry["mat_key"]].squeeze()[: entry["used_length"]]

        num_windows = ((len(signal) - window_size) // step_size) + 1
        for i in range(num_windows):
            start = i * step_size
            segment = signal[start : start + window_size]

            frequencies, times, Sxx = spectrogram(
                segment,
                fs=fs,
                nperseg=nperseg,
                noverlap=noverlap,
            )
            Sxx = np.log(Sxx + 1e-10)

            image_counter[split][cls] += 1
            save_name = f"{cls}_{image_counter[split][cls]:05d}.png"
            save_path = output_base_dir / split / cls / save_name

            fig = plt.figure(figsize=(4, 4))
            plt.pcolormesh(times, frequencies, Sxx, shading="gouraud")
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
            plt.close(fig)

    print("DATASET GENERATION COMPLETE (MANIFEST-VERIFIED)")
    for split in ("train", "test"):
        print(f"{split.upper()}: {image_counter[split]} (total={sum(image_counter[split].values())})")
    return {"summary": summary, "generated": image_counter}


def main():
    parser = argparse.ArgumentParser(description="Verify CWRU manifest and generate clean spectrograms.")
    parser.add_argument("--manifest", default=str(CWRU_MANIFEST_PATH))
    parser.add_argument("--cwru-dir", default=str(CWRU_RAW_DIR))
    parser.add_argument("--output-dir", default=str(CLEAN_SPECTROGRAM_DIR))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    manifest = load_manifest(Path(args.manifest))
    summary = verify_manifest(manifest, cwru_root=Path(args.cwru_dir))
    print("MANIFEST VERIFICATION PASSED:", summary)
    if not args.verify_only:
        generate_from_manifest(
            manifest_path=Path(args.manifest),
            cwru_root=Path(args.cwru_dir),
            output_base_dir=Path(args.output_dir),
        )


if __name__ == "__main__":
    main()
