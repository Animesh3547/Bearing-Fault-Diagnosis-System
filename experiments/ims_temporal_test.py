import argparse
import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

from src.config import CLASS_NAMES, IMS_1ST_TEST_DIR, MODEL_SAVE_PATH
from src.dataloader import get_test_transform
from src.ims_adapter import generate_ims_spectrogram
from src.model import BearingCNN


def run_ims_temporal_eval(
    ims_dir: Path = IMS_1ST_TEST_DIR,
    model_path: str = MODEL_SAVE_PATH,
    num_samples: int = 30,
):
    """Evaluate BearingCNN across evenly spaced IMS 1st_test files using true CLASS_NAMES."""
    device = torch.device("cpu")
    model = BearingCNN().to(device)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )
    model.eval()
    transform = get_test_transform()

    all_files = sorted(os.listdir(ims_dir))
    indices = np.linspace(0, len(all_files) - 1, num_samples, dtype=int).tolist()
    stage_size = num_samples // 3
    stages = [
        ("EARLY", indices[:stage_size]),
        ("MID", indices[stage_size : 2 * stage_size]),
        ("LATE", indices[2 * stage_size :]),
    ]

    print(f"IMS directory: {ims_dir} (total files={len(all_files)}, sampled={len(indices)})")
    print(f"True ImageFolder CLASS_NAMES order: {CLASS_NAMES}")

    results = {}
    for bearing_label, channel in [
        ("IMS Bearing 3 (channel=4, inner-fault run)", 4),
        ("IMS Bearing 4 (channel=6, ball-fault run)", 6),
    ]:
        print(f"\n=== {bearing_label} ===")
        stage_summary = {}
        for stage_name, stage_indices in stages:
            counts = {cls: 0 for cls in CLASS_NAMES}
            confidences = []
            for idx in stage_indices:
                file_path = ims_dir / all_files[idx]
                image = generate_ims_spectrogram(file_path=file_path, channel=channel)
                tensor = transform(image).unsqueeze(0).to(device)
                with torch.no_grad():
                    outputs = model(tensor)
                    probs = torch.softmax(outputs, dim=1)
                    conf, pred = torch.max(probs, dim=1)
                pred_name = CLASS_NAMES[pred.item()]
                counts[pred_name] += 1
                confidences.append(conf.item() * 100.0)
            mean_conf = float(np.mean(confidences))
            stage_summary[stage_name] = {"counts": counts, "mean_conf": mean_conf}
            print(
                f"  {stage_name} ({all_files[stage_indices[0]]}..{all_files[stage_indices[-1]]}): "
                f"counts={counts}, mean_conf={mean_conf:.2f}%"
            )
        results[bearing_label] = stage_summary

    return results


def main():
    parser = argparse.ArgumentParser(description="Run IMS cross-domain temporal evaluation.")
    parser.add_argument("--ims-dir", default=str(IMS_1ST_TEST_DIR))
    parser.add_argument("--model-path", default=MODEL_SAVE_PATH)
    parser.add_argument("--num-samples", type=int, default=30)
    args = parser.parse_args()
    run_ims_temporal_eval(
        ims_dir=Path(args.ims_dir),
        model_path=args.model_path,
        num_samples=args.num_samples,
    )


if __name__ == "__main__":
    main()
