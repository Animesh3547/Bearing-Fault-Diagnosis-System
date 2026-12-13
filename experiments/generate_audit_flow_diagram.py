"""Generate the IEEE-palette 1-page audit & ablation flow diagram via crisp vector SVG + headless Chromium."""

import html
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from PIL import Image, ImageChops

from src.config import OUTPUTS_DIR, PROJECT_ROOT

DOCS_DIR = PROJECT_ROOT / "docs"

# Locked IEEE Publication Color Palette
NAVY_EDGE = "#1B365D"
NAVY_FILL = "#EEF3F8"
AMBER_EDGE = "#7C4718"
AMBER_FILL = "#FBF5EE"
CRIMSON_EDGE = "#8B1E1E"
CRIMSON_FILL = "#FDF2F2"
SLATE_EDGE = "#4A4A4A"
SLATE_FILL = "#F4F4F4"
TEXT_DARK = "#1F2937"
TEXT_MUTED = "#444444"


def find_browser() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        shutil.which("msedge"),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    raise RuntimeError("No headless Chromium/Edge executable found for SVG rasterization.")


def svg_box(
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    edge: str,
    fill: str,
    dashed: bool = False,
    title_color: str | None = None,
    title_size: float = 12.0,
    body_size: float = 10.2,
    header_pad: float = 28.0,
) -> str:
    tc = title_color or TEXT_DARK
    dash_attr = ' stroke-dasharray="6,4"' if dashed else ""
    parts = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" ry="5" '
        f'fill="{fill}" stroke="{edge}" stroke-width="1.35"{dash_attr}/>',
        f'<text x="{x + w / 2:.1f}" y="{y + 20}" text-anchor="middle" '
        f'font-size="{title_size}" font-weight="700" fill="{tc}">{html.escape(title)}</text>',
    ]
    if lines:
        y0 = y + header_pad + 14
        avail = h - (header_pad + 20)
        step = avail / max(len(lines), 1)
        for i, line in enumerate(lines):
            ly = y0 + i * step + step * 0.30
            parts.append(
                f'<text x="{x + w / 2:.1f}" y="{ly:.1f}" text-anchor="middle" '
                f'font-size="{body_size}" fill="{TEXT_MUTED}">{html.escape(line)}</text>'
            )
    return "\n  ".join(parts)


def svg_arrow(
    pts: list[tuple[float, float]],
    color: str,
    marker_id: str,
    dashed: bool = False,
    label: tuple[float, float, str] | None = None,
    label_lines: list[str] | None = None,
    lw: float = 1.35,
) -> str:
    d = "M " + " L ".join(f"{px:.1f} {py:.1f}" for px, py in pts)
    dash = ' stroke-dasharray="5,3.5"' if dashed else ""
    out = [
        f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{lw}"{dash} '
        f'marker-end="url(#{marker_id})"/>'
    ]
    if label is not None:
        lx, ly, txt = label
        lines = label_lines if label_lines else [txt]
        bw = max(len(s) for s in lines) * 5.6 + 10
        bh = len(lines) * 12.5 + 4
        out.append(
            f'<rect x="{lx - bw / 2:.1f}" y="{ly - bh / 2:.1f}" width="{bw:.1f}" '
            f'height="{bh:.1f}" rx="2" fill="#FFFFFF" opacity="0.94"/>'
        )
        for idx, s in enumerate(lines):
            ty = ly - (len(lines) - 1) * 6.0 + idx * 12.0 + 3.5
            out.append(
                f'<text x="{lx:.1f}" y="{ty:.1f}" text-anchor="middle" '
                f'font-size="9.3" font-weight="600" fill="{color}">{html.escape(s)}</text>'
            )
    return "\n  ".join(out)


def build_svg(ab: dict, ds: dict) -> tuple[str, int, int]:
    leg = ab["frozen_legacy"]
    abl_a = ab["ablation_a_log_stft_aug"]
    abl_b = ab["ablation_b_hilbert_env_aug"]
    agg_a = abl_a["aggregate"]
    agg_b = abl_b["aggregate"]
    ratios = ds["kinematics"]["ratio_ims_over_cwru_3hp"]

    W, H = 1360, 620
    elems = []

    # Arrowhead markers
    markers = [
        ("arr_slate", SLATE_EDGE),
        ("arr_navy", NAVY_EDGE),
        ("arr_amber", AMBER_EDGE),
        ("arr_crimson", CRIMSON_EDGE),
        ("arr_charcoal", "#222222"),
    ]
    defs = ["<defs>"]
    for mid, col in markers:
        defs.append(
            f'  <marker id="{mid}" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">'
            f'<polygon points="0 0.5, 7.5 3, 0 5.5" fill="{col}"/></marker>'
        )
    defs.append("</defs>")

    # Subtle Top Header Strip (Dashed Calibration / Split Manifest Store)
    elems.append(
        svg_box(
            365, 16, 620, 64,
            "Locked CWRU Single-Rig Split & Commissioning Protocol (configs/cwru_split_manifest.json)",
            [
                "29 .mat files (DE_time, 12 kHz) · Train: 21 files @ 0–2 HP (312 win) · Test: 8 files @ unseen 3 HP (117 win)",
                "Zero filename or mat_key leakage (fixed Normal_2hp X099_DE_time & 3rd outer file) · Evaluated across 3 seeds [42, 123, 999]",
            ],
            SLATE_EDGE, SLATE_FILL, dashed=True, title_size=11.5, body_size=9.7, header_pad=24.0,
        )
    )

    # Row 1: Legacy PNG Audit Path (y=124, h=124)
    # Input node on Left (spanning left entry visually)
    elems.append(
        svg_box(
            20, 212, 148, 146,
            "Raw Vibration Window",
            [
                "12,000 samples (1.0 s)",
                "12 kHz (CWRU) or",
                "resampled 20k->12k (IMS)",
                "Raw RMS g logged",
            ],
            SLATE_EDGE, SLATE_FILL, title_size=11.5, body_size=9.8, header_pad=30.0,
        )
    )

    # Legacy Branch (Row 1: y=120, h=114)
    elems.append(
        svg_box(
            224, 120, 216, 114,
            "Legacy PNG Renderer",
            [
                "STFT (nperseg=256, ov=128)",
                "log(Sxx + 1e-10) -> pcolormesh",
                "Auto-clim 8-bit PNG (128x128)",
            ],
            SLATE_EDGE, SLATE_FILL, title_size=11.5, body_size=9.8,
        )
    )
    elems.append(
        svg_box(
            492, 120, 240, 114,
            "Legacy BearingCNN (4.20M)",
            [
                "2x Conv + Flatten(32768)->FC1",
                "99.87% params in dense FC1",
                f"100% CWRU · {leg['permutation']['time_acc_mean']:.0f}% Time-Scramble",
            ],
            SLATE_EDGE, SLATE_FILL, title_size=11.5, body_size=9.8,
        )
    )
    elems.append(
        svg_box(
            786, 120, 242, 114,
            "Legacy Shortcut Failures",
            [
                f"Gain 0.01x->100x: 3/4 flips (L1={leg['gain_scaling']['mean_l1_diff']:.2f})",
                f"Shift -16 px: {leg['worst_shift']['accuracy_pct']:.2f}% (ECE {leg['worst_shift']['ece_10bin']:.2f})",
                f"Noise: 100% inner · Zeros: 98.3% norm",
            ],
            CRIMSON_EDGE, CRIMSON_FILL, title_color=CRIMSON_EDGE, title_size=11.5, body_size=9.8,
        )
    )

    # Shared Physics Preprocessing Box (Middle-Bottom Left: x=224, y=288, w=216, h=222)
    elems.append(
        svg_box(
            224, 290, 216, 218,
            "Direct Signal & Phys Aug",
            [
                "Zero-mean / Unit-RMS",
                "(explicit zero-signal guard)",
                "Raw RMS logged externally",
                "Train-only Physics Aug:",
                "0.1–10x gain, ±10% speed-warp,",
                "5–20 dB AWGN, SpecAug mask",
            ],
            NAVY_EDGE, NAVY_FILL, title_color=NAVY_EDGE, title_size=11.5, body_size=9.7, header_pad=30.0,
        )
    )

    # Row 2: Ablation A (Direct float32 Log-STFT + CompactGAPCNN, y=266, h=114)
    elems.append(
        svg_box(
            492, 266, 240, 114,
            "Abl A: Log-STFT GAP-CNN",
            [
                "Direct float32 (1x129x92), NO PNG",
                "Rel-dB [-60, 0] dB -> [-1, 1]",
                f"CompactGAPCNN: {abl_a['param_count']:,} (-99.44%)",
            ],
            NAVY_EDGE, NAVY_FILL, title_color=NAVY_EDGE, title_size=11.5, body_size=9.8,
        )
    )
    elems.append(
        svg_box(
            786, 266, 242, 114,
            "Ablation A Verified Metrics",
            [
                f"Clean 117: {agg_a['clean_117']['accuracy_pct']['mean']:.2f}±{agg_a['clean_117']['accuracy_pct']['std']:.2f}%",
                f"Gain Flips: 0/4 (L1={agg_a['gain_scaling']['mean_l1_diff']['mean']:.4f})",
                f"5 dB MCC: {agg_a['raw_snr']['5']['mcc']['mean']:.3f} · Shift: {agg_a['worst_shift']['accuracy_pct']['mean']:.1f}%",
            ],
            NAVY_EDGE, NAVY_FILL, title_color=NAVY_EDGE, title_size=11.5, body_size=9.8,
        )
    )

    # Row 3: Ablation B (Hilbert Envelope 0-600 Hz + CompactGAPCNN, y=412, h=114)
    elems.append(
        svg_box(
            492, 412, 240, 114,
            "Abl B: Hilbert Env GAP-CNN",
            [
                "|Hilbert(x_norm)|² - mean (0–600 Hz)",
                "Direct float32 (1x52x22), NO PNG",
                f"CompactGAPCNN: {abl_b['param_count']:,} (-99.44%)",
            ],
            AMBER_EDGE, AMBER_FILL, title_color=AMBER_EDGE, title_size=11.5, body_size=9.8,
        )
    )
    elems.append(
        svg_box(
            786, 412, 242, 114,
            "Ablation B Verified Metrics",
            [
                f"Clean 117: {agg_b['clean_117']['accuracy_pct']['mean']:.2f}±{agg_b['clean_117']['accuracy_pct']['std']:.2f}%",
                f"Gain Flips: 0/4 (L1={agg_b['gain_scaling']['mean_l1_diff']['mean']:.4f})",
                f"0 dB MCC: {agg_b['raw_snr']['0']['mcc']['mean']:.3f} (Best) · Ball weak",
            ],
            AMBER_EDGE, AMBER_FILL, title_color=AMBER_EDGE, title_size=11.5, body_size=9.8,
        )
    )

    # Right Terminal Column: Physical Cross-Domain & Closed-World Wall (x=1080, y=120, w=260, h=406)
    b3_rms_rho = leg["ims"]["bearing_3_ch4"]["spearman_rms_vs_time"]["rho"]
    b4_rms_rho = leg["ims"]["bearing_4_ch6"]["spearman_rms_vs_time"]["rho"]
    elems.append(
        svg_box(
            1080, 120, 260, 406,
            "Cross-Domain & Softmax Wall",
            [
                "CWRU vs. IMS Physical Shift:",
                f"· Kinematics: BPFO {ratios['BPFO']:.2f}x, BPFI {ratios['BPFI']:.2f}x",
                "· Noise floor: +15.5 to +22.2 dB",
                "· 4.5–6 kHz energy: 25x–85x higher",
                "· EDM slots vs. natural spall growth",
                "IMS Zero-Shot Collapse (n=30):",
                "· Legacy target recall: 0/30 (B3 & B4)",
                "· Abl A & B misfire >90% on early healthy",
                f"· Physical Raw RMS rho: +{b3_rms_rho:.3f} / +{b4_rms_rho:.3f}",
                "Closed-World Softmax Hazard:",
                "· White noise (>0.80): 100% alarm (All)",
                "-> Mandates Signal-Health / OOD Gate",
                "   + Baseline Calibration (BEAM)",
            ],
            CRIMSON_EDGE, CRIMSON_FILL, title_color=CRIMSON_EDGE, title_size=12.0, body_size=9.6, header_pad=32.0,
        )
    )

    # --- Orthogonal Arrows (Zero Box Crossings) ---
    # Manifest dashed arrows down to Raw Vibration Window (left) and Legacy/Protocol (center)
    elems.append(svg_arrow([(365, 48), (94, 48), (94, 212)], SLATE_EDGE, "arr_slate", dashed=True, label=(215, 48, "312 Train / 117 Test")))
    elems.append(svg_arrow([(612, 80), (612, 120)], SLATE_EDGE, "arr_slate", dashed=True, label=(680, 99, "3-Seed Protocol")))

    # Input -> Legacy & Shared Prep
    elems.append(svg_arrow([(168, 255), (196, 255), (196, 177), (224, 177)], "#222222", "arr_charcoal"))
    elems.append(svg_arrow([(168, 305), (196, 305), (196, 399), (224, 399)], NAVY_EDGE, "arr_navy", label=(196, 355, ""), label_lines=["Direct", "Tensor"]))

    # Row 1 internal arrows
    elems.append(svg_arrow([(440, 177), (492, 177)], SLATE_EDGE, "arr_slate", label=(466, 162, "PNG")))
    elems.append(svg_arrow([(732, 177), (786, 177)], CRIMSON_EDGE, "arr_crimson", label=(759, 162, "Probes")))
    elems.append(svg_arrow([(1028, 177), (1080, 177)], CRIMSON_EDGE, "arr_crimson"))

    # Shared Prep -> Row 2 & Row 3
    elems.append(svg_arrow([(440, 352), (466, 352), (466, 323), (492, 323)], NAVY_EDGE, "arr_navy", label=(466, 305, "STFT")))
    elems.append(svg_arrow([(440, 444), (466, 444), (466, 469), (492, 469)], AMBER_EDGE, "arr_amber", label=(466, 486, "Env")))

    # Row 2 & 3 -> Outcome & Wall
    elems.append(svg_arrow([(732, 323), (786, 323)], NAVY_EDGE, "arr_navy", label=(759, 308, "3 seeds")))
    elems.append(svg_arrow([(1028, 323), (1080, 323)], CRIMSON_EDGE, "arr_crimson"))

    elems.append(svg_arrow([(732, 469), (786, 469)], AMBER_EDGE, "arr_amber", label=(759, 454, "3 seeds")))
    elems.append(svg_arrow([(1028, 469), (1080, 469)], CRIMSON_EDGE, "arr_crimson"))

    # Bottom Compact Legend Strip (y=564)
    legend_items = [
        (SLATE_EDGE, SLATE_FILL, "Data Split / Legacy Baseline"),
        (NAVY_EDGE, NAVY_FILL, "Ablation A: Direct float32 Log-STFT + Phys Aug"),
        (AMBER_EDGE, AMBER_FILL, "Ablation B: Direct float32 Hilbert Env (0–600 Hz) + Phys Aug"),
        (CRIMSON_EDGE, CRIMSON_FILL, "Forensic Failure Modes / OOD & Domain-Shift Wall"),
    ]
    lx = 60
    for ed, fl, lbl in legend_items:
        elems.append(f'<rect x="{lx}" y="566" width="18" height="14" rx="3" fill="{fl}" stroke="{ed}" stroke-width="1.3"/>')
        elems.append(f'<text x="{lx + 25}" y="577" font-size="10.2" fill="{TEXT_DARK}">{html.escape(lbl)}</text>')
        lx += 315

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'style="background:#FFFFFF;font-family:Arial,Helvetica,sans-serif;">\n'
        + "\n  ".join(defs)
        + "\n  "
        + "\n  ".join(elems)
        + "\n</svg>\n"
    )
    return svg, W, H


def crop_and_save_300dpi(raw_png: Path, out_paths: list[Path], pad: int = 18) -> tuple[int, int]:
    with Image.open(raw_png) as img:
        rgb = img.convert("RGB")
        bg = Image.new("RGB", rgb.size, (255, 255, 255))
        diff = ImageChops.difference(rgb, bg)
        bbox = diff.getbbox()
        if bbox:
            x0, y0, x1, y1 = bbox
            box = (
                max(0, x0 - pad),
                max(0, y0 - pad),
                min(rgb.width, x1 + pad),
                min(rgb.height, y1 + pad),
            )
            cropped = rgb.crop(box)
        else:
            cropped = rgb
        for p in out_paths:
            p.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(p, dpi=(300, 300))
        return cropped.size


def main():
    with open(OUTPUTS_DIR / "phase3" / "domain_shift_metrics.json", "r", encoding="utf-8") as f:
        ds = json.load(f)
    with open(OUTPUTS_DIR / "phase3" / "ablation_metrics.json", "r", encoding="utf-8") as f:
        ab = json.load(f)

    svg_str, W, H = build_svg(ab, ds)
    browser = find_browser()

    out_svg = OUTPUTS_DIR / "phase3" / "audit_pipeline_overview.svg"
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(svg_str, encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmpd:
        html_path = Path(tmpd) / "diagram.html"
        raw_png = Path(tmpd) / "raw.png"
        html_path.write_text(
            f'<!DOCTYPE html><html><body style="margin:0;padding:0;background:#fff;">{svg_str}</body></html>',
            encoding="utf-8",
        )
        cmd = [
            browser,
            "--headless",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--window-size={W + 40},{H + 40}",
            "--force-device-scale-factor=3",
            f"--screenshot={raw_png}",
            html_path.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not raw_png.exists():
            raise RuntimeError(f"Browser screenshot failed: rc={res.returncode} err={res.stderr}")

        out_p3 = OUTPUTS_DIR / "phase3" / "audit_pipeline_overview.png"
        out_docs = DOCS_DIR / "figures" / "audit" / "audit_pipeline_overview.png"
        size = crop_and_save_300dpi(raw_png, [out_p3, out_docs])
        print(f"Rendered {out_docs} ({size[0]}x{size[1]} px @ 300 DPI, {out_docs.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
