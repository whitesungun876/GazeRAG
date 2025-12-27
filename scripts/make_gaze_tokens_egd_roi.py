#!/usr/bin/env python3
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm


DEFAULT_ROIS = ["left_lung", "right_lung", "mediastanum", "aortic_knob"]


def load_mask(mask_path: Path, target_hw: tuple[int, int]) -> np.ndarray | None:
    """
    Load ROI mask png as boolean mask aligned to heatmap size.
    """
    if not mask_path.exists():
        return None

    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None

    H, W = target_hw
    if m.shape != (H, W):
        # Nearest to preserve mask edges
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)

    return (m > 0)


def compute_roi_stats(heat: np.ndarray, roi_mask: np.ndarray | None) -> tuple[float | None, float | None]:
    total = float(heat.sum())
    if total <= 0 or roi_mask is None:
        return None, None

    roi_sum = float(heat[roi_mask].sum())
    roi_frac = roi_sum / total if total > 0 else None
    return roi_sum, roi_frac


def main():
    ap = argparse.ArgumentParser("Compute EGD-CXR ROI gaze tokens using ROI mask PNGs.")
    ap.add_argument("--gaze-csv", type=Path, required=True, help="data/processed/gaze_egd/gaze_tokens.csv")
    ap.add_argument("--heatmap-dir", type=Path, required=True, help="data/processed/gaze_egd/heatmaps")
    ap.add_argument("--egd-root", type=Path, required=True, help="data/external/EGD-CXR")
    ap.add_argument("--roi-dirname", type=str, default="audio_segmentation_transcripts",
                    help="Folder under egd-root containing per-dicom_id ROI masks.")
    ap.add_argument("--rois", type=str, default=",".join(DEFAULT_ROIS),
                    help="Comma-separated ROI names (expects <roi>.png in each case folder).")
    ap.add_argument("--out-csv", type=Path, default=None, help="Output CSV path (default next to gaze-csv).")
    ap.add_argument("--out-jsonl", type=Path, default=None, help="Optional JSONL output.")
    args = ap.parse_args()

    rois = [r.strip() for r in args.rois.split(",") if r.strip()]
    if not rois:
        raise ValueError("No ROIs provided.")

    df = pd.read_csv(args.gaze_csv)
    if "id" not in df.columns:
        raise ValueError("gaze_csv must contain column 'id' (dicom_id).")

    roi_root = args.egd_root / args.roi_dirname
    if not roi_root.exists():
        raise FileNotFoundError(f"ROI root not found: {roi_root}")

    out_csv = args.out_csv
    if out_csv is None:
        out_csv = args.gaze_csv.parent / "gaze_tokens_with_roi.csv"

    out_jsonl = args.out_jsonl

    records = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="ROI tokens"):
        dicom_id = str(row["id"])
        heat_path = args.heatmap_dir / f"{dicom_id}.npy"
        if not heat_path.exists():
            # keep row but mark ROI as None
            rec = dict(row)
            for roi in rois:
                rec[f"gaze_sum_{roi}"] = None
                rec[f"gaze_frac_{roi}"] = None
            rec["roi_total_sum"] = float(row.get("gaze_sum_total", 0.0)) if "gaze_sum_total" in row else None
            rec["roi_missing_heatmap"] = True
            records.append(rec)
            continue

        heat = np.load(heat_path).astype(np.float32)
        H, W = heat.shape
        total = float(heat.sum())

        case_dir = roi_root / dicom_id
        rec = dict(row)
        rec["roi_total_sum"] = total
        rec["roi_missing_heatmap"] = False

        for roi in rois:
            mask_path = case_dir / f"{roi}.png"
            mask = load_mask(mask_path, (H, W))
            roi_sum, roi_frac = compute_roi_stats(heat, mask)
            rec[f"gaze_sum_{roi}"] = roi_sum
            rec[f"gaze_frac_{roi}"] = roi_frac
            rec[f"roi_has_{roi}"] = bool(mask is not None)

        records.append(rec)

    out_df = pd.DataFrame(records)
    out_df.to_csv(out_csv, index=False)
    print(f"[OK] wrote: {out_csv}")

    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[OK] wrote: {out_jsonl}")

    # quick sanity summary
    frac_cols = [f"gaze_frac_{r}" for r in rois if f"gaze_frac_{r}" in out_df.columns]
    if frac_cols:
        print("\n[Sanity] mean(frac):")
        print(out_df[frac_cols].astype(float).mean(numeric_only=True).to_string())


if __name__ == "__main__":
    main()





