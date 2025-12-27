#!/usr/bin/env python3
import argparse
from pathlib import Path
import json
import pandas as pd

DEFAULT_ROIS = ["left_lung", "right_lung", "mediastanum", "aortic_knob"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roi-csv", type=Path, required=True,
                    help="data/processed/gaze_egd/gaze_tokens_with_roi.csv")
    ap.add_argument("--out-json", type=Path, required=True,
                    help="data/processed/gaze_egd/gaze_concepts.json")
    ap.add_argument("--rois", type=str, default=",".join(DEFAULT_ROIS))
    ap.add_argument("--min-frac", type=float, default=0.08,
                    help="keep ROI if gaze_frac >= min-frac")
    ap.add_argument("--topk", type=int, default=2,
                    help="always keep top-k ROIs by frac (after filtering NaNs)")
    args = ap.parse_args()

    rois = [r.strip() for r in args.rois.split(",") if r.strip()]
    df = pd.read_csv(args.roi_csv)
    if "id" not in df.columns:
        raise ValueError("roi-csv must have column 'id' (dicom_id).")

    out = {}
    for _, row in df.iterrows():
        case_id = str(row["id"])
        pairs = []
        for roi in rois:
            col = f"gaze_frac_{roi}"
            v = row.get(col, None)
            if pd.notna(v):
                pairs.append((roi, float(v)))

        if not pairs:
            out[case_id] = []
            continue

        pairs.sort(key=lambda x: x[1], reverse=True)

        # filter by min-frac
        kept_pairs = [(roi, frac) for roi, frac in pairs if frac >= args.min_frac]

        # ensure topk
        topk_pairs = pairs[:args.topk]
        for roi, frac in topk_pairs:
            if not any(r == roi for r, _ in kept_pairs):
                kept_pairs.append((roi, frac))

        # Sort kept pairs by frac descending
        kept_pairs.sort(key=lambda x: x[1], reverse=True)

        # Convert to list of dicts
        out[case_id] = [{"name": roi, "frac": frac} for roi, frac in kept_pairs]

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {args.out_json} with {len(out)} cases")

if __name__ == "__main__":
    main()
    

