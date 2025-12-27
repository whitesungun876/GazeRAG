#!/usr/bin/env python
import argparse, json, re
from pathlib import Path
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roi-csv", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--topk", type=int, default=4)
    ap.add_argument("--min-weight", type=float, default=0.0)
    ap.add_argument("--normalize", action="store_true", help="normalize weights to sum=1")
    ap.add_argument(
        "--no-normalize",
        action="store_true",
        help="Do not normalize gaze weights by sum; keep raw weights"
    )
    ap.add_argument("--use", choices=["frac", "sum"], default="frac",
                    help="use gaze_frac_* or gaze_sum_* as weights")
    args = ap.parse_args()

    df = pd.read_csv(args.roi_csv)

    if "id" not in df.columns:
        raise ValueError("roi-csv must have column 'id'")

    prefix = "gaze_frac_" if args.use == "frac" else "gaze_sum_"
    roi_cols = [c for c in df.columns if c.startswith(prefix)]

    if not roi_cols:
        raise ValueError(f"No columns starting with '{prefix}' found. Columns={list(df.columns)}")

    has_prefix = "roi_has_"
    has_cols = {c[len(has_prefix):]: c for c in df.columns if c.startswith(has_prefix)}

    out = {}
    for _, row in df.iterrows():
        cid = str(row["id"])
        pairs = []
        for c in roi_cols:
            roi = c[len(prefix):]  # left_lung / mediastanum ...
            w = row[c]
            try:
                w = float(w)
            except Exception:
                continue

            if roi in has_cols:
                try:
                    if int(row[has_cols[roi]]) == 0:
                        continue
                except Exception:
                    pass

            if w >= args.min_weight:
                pairs.append((roi, w))

        pairs.sort(key=lambda x: x[1], reverse=True)
        pairs = pairs[: args.topk]

        raw_weights = {roi: float(w) for roi, w in pairs}

        if not args.no_normalize:
            total = sum(raw_weights.values())
            if total > 1e-8:
                weights = {k: v / total for k, v in raw_weights.items()}
            else:
                weights = {}
        else:
            # no-normalize: keep raw weights
            weights = raw_weights.copy()

        out[cid] = weights

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"[OK] wrote {args.out_json} with {len(out)} cases")
    print(f"  used columns: {prefix}* (count={len(roi_cols)})")
    if has_cols:
        print(f"  applied roi_has_* filter (count={len(has_cols)})")

if __name__ == "__main__":
    main()
