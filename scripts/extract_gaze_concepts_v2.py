#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_gaze_concepts_v2.py (EGD ROI-summary version)

Input: aggregated gaze ROI table (one row per sample) like your:
  columns include:
    - id (sample/group id)
    - gaze_sum_<roi>, gaze_frac_<roi>, roi_has_<roi>

Output:
  - JSON: {id: {concept: weight}}
  - Stats JSON (optional)

Key features:
- Choose weight source: gaze_sum_* or gaze_frac_*
- Optional filtering:
    - drop rows where eye_tracking_data_discarded == True
    - drop rows where roi_missing_heatmap == True
- Top-k + min-weight
- Normalize weights per id
- Canonicalize ROI names (fix typos like mediastanum -> mediastinum)

Run:
python scripts/extract_gaze_concepts_v2.py \
  --in data/processed/gaze_egd/gaze_tokens_with_roi.csv \
  --out data/processed/gaze_egd/gaze_concepts_v2_weighted.json \
  --stats-out data/processed/gaze_egd/gaze_concepts_v2_stats.json \
  --id-col id \
  --weight-source gaze_frac \
  --min-weight 0.05 \
  --top-k 6 \
  --normalize \
  --drop-discarded
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from typing import Dict, List, Tuple

import pandas as pd


ROI_CANON = {
    # typo fix
    "mediastanum": "mediastinum",
    # you can add more canonicalizations here
}

def canonicalize_roi(name: str) -> str:
    name = str(name).strip().lower()
    name = ROI_CANON.get(name, name)
    return name

def ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

def normalize_weights(d: Dict[str, float]) -> Dict[str, float]:
    s = sum(max(0.0, float(v)) for v in d.values())
    if s <= 1e-12:
        return d
    return {k: float(v) / s for k, v in d.items()}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats-out", default=None)

    ap.add_argument("--id-col", default="id")

    ap.add_argument("--weight-source", choices=["gaze_sum", "gaze_frac"], default="gaze_frac")
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument(
        "--no-normalize",
        action="store_true",
        help="Do not normalize gaze weights by sum; keep raw weights"
    )
    ap.add_argument("--top-k", type=int, default=0, help="0 = keep all")
    ap.add_argument("--min-weight", type=float, default=0.0, help="drop concepts below this (pre-normalize)")

    ap.add_argument("--drop-discarded", action="store_true", help="drop rows where eye_tracking_data_discarded==True")
    ap.add_argument("--drop-missing-heatmap", action="store_true", help="drop rows where roi_missing_heatmap==True")

    ap.add_argument("--include-rois", default=None, help="comma-separated allowlist of roi names (optional)")
    ap.add_argument("--exclude-rois", default=None, help="comma-separated blocklist of roi names (optional)")

    args = ap.parse_args()

    df = pd.read_csv(args.inp)

    if args.id_col not in df.columns:
        raise ValueError(f"id-col {args.id_col} not in columns: {df.columns.tolist()}")

    # Optional row filters
    if args.drop_discarded and "eye_tracking_data_discarded" in df.columns:
        df = df[df["eye_tracking_data_discarded"].astype(bool) == False].copy()  # noqa: E712

    if args.drop_missing_heatmap and "roi_missing_heatmap" in df.columns:
        df = df[df["roi_missing_heatmap"].astype(bool) == False].copy()  # noqa: E712

    # Determine ROI columns
    prefix = "gaze_sum_" if args.weight_source == "gaze_sum" else "gaze_frac_"
    roi_cols = [c for c in df.columns if c.startswith(prefix)]

    if not roi_cols:
        raise ValueError(f"No ROI columns found with prefix '{prefix}'. Columns={df.columns.tolist()}")

    # Allow/block lists
    allow = None
    if args.include_rois:
        allow = set(canonicalize_roi(x) for x in args.include_rois.split(",") if x.strip())
    block = set()
    if args.exclude_rois:
        block = set(canonicalize_roi(x) for x in args.exclude_rois.split(",") if x.strip())

    concepts: Dict[str, Dict[str, float]] = {}
    global_freq = Counter()
    n_rows = int(len(df))
    n_nonempty = 0

    # Precompute mapping col->roi_name
    col_to_roi = {}
    for c in roi_cols:
        roi = canonicalize_roi(c[len(prefix):])
        col_to_roi[c] = roi

    for _, row in df.iterrows():
        sid = str(row[args.id_col])

        weights: Dict[str, float] = {}
        for c in roi_cols:
            roi = col_to_roi[c]
            if allow is not None and roi not in allow:
                continue
            if roi in block:
                continue

            v = row[c]
            try:
                fv = float(v)
            except Exception:
                continue
            if fv <= 0:
                continue
            if fv < float(args.min_weight):
                continue
            weights[roi] = fv

        raw_weights = weights.copy()
        if not args.no_normalize:
            total = sum(raw_weights.values())
            if total > 1e-8:
                weights = {k: v / total for k, v in raw_weights.items()}
            else:
                weights = {}
        else:
            # no-normalize: keep raw weights
            weights = raw_weights.copy()

        if args.top_k and args.top_k > 0 and len(weights) > args.top_k:
            items = sorted(weights.items(), key=lambda x: x[1], reverse=True)[: args.top_k]
            weights = dict(items)

        concepts[sid] = weights
        if weights:
            n_nonempty += 1
            global_freq.update(list(weights.keys()))

    ensure_dir(args.out)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(concepts, f, ensure_ascii=False, indent=2)

    stats = {
        "input": os.path.abspath(args.inp),
        "n_rows_used": n_rows,
        "id_col": args.id_col,
        "weight_source": args.weight_source,
        "normalize": bool(args.normalize),
        "top_k": int(args.top_k),
        "min_weight": float(args.min_weight),
        "drop_discarded": bool(args.drop_discarded),
        "drop_missing_heatmap": bool(args.drop_missing_heatmap),
        "n_ids": len(concepts),
        "n_nonempty": n_nonempty,
        "roi_cols_found": roi_cols,
        "top_concepts_global": global_freq.most_common(30),
        "canonicalization": ROI_CANON,
    }

    if args.stats_out:
        ensure_dir(args.stats_out)
        with open(args.stats_out, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

    print("=== extract_gaze_concepts_v2 done (EGD ROI-summary) ===")
    print(f"Rows used: {n_rows} | ids: {len(concepts)} | non-empty: {n_nonempty}")
    print("Top concepts:", stats["top_concepts_global"][:10])
    print(f"[OK] wrote: {args.out}")
    if args.stats_out:
        print(f"[OK] wrote: {args.stats_out}")


if __name__ == "__main__":
    main()
