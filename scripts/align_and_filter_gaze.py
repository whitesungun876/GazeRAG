#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
align_and_filter_gaze.py

EGD-CXR gaze preprocessing:
- Load raw fixations (CSV)
- Compute tracking loss per group (study/query)
- Filter out groups with loss > threshold
- (Optional) timestamp alignment within +/- max_offset_ms if span timestamps provided

This script is robust to column naming differences by auto-detecting columns.

Typical inputs in your repo:
- data/external/EGD-CXR/fixations.csv
- data/external/EGD-CXR/eye_gaze.csv

Outputs:
- aligned_fixations.csv (filtered rows; optionally aligned)
- filtered_groups.json (IDs removed)
- gaze_preproc_stats.json

Run:
python scripts/align_and_filter_gaze.py \
  --in data/external/EGD-CXR/fixations.csv \
  --out-csv data/processed/gaze_egd/aligned_fixations.csv \
  --out-filtered data/processed/gaze_egd/filtered_groups.json \
  --out-stats data/processed/gaze_egd/gaze_preproc_stats.json \
  --max-tracking-loss 0.2
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd


# -------- column detection --------
CAND_GROUP = ["query_id", "study_id", "dicom_id", "image_id", "uid", "exam_id", "case_id"]
CAND_TIME = ["t", "time", "timestamp", "ts", "fix_time", "time_ms", "time_s"]
CAND_X = ["x", "x_px", "xpos", "gaze_x", "norm_x"]
CAND_Y = ["y", "y_px", "ypos", "gaze_y", "norm_y"]
CAND_VALID = ["valid", "is_valid", "track_valid", "tracked", "gaze_valid"]
CAND_MISSING = ["missing", "is_missing", "track_missing", "lost", "is_lost"]
CAND_EVENT = ["span_id", "token_id", "report_token_id", "report_span_id"]  # optional


def pick_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return cols[cand.lower()]
    return None


def ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="input fixations CSV")
    ap.add_argument("--out-csv", required=True, help="output filtered/aligned CSV")
    ap.add_argument("--out-filtered", required=True, help="output filtered group IDs JSON")
    ap.add_argument("--out-stats", required=True, help="output stats JSON")

    ap.add_argument("--group-col", default=None, help="override group column (e.g., query_id)")
    ap.add_argument("--time-col", default=None, help="override time column")
    ap.add_argument("--x-col", default=None)
    ap.add_argument("--y-col", default=None)
    ap.add_argument("--valid-col", default=None)
    ap.add_argument("--missing-col", default=None)

    ap.add_argument("--max-tracking-loss", type=float, default=0.2)
    ap.add_argument("--min-fixations-per-group", type=int, default=5)

    # Alignment (optional; only works if you have external span timestamps table)
    ap.add_argument("--spans-csv", default=None, help="optional report spans CSV with timestamps")
    ap.add_argument("--span-group-col", default=None, help="group col in spans (defaults to group-col)")
    ap.add_argument("--span-id-col", default="span_id")
    ap.add_argument("--span-time-col", default=None, help="timestamp col in spans")
    ap.add_argument("--max-offset-ms", type=float, default=100.0)

    args = ap.parse_args()

    df = pd.read_csv(args.inp)
    # detect columns
    group_col = args.group_col or pick_col(df, CAND_GROUP)
    time_col = args.time_col or pick_col(df, CAND_TIME)
    x_col = args.x_col or pick_col(df, CAND_X)
    y_col = args.y_col or pick_col(df, CAND_Y)
    valid_col = args.valid_col or pick_col(df, CAND_VALID)
    missing_col = args.missing_col or pick_col(df, CAND_MISSING)

    if group_col is None:
        raise ValueError(f"Could not detect group column. Please pass --group-col. Available: {list(df.columns)}")
    if x_col is None or y_col is None:
        raise ValueError(f"Could not detect x/y columns. Please pass --x-col/--y-col. Available: {list(df.columns)}")

    # Compute "is_missing" per row
    # Priority: explicit missing_col > valid_col > NaN in x/y
    is_missing = None
    if missing_col is not None:
        is_missing = df[missing_col].astype(str).str.lower().isin(["1", "true", "t", "yes", "y"])
    elif valid_col is not None:
        is_missing = ~df[valid_col].astype(str).str.lower().isin(["1", "true", "t", "yes", "y"])
    else:
        is_missing = df[x_col].isna() | df[y_col].isna()

    df["_is_missing"] = is_missing.astype(int)

    # basic stats
    n_rows = int(len(df))
    n_groups = int(df[group_col].nunique(dropna=True))

    # per-group tracking loss
    g = df.groupby(group_col, dropna=True)
    group_size = g.size()
    group_missing = g["_is_missing"].sum()
    group_loss = (group_missing / group_size).fillna(1.0)

    # filter criteria
    too_small = group_size < args.min_fixations_per_group
    too_lost = group_loss > args.max_tracking_loss
    bad_groups = set(group_loss[too_small | too_lost].index.astype(str).tolist())

    df[group_col] = df[group_col].astype(str)
    before_groups = df[group_col].nunique()
    df_f = df[~df[group_col].isin(bad_groups)].copy()
    after_groups = df_f[group_col].nunique()

    # Optional alignment to spans
    aligned = False
    aligned_col = None
    if args.spans_csv:
        if time_col is None:
            raise ValueError("Need a time column in fixations for alignment. Pass --time-col.")
        spans = pd.read_csv(args.spans_csv)

        span_group_col = args.span_group_col or group_col
        span_time_col = args.span_time_col or pick_col(spans, CAND_TIME)
        if span_group_col not in spans.columns:
            raise ValueError(f"span_group_col={span_group_col} not in spans.csv columns")
        if span_time_col is None:
            raise ValueError("Could not detect span time column. Pass --span-time-col.")
        if args.span_id_col not in spans.columns:
            raise ValueError(f"span_id_col={args.span_id_col} not in spans.csv columns")

        # normalize types
        spans[span_group_col] = spans[span_group_col].astype(str)
        df_f[time_col] = pd.to_numeric(df_f[time_col], errors="coerce")
        spans[span_time_col] = pd.to_numeric(spans[span_time_col], errors="coerce")

        # For each fixation, find nearest span timestamp within max offset
        aligned_ids = []
        offsets = []
        for gid, sub in df_f.groupby(group_col):
            ssub = spans[spans[span_group_col] == str(gid)]
            if ssub.empty:
                aligned_ids.extend([None] * len(sub))
                offsets.extend([None] * len(sub))
                continue
            s_times = ssub[span_time_col].values
            s_ids = ssub[args.span_id_col].astype(str).values

            # nearest neighbor
            tvals = sub[time_col].values
            # compute argmin |t - s|
            # O(n*m) is ok for small; if huge, vectorize later
            for t in tvals:
                if pd.isna(t):
                    aligned_ids.append(None)
                    offsets.append(None)
                    continue
                diffs = abs(s_times - t)
                j = int(diffs.argmin())
                off = float(diffs[j])
                if off <= args.max_offset_ms:
                    aligned_ids.append(str(s_ids[j]))
                    offsets.append(off)
                else:
                    aligned_ids.append(None)
                    offsets.append(off)

        aligned_col = "aligned_span_id"
        df_f[aligned_col] = aligned_ids
        df_f["aligned_offset_ms"] = offsets
        aligned = True

    # write outputs
    ensure_dir(args.out_csv)
    ensure_dir(args.out_filtered)
    ensure_dir(args.out_stats)

    df_f.to_csv(args.out_csv, index=False)

    with open(args.out_filtered, "w", encoding="utf-8") as f:
        json.dump(
            {
                "bad_groups": sorted(list(bad_groups)),
                "n_bad_groups": len(bad_groups),
                "criteria": {
                    "max_tracking_loss": args.max_tracking_loss,
                    "min_fixations_per_group": args.min_fixations_per_group,
                },
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    stats = {
        "input": os.path.abspath(args.inp),
        "n_rows_in": n_rows,
        "n_groups_in": n_groups,
        "group_col": group_col,
        "time_col": time_col,
        "x_col": x_col,
        "y_col": y_col,
        "valid_col": valid_col,
        "missing_col": missing_col,
        "filter": {
            "max_tracking_loss": args.max_tracking_loss,
            "min_fixations_per_group": args.min_fixations_per_group,
            "n_bad_groups": len(bad_groups),
            "n_groups_before": int(before_groups),
            "n_groups_after": int(after_groups),
            "n_rows_after": int(len(df_f)),
        },
        "alignment": {
            "enabled": bool(args.spans_csv),
            "aligned": aligned,
            "aligned_col": aligned_col,
            "max_offset_ms": args.max_offset_ms,
        },
    }
    # include distribution snapshots
    stats["loss_summary"] = {
        "loss_mean": float(group_loss.mean()),
        "loss_p50": float(group_loss.quantile(0.50)),
        "loss_p90": float(group_loss.quantile(0.90)),
        "loss_p99": float(group_loss.quantile(0.99)),
        "min_group_size": int(group_size.min()),
        "p50_group_size": float(group_size.quantile(0.50)),
        "max_group_size": int(group_size.max()),
    }

    with open(args.out_stats, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("=== align_and_filter_gaze done ===")
    print(f"Input rows: {n_rows} | groups: {n_groups}")
    print(f"Filtered bad groups: {len(bad_groups)} | rows after: {len(df_f)} | groups after: {after_groups}")
    if aligned:
        n_aligned = int(df_f[aligned_col].notna().sum()) if aligned_col else 0
        print(f"Alignment: ON | aligned rows: {n_aligned} / {len(df_f)}")
    else:
        print("Alignment: OFF")
    print(f"[OK] wrote: {args.out_csv}")
    print(f"[OK] wrote: {args.out_filtered}")
    print(f"[OK] wrote: {args.out_stats}")


if __name__ == "__main__":
    main()





