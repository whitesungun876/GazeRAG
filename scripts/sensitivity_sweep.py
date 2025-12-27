#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sensitivity_sweep.py

Sweep gaze concept extraction hyperparams already present in
data/processed/gaze_egd/gaze_tokens_with_roi.csv (EGD ROI-summary table),
then run retrieval and collect metrics.

It groups rows by (sigma, min_duration, use_duration_weight) by default.

Pipeline per setting:
  ROI-summary table (subset by setting)
    -> concepts.json  (id -> {roi: weight})
    -> run_gazerag_full.py --gaze-concepts concepts.json --mode <mode>
    -> parse metrics json
  finally:
    -> sweep_results.csv

Run example:
python scripts/sensitivity_sweep.py \
  --roi-table data/processed/gaze_egd/gaze_tokens_with_roi.csv \
  --corpus data/processed/corpus_chunks_tagged.jsonl \
  --testset data/processed/egd_test.jsonl \
  --run-script scripts/run_gazerag_full.py \
  --mode hybrid_expansion \
  --outdir experiments/sweeps/egd_roi_sweep \
  --min-weight 0.05 --top-k 6 --normalize \
  --max-settings 0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd


ROI_CANON = {
    "mediastanum": "mediastinum",
}


def canonicalize_roi(name: str) -> str:
    name = str(name).strip().lower()
    return ROI_CANON.get(name, name)


def ensure_dir(p: str) -> None:
    os.makedirs(os.path.abspath(p), exist_ok=True)


def normalize_weights(d: Dict[str, float]) -> Dict[str, float]:
    s = sum(max(0.0, float(v)) for v in d.values())
    if s <= 1e-12:
        return d
    return {k: float(v) / s for k, v in d.items()}


def extract_concepts_from_roi_summary(
    df_setting: pd.DataFrame,
    id_col: str,
    weight_source: str,
    min_weight: float,
    top_k: int,
    normalize: bool,
    drop_discarded: bool,
) -> Dict[str, Dict[str, float]]:
    if drop_discarded and "eye_tracking_data_discarded" in df_setting.columns:
        df_setting = df_setting[df_setting["eye_tracking_data_discarded"].astype(bool) == False].copy()  # noqa: E712

    prefix = "gaze_sum_" if weight_source == "gaze_sum" else "gaze_frac_"
    roi_cols = [c for c in df_setting.columns if c.startswith(prefix)]
    if not roi_cols:
        raise ValueError(f"No ROI columns found with prefix '{prefix}'")

    col_to_roi = {c: canonicalize_roi(c[len(prefix):]) for c in roi_cols}

    concepts: Dict[str, Dict[str, float]] = {}
    for _, row in df_setting.iterrows():
        sid = str(row[id_col])
        weights: Dict[str, float] = {}
        for c in roi_cols:
            roi = col_to_roi[c]
            try:
                v = float(row[c])
            except Exception:
                continue

            # NEW: skip NaN/inf
            if pd.isna(v) or (not math.isfinite(v)):
                continue

            if v <= 0:
                continue
            if v < min_weight:
                continue
            weights[roi] = v

        if normalize:
            weights = normalize_weights(weights)
        if top_k and top_k > 0 and len(weights) > top_k:
            items = sorted(weights.items(), key=lambda x: x[1], reverse=True)[:top_k]
            weights = dict(items)

        concepts[sid] = weights

    return concepts


def run_retrieval(
    run_script: str,
    corpus: str,
    testset: str,
    gaze_concepts_json: str,
    mode: str,
    out_run: str,
    out_metrics: str,
) -> None:
    cmd = [
        "python",
        run_script,
        "--corpus",
        corpus,
        "--testset",
        testset,
        "--gaze-concepts",
        gaze_concepts_json,
        "--mode",
        mode,
        "--out",
        out_run,
        "--metrics-out",
        out_metrics,
    ]
    cmd += [
        "--corpus-id-field", "chunk_id",
        "--corpus-text-field", "text_content",
        "--corpus-anatomy-field", "anatomy_tag_weights",
        "--test-id-field", "query_id",
        "--test-query-field", "query",
        "--test-gold-field", "relevant_docs",
    ]

    subprocess.run(cmd, check=True)


def load_metrics(path: str) -> Dict[str, float]:
    with open(path, "r", encoding="utf-8") as f:
        m = json.load(f)
    # keep numeric leafs only
    out = {}
    for k, v in m.items():
        if isinstance(v, (int, float)):
            out[k] = float(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roi-table", required=True, help="gaze_tokens_with_roi.csv (ROI-summary)")
    ap.add_argument("--corpus", required=True, help="tagged corpus jsonl")
    ap.add_argument("--testset", required=True, help="egd_test json/jsonl")
    ap.add_argument("--run-script", required=True, help="scripts/run_gazerag_full.py")
    ap.add_argument("--mode", default="hybrid_expansion", help="retrieval mode to run per setting")
    ap.add_argument("--outdir", required=True)

    ap.add_argument("--id-col", default="id")
    ap.add_argument("--group-cols", default="sigma,min_duration,use_duration_weight",
                    help="comma-separated cols to define a setting")
    ap.add_argument("--weight-source", choices=["gaze_sum", "gaze_frac"], default="gaze_frac")
    ap.add_argument("--min-weight", type=float, default=0.05)
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--drop-discarded", action="store_true")

    ap.add_argument("--max-settings", type=int, default=0, help="0 = run all settings")
    args = ap.parse_args()

    ensure_dir(args.outdir)

    df = pd.read_csv(args.roi_table)
    for c in args.group_cols.split(","):
        c = c.strip()
        if c and c not in df.columns:
            raise ValueError(f"group-col '{c}' not found in ROI table columns")

    group_cols = [c.strip() for c in args.group_cols.split(",") if c.strip()]
    if args.id_col not in df.columns:
        raise ValueError(f"id-col '{args.id_col}' not found in ROI table columns")

    # Enumerate settings
    settings = df[group_cols].drop_duplicates().sort_values(group_cols).reset_index(drop=True)
    if args.max_settings and args.max_settings > 0:
        settings = settings.head(args.max_settings)

    rows_out = []
    for idx, srow in settings.iterrows():
        setting = {c: srow[c] for c in group_cols}

        # subset df for this setting
        mask = pd.Series([True] * len(df))
        for c in group_cols:
            mask = mask & (df[c] == srow[c])
        df_setting = df[mask].copy()

        setting_name = "__".join([f"{c}={str(setting[c])}" for c in group_cols]).replace(" ", "")
        setting_dir = os.path.join(args.outdir, setting_name)
        ensure_dir(setting_dir)

        concepts_path = os.path.join(setting_dir, "gaze_concepts.json")
        run_path = os.path.join(setting_dir, "run.jsonl")
        metrics_path = os.path.join(setting_dir, "metrics.json")

        concepts = extract_concepts_from_roi_summary(
            df_setting=df_setting,
            id_col=args.id_col,
            weight_source=args.weight_source,
            min_weight=args.min_weight,
            top_k=args.top_k,
            normalize=args.normalize,
            drop_discarded=args.drop_discarded,
        )
        with open(concepts_path, "w", encoding="utf-8") as f:
            json.dump(concepts, f, ensure_ascii=False, indent=2)

        # run retrieval
        run_retrieval(
            run_script=args.run_script,
            corpus=args.corpus,
            testset=args.testset,
            gaze_concepts_json=concepts_path,
            mode=args.mode,
            out_run=run_path,
            out_metrics=metrics_path,
        )

        metrics = load_metrics(metrics_path)
        out_row = {"setting": setting_name, **setting, "n_rows": int(len(df_setting))}
        out_row.update(metrics)
        rows_out.append(out_row)

        print(f"[DONE] {setting_name} | rows={len(df_setting)}")

    df_out = pd.DataFrame(rows_out)
    csv_path = os.path.join(args.outdir, "sweep_results.csv")
    df_out.to_csv(csv_path, index=False)

    print("\n=== sensitivity_sweep done ===")
    print(f"Settings run: {len(df_out)}")
    print(f"[OK] wrote: {csv_path}")


if __name__ == "__main__":
    main()

