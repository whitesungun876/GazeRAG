#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fuse_gaze_readers.py

Fuse multiple gaze concept priors into a consensus prior.

Input: one or more JSON files, each:
  {id: {concept: weight}}

Modes:
- mean (default): average weights across readers (missing -> 0), then (optional) normalize per id.
- max: take max weight per concept across readers.
- soft_vote: same as mean (alias)

Single reader case:
- outputs identical priors (identity fusion)

Run (single):
python scripts/fuse_gaze_readers.py \
  --inputs data/processed/gaze_egd/gaze_concepts_v2_weighted.json \
  --out data/processed/gaze_egd/gaze_concepts_consensus.json \
  --mode mean --normalize

Run (multi):
python scripts/fuse_gaze_readers.py \
  --inputs r1.json,r2.json,r3.json \
  --out consensus.json \
  --mode mean --normalize --top-k 10 --min-weight 0.02
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict, Counter
from typing import Dict, List


def ensure_dir(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


def load_json(path: str) -> Dict[str, Dict[str, float]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out: Dict[str, Dict[str, float]] = {}
    for k, v in data.items():
        kk = str(k)
        if isinstance(v, dict):
            vv = {}
            for c, w in v.items():
                try:
                    vv[str(c)] = float(w)
                except Exception:
                    vv[str(c)] = 0.0
            out[kk] = vv
        else:
            out[kk] = {}
    return out


def normalize_weights(d: Dict[str, float]) -> Dict[str, float]:
    s = sum(max(0.0, float(v)) for v in d.values())
    if s <= 1e-12:
        return d
    return {k: float(v) / s for k, v in d.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, help="comma-separated list of concepts json files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats-out", default=None)

    ap.add_argument("--mode", choices=["mean", "max", "soft_vote"], default="mean")
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--min-weight", type=float, default=0.0)

    args = ap.parse_args()

    input_paths = [p.strip() for p in args.inputs.split(",") if p.strip()]
    if not input_paths:
        raise ValueError("No inputs provided")

    readers = [load_json(p) for p in input_paths]

    # union of ids
    all_ids = set()
    for r in readers:
        all_ids |= set(r.keys())

    consensus: Dict[str, Dict[str, float]] = {}
    global_freq = Counter()

    for sid in sorted(all_ids):
        if args.mode in ("mean", "soft_vote"):
            acc = defaultdict(float)
            for r in readers:
                cw = r.get(sid, {})
                for c, w in cw.items():
                    acc[c] += float(w)
            # average across readers (missing treated as 0)
            out_w = {c: (w / len(readers)) for c, w in acc.items()}
        else:  # max
            acc = defaultdict(float)
            for r in readers:
                cw = r.get(sid, {})
                for c, w in cw.items():
                    acc[c] = max(acc[c], float(w))
            out_w = dict(acc)

        # filter
        out_w = {c: w for c, w in out_w.items() if w >= args.min_weight}

        # normalize
        if args.normalize:
            out_w = normalize_weights(out_w)

        # top-k
        if args.top_k and args.top_k > 0 and len(out_w) > args.top_k:
            items = sorted(out_w.items(), key=lambda x: x[1], reverse=True)[: args.top_k]
            out_w = dict(items)

        consensus[sid] = out_w
        if out_w:
            global_freq.update(list(out_w.keys()))

    ensure_dir(args.out)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(consensus, f, ensure_ascii=False, indent=2)

    stats = {
        "inputs": [os.path.abspath(p) for p in input_paths],
        "mode": args.mode,
        "normalize": bool(args.normalize),
        "top_k": int(args.top_k),
        "min_weight": float(args.min_weight),
        "n_readers": len(readers),
        "n_ids": len(consensus),
        "n_nonempty": sum(1 for v in consensus.values() if v),
        "top_concepts_global": global_freq.most_common(30),
        "note": "single-reader -> identity fusion" if len(readers) == 1 else None,
    }

    if args.stats_out:
        ensure_dir(args.stats_out)
        with open(args.stats_out, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

    print("=== fuse_gaze_readers done ===")
    print(f"Readers: {len(readers)} | ids: {len(consensus)} | nonempty: {stats['n_nonempty']}")
    if len(readers) == 1:
        print("[NOTE] Single-reader input: output equals input (identity fusion).")
    print("Top concepts:", stats["top_concepts_global"][:10])
    print(f"[OK] wrote: {args.out}")
    if args.stats_out:
        print(f"[OK] wrote: {args.stats_out}")


if __name__ == "__main__":
    main()





