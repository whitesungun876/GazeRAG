#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
analysis_query_groups.py

Group queries by whether they contain explicit anatomy terms, and compare
retrieval performance between two runs (e.g., hybrid vs hybrid+gaze_expansion).

Inputs:
- --testset: JSON or JSONL with fields:
    query_id (or id), query (text), relevant_docs (list of gold doc ids)
- --run-a: JSONL with per-query ranked docs:
    query_id (or id) and ranked_docs (list of doc ids) OR docs (list) OR results
- --run-b: same as run-a

Outputs:
- CSV summary per group: recall@1/5/10 for run-a and run-b + delta
- Also prints a concise summary.

Usage example:
python scripts/analysis_query_groups.py \
  --testset data/test/egd_test.json \
  --run-a experiments/runs/hybrid.jsonl \
  --run-b experiments/runs/hybrid_expansion.jsonl \
  --out experiments/analysis/query_group_compare.csv
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, List, Any, Tuple, Optional

import pandas as pd


DEFAULT_ANATOMY_TERMS = [
    # general
    "lung", "lungs", "lobe", "lobes", "thorax", "chest",
    # specific structures
    "left lung", "right lung", "upper lobe", "lower lobe", "middle lobe",
    "mediastinum", "cardiomediastinal", "heart", "cardiac", "aorta", "aortic",
    "pleura", "pleural", "diaphragm", "rib", "ribs", "trachea", "clavicle",
    # common radiology location cues
    "apex", "base", "hilum", "hilar",
]

# optional: patterns like "lul", "rul", "ll", "rl" etc.
DEFAULT_ANATOMY_REGEX = [
    r"\blul\b", r"\brul\b", r"\blll\b", r"\brll\b", r"\bml\b",
    r"\b(r|l)\s?(upper|lower)\s?lobe\b",
    r"\bleft\s+(upper|lower)\s+lobe\b",
    r"\bright\s+(upper|lower)\s+lobe\b",
]

K_LIST = [1, 5, 10]


def load_testset(path: str) -> Dict[str, Dict[str, Any]]:
    """
    Robust loader for:
      1) JSON list: [ {...}, {...} ]
      2) JSON dict with list field: {"queries":[...]} / {"data":[...]}
      3) Concatenated JSON objects (pretty-printed, multi-line), optionally separated by commas/newlines
    """
    out: Dict[str, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8-sig") as f:
        raw = f.read().strip()

    if not raw:
        print("[Testset] empty file")
        return out

    # 1) Try normal JSON first
    try:
        obj = json.loads(raw)
        rows = []
        if isinstance(obj, list):
            rows = obj
        elif isinstance(obj, dict):
            if "queries" in obj and isinstance(obj["queries"], list):
                rows = obj["queries"]
            elif "data" in obj and isinstance(obj["data"], list):
                rows = obj["data"]
            else:
                rows = [obj]
        else:
            rows = []

        for r in rows:
            if not isinstance(r, dict):
                continue
            qid = str(r.get("query_id", r.get("id", r.get("qid", ""))))
            if not qid:
                continue
            query = r.get("query", r.get("text", ""))
            gold = r.get("relevant_docs", r.get("gold", r.get("gold_docs", []))) or []
            out[qid] = {"query": query, "gold": list(gold)}

        print(f"[Testset] parsed={len(out)} (via json.loads whole file)")
        return out
    except Exception:
        pass

    # 2) Fallback: stream decode concatenated objects
    decoder = json.JSONDecoder()
    idx = 0
    n_obj = 0
    bad = 0
    L = len(raw)

    while idx < L:
        # skip whitespace and commas between objects
        while idx < L and raw[idx] in " \r\n\t,":
            idx += 1
        if idx >= L:
            break

        try:
            obj, end = decoder.raw_decode(raw, idx)
            idx = end
            n_obj += 1
        except Exception:
            # if we hit a non-JSON token, advance a bit to avoid infinite loop
            bad += 1
            idx += 1
            continue

        if not isinstance(obj, dict):
            continue

        qid = str(obj.get("query_id", obj.get("id", obj.get("qid", ""))))
        if not qid:
            continue
        query = obj.get("query", obj.get("text", ""))
        gold = obj.get("relevant_docs", obj.get("gold", obj.get("gold_docs", []))) or []
        out[qid] = {"query": query, "gold": list(gold)}

    print(f"[Testset] parsed={len(out)}  decoded_objects={n_obj}  bad_steps={bad}")
    return out


def load_run(path: str) -> Dict[str, Dict[str, Any]]:
    """
    Return dict: qid -> {
        "metrics": {...},
        "ranked_ids": [...]
    }
    """
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            qid = str(r.get("query_id"))
            if not qid:
                continue

            ranked_ids = []
            for it in r.get("ranked", []):
                if isinstance(it, dict) and "doc_id" in it:
                    ranked_ids.append(it["doc_id"])

            out[qid] = {
                "metrics": r.get("metrics", {}),
                "ranked_ids": ranked_ids,
            }
    return out


def is_anatomy_explicit(
    query: str,
    anatomy_terms: List[str],
    anatomy_regex: List[str],
) -> bool:
    q = (query or "").lower()

    for t in anatomy_terms:
        if t in q:
            return True

    for pat in anatomy_regex:
        if re.search(pat, q):
            return True

    return False


def recall_at_k(ranked: List[str], gold: List[str], k: int) -> float:
    if not gold:
        return 0.0
    topk = ranked[:k]
    gold_set = set(gold)
    hit = any(d in gold_set for d in topk)
    return 1.0 if hit else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", required=True)
    ap.add_argument("--run-a", required=True, help="baseline run jsonl")
    ap.add_argument("--run-b", required=True, help="gaze run jsonl")
    ap.add_argument("--out", required=True)

    ap.add_argument("--anatomy-terms", default=None,
                    help="comma-separated list to override default anatomy terms")
    ap.add_argument("--anatomy-regex", default=None,
                    help="comma-separated regex patterns to override default")
    args = ap.parse_args()

    anatomy_terms = DEFAULT_ANATOMY_TERMS
    anatomy_regex = DEFAULT_ANATOMY_REGEX
    if args.anatomy_terms:
        anatomy_terms = [x.strip().lower() for x in args.anatomy_terms.split(",") if x.strip()]
    if args.anatomy_regex:
        anatomy_regex = [x.strip() for x in args.anatomy_regex.split(",") if x.strip()]

    test = load_testset(args.testset)
    run_a = load_run(args.run_a)
    run_b = load_run(args.run_b)

    # only evaluate on intersection of qids present in test + both runs
    qids = sorted(set(test.keys()) & set(run_a.keys()) & set(run_b.keys()))
    if not qids:
        raise ValueError("No overlapping query_ids across testset and run files.")

    rows = []
    for qid in qids:
        qtext = test[qid]["query"]
        gold = test[qid]["gold"]

        group = "anatomy_explicit" if is_anatomy_explicit(qtext, anatomy_terms, anatomy_regex) else "anatomy_implicit"

        m_a = run_a[qid]["metrics"]
        m_b = run_b[qid]["metrics"]

        row = {"query_id": qid, "group": group, "query": qtext}
        row["recall@5_a"] = m_a.get("recall@5", 0.0)
        row["recall@5_b"] = m_b.get("recall@5", 0.0)
        row["delta_recall@5"] = row["recall@5_b"] - row["recall@5_a"]

        row["recall@10_a"] = m_a.get("recall@10", 0.0)
        row["recall@10_b"] = m_b.get("recall@10", 0.0)
        row["delta_recall@10"] = row["recall@10_b"] - row["recall@10_a"]
        rows.append(row)

    df = pd.DataFrame(rows)

    # group summary
    summary_rows = []
    for g, sub in df.groupby("group"):
        s = {"group": g, "n_queries": int(len(sub))}
        s["recall@5_a_mean"] = float(sub["recall@5_a"].mean())
        s["recall@5_b_mean"] = float(sub["recall@5_b"].mean())
        s["delta_recall@5_mean"] = float(sub["delta_recall@5"].mean())
        s["recall@10_a_mean"] = float(sub["recall@10_a"].mean())
        s["recall@10_b_mean"] = float(sub["recall@10_b"].mean())
        s["delta_recall@10_mean"] = float(sub["delta_recall@10"].mean())
        summary_rows.append(s)

    # overall row
    overall = {"group": "overall", "n_queries": int(len(df))}
    overall["recall@5_a_mean"] = float(df["recall@5_a"].mean())
    overall["recall@5_b_mean"] = float(df["recall@5_b"].mean())
    overall["delta_recall@5_mean"] = float(df["delta_recall@5"].mean())
    overall["recall@10_a_mean"] = float(df["recall@10_a"].mean())
    overall["recall@10_b_mean"] = float(df["recall@10_b"].mean())
    overall["delta_recall@10_mean"] = float(df["delta_recall@10"].mean())
    summary_rows.append(overall)

    out_df = pd.DataFrame(summary_rows)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out_df.to_csv(args.out, index=False)

    print("=== Query Group Analysis ===")
    print(f"Evaluated queries: {len(df)}")
    print(out_df.to_string(index=False))
    print(f"[OK] wrote: {args.out}")


if __name__ == "__main__":
    main()

