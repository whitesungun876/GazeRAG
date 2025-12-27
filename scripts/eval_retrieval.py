#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path
from statistics import mean, pstdev

def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def build_qrels(test_data):
    """
    test_data: list of dicts, each has query_id and relevant_docs (list of chunk_id)
    """
    qrels = {}
    for item in test_data:
        qid = str(item.get("query_id", item.get("id", "")))
        rel = item.get("relevant_docs", item.get("relevant", [])) or []
        qrels[qid] = set(map(str, rel))
    return qrels

def extract_ranked_chunk_ids(run_obj):
    """
    Supports:
      - run_obj is list[dict] with keys: query_id, topk (list of dict containing chunk_id)
      - or run_obj has key "results" containing that list
    Returns: dict[qid] -> list[chunk_id] (ranked)
    """
    if isinstance(run_obj, dict) and "results" in run_obj:
        run_list = run_obj["results"]
    else:
        run_list = run_obj

    ranked = {}
    if not isinstance(run_list, list):
        raise ValueError("Run file format unexpected: expected a list or {'results': list}.")

    for item in run_list:
        qid = str(item.get("query_id", item.get("id", "")))
        topk = item.get("topk", item.get("hits", item.get("retrieved", []))) or []
        chunk_ids = []
        for h in topk:
            if isinstance(h, dict) and "chunk_id" in h:
                chunk_ids.append(str(h["chunk_id"]))
            elif isinstance(h, str):
                chunk_ids.append(h)
        ranked[qid] = chunk_ids
    return ranked

def dcg_binary(ranked_ids, rel_set, k):
    s = 0.0
    for i, cid in enumerate(ranked_ids[:k]):
        if cid in rel_set:
            s += 1.0 / math.log2(i + 2)   # standard discount
    return s

def ndcg_binary(ranked_ids, rel_set, k):
    if not rel_set:
        return None
    dcg = dcg_binary(ranked_ids, rel_set, k)
    ideal = [1.0] * min(len(rel_set), k)
    idcg = 0.0
    for i, rel in enumerate(ideal):
        idcg += 1.0 / math.log2(i + 2)   # standard discount
    return dcg / idcg if idcg > 0 else 0.0

def recall_at_k(ranked_ids, rel_set, k):
    if not rel_set:
        return None
    hit = sum(1 for cid in ranked_ids[:k] if cid in rel_set)
    return hit / len(rel_set)

def jaccard_at_k(a_ids, b_ids, k):
    A = set(a_ids[:k])
    B = set(b_ids[:k])
    if not A and not B:
        return 1.0
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)

def summarize(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": mean(vals), "std": pstdev(vals), "n": len(vals)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, required=True, help="test json with relevant_docs")
    ap.add_argument("--run", type=Path, required=True, help="run output json (baseline or rerank)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--compare", type=Path, default=None, help="optional: another run json to compute Jaccard@K")
    ap.add_argument("--out", type=Path, default=None, help="optional: write metrics json")
    ap.add_argument("--gaze-concepts", type=Path, default=None, help="optional: weighted gaze concepts json to filter queries")
    args = ap.parse_args()

    test = load_json(args.test)
    qrels = build_qrels(test)

    run = load_json(args.run)
    ranked = extract_ranked_chunk_ids(run)

    # Filter: only keep queries with gaze ROI signal
    valid_ids = set(qrels.keys())
    if args.gaze_concepts is not None:
        weighted_gaze = load_json(args.gaze_concepts)
        valid_ids = {k for k, v in weighted_gaze.items() if len(v) > 0}
        # Only evaluate queries that have both qrels and gaze signal
        valid_ids = valid_ids & set(qrels.keys())
        print(f"[INFO] Filtered to {len(valid_ids)} queries with gaze ROI signal (from {len(qrels)} total)")

    # compute metrics per query
    ndcgs, recalls = [], []
    per_query = {}
    evaluated = 0

    for qid, rel_set in qrels.items():
        if qid not in valid_ids:
            continue
        evaluated += 1
        r = ranked.get(qid, [])
        n = ndcg_binary(r, rel_set, args.k)
        rc = recall_at_k(r, rel_set, args.k)
        ndcgs.append(n)
        recalls.append(rc)
        per_query[qid] = {"ndcg": n, "recall": rc, "rel_size": len(rel_set), "topk_len": len(r)}

    summary = {
        "run": str(args.run),
        "k": args.k,
        "ndcg": summarize(ndcgs),
        "recall": summarize(recalls),
        "num_queries_in_test": len(qrels),
        "num_queries_evaluated": evaluated,
        "num_queries_in_run": len(ranked),
    }

    # optional compare for overlap/stability proxy
    if args.compare is not None:
        run2 = load_json(args.compare)
        ranked2 = extract_ranked_chunk_ids(run2)
        jaccs = []
        for qid in valid_ids:
            jaccs.append(jaccard_at_k(ranked.get(qid, []), ranked2.get(qid, []), args.k))
        summary["jaccard_vs_compare"] = {
            "compare": str(args.compare),
            "jaccard": summarize(jaccs),
        }

    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            json.dump({"summary": summary, "per_query": per_query}, f, indent=2, ensure_ascii=False)
        print(f"[OK] wrote metrics: {args.out}")

if __name__ == "__main__":
    main()

