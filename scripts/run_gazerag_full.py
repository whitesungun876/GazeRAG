#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_gazerag_full.py

Full GazeRAG retrieval pipeline (paper-aligned):

Base retriever:
  - BM25 (sparse) -> Dense rerank (bi-encoder) -> Cross-encoder rerank (optional)

Integration strategies:
  - Query Expansion (append top-M gaze anatomy tokens, weighted repetition)
  - Feature-based reranking with gaze priors:
      similarity(gaze_concepts, doc_anatomy_tags) fused with retriever score (linear)
  - Sparse + Dense Fusion (BM25 + Dense) with per-query normalization

Inputs (recommended schema):
  - corpus.jsonl: {"doc_id": str/int, "text": str, "anatomy_tag_weights": {tag: weight} OPTIONAL}
  - test.json/jsonl: [{"query_id": str/int, "query": str, "gold_doc_ids": [...] OPTIONAL}, ...]
  - gaze_concepts.json: {query_id: {tag: weight} OR [tag1, tag2, ...]}

Outputs:
  - results.jsonl: one line per query, with ranked list and per-stage scores
  - metrics.json (optional): if gold_doc_ids provided, compute Recall/MRR/nDCG

Dependencies:
  pip install numpy tqdm sentence-transformers rank-bm25
  (optional) pip install faiss-cpu

Notes:
- This script is self-contained and intentionally conservative/transparent for reproducibility.
- Replace field names via CLI args if your jsonl uses different keys.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from tqdm import tqdm

# BM25
from rank_bm25 import BM25Okapi

# Dense bi-encoder + cross-encoder
from sentence_transformers import SentenceTransformer, CrossEncoder

# Optional FAISS
try:
    import faiss  # type: ignore
    _HAVE_FAISS = True
except Exception:
    faiss = None
    _HAVE_FAISS = False


# -----------------------------
# IO helpers
# -----------------------------
def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def write_jsonl(path: str, rows: Iterable[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# -----------------------------
# Text + tokenization
# -----------------------------
_NONWORD = re.compile(r"[^a-z0-9_]+")

def tokenize_list(text: str) -> List[str]:
    """Simple tokenizer for BM25. Keep it deterministic."""
    if not text:
        return []
    t = text.lower().replace("\n", " ")
    t = _NONWORD.sub(" ", t)
    return [x for x in t.split() if x]

def normalize_whitespace(text: str) -> str:
    return " ".join((text or "").split())


# -----------------------------
# Gaze concept helpers
# -----------------------------
def concepts_to_weight_dict(
    concepts: Union[None, List[str], Dict[str, Any]],
    default_weight: float = 1.0,
) -> Dict[str, float]:
    if concepts is None:
        return {}
    if isinstance(concepts, list):
        return {str(k): float(default_weight) for k in concepts}
    if isinstance(concepts, dict):
        out = {}
        for k, v in concepts.items():
            try:
                out[str(k)] = float(v)
            except Exception:
                out[str(k)] = float(default_weight)
        return out
    return {}

def topk_concepts(concept_w: Dict[str, float], k: int) -> List[Tuple[str, float]]:
    items = [(t, float(w)) for t, w in concept_w.items()]
    items.sort(key=lambda x: x[1], reverse=True)
    return items[:k]

def expand_query_with_concepts(
    query: str,
    concept_w: Dict[str, float],
    max_expand_tokens: int = 6,
    repeat_max: int = 4,
) -> str:
    """
    Weighted repetition expansion:
      - take top M concepts
      - normalize weights to [0,1]
      - map to repetition count [1..repeat_max]
    """
    q = normalize_whitespace(query)
    if not concept_w or max_expand_tokens <= 0:
        return q

    top = topk_concepts(concept_w, max_expand_tokens)
    weights = np.array([w for _, w in top], dtype=np.float32)
    if np.all(weights <= 0):
        reps = [1] * len(top)
    else:
        w_min, w_max = float(weights.min()), float(weights.max())
        if abs(w_max - w_min) < 1e-8:
            reps = [min(2, repeat_max)] * len(top)
        else:
            w_norm = (weights - w_min) / (w_max - w_min)
            reps = [1 + int(round(x * (repeat_max - 1))) for x in w_norm]

    expanded_tokens = []
    for (tok, _), r in zip(top, reps):
        expanded_tokens.extend([tok] * max(1, int(r)))

    return normalize_whitespace(q + " " + " ".join(expanded_tokens))


# -----------------------------
# Anatomy tag similarity (feature-based rerank)
# -----------------------------
def weighted_jaccard(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    keys = set(a) | set(b)
    inter = 0.0
    union = 0.0
    for k in keys:
        av = max(0.0, float(a.get(k, 0.0)))
        bv = max(0.0, float(b.get(k, 0.0)))
        inter += min(av, bv)
        union += max(av, bv)
    return float(inter / union) if union > 1e-8 else 0.0


# -----------------------------
# Scoring normalization + fusion
# -----------------------------
def minmax_norm(arr: Sequence[float]) -> List[float]:
    if not arr:
        return []
    mn, mx = float(min(arr)), float(max(arr))
    if abs(mx - mn) < 1e-12:
        return [0.0 for _ in arr]
    return [(float(x) - mn) / (mx - mn) for x in arr]

def fuse_scores_minmax(
    ids_a: Sequence[Any],
    scores_a: Sequence[float],
    ids_b: Sequence[Any],
    scores_b: Sequence[float],
    w_a: float,
    w_b: float,
) -> Dict[Any, float]:
    """
    Per-query minmax normalize each score list on its own candidate set union.
    Missing scores treated as 0.0 before normalization (reasonable for topN retrieval lists).
    """
    dict_a = {i: float(s) for i, s in zip(ids_a, scores_a)}
    dict_b = {i: float(s) for i, s in zip(ids_b, scores_b)}
    all_ids = list(set(dict_a) | set(dict_b))

    a_list = [dict_a.get(i, 0.0) for i in all_ids]
    b_list = [dict_b.get(i, 0.0) for i in all_ids]
    a_n = minmax_norm(a_list)
    b_n = minmax_norm(b_list)

    fused = {}
    for i, an, bn in zip(all_ids, a_n, b_n):
        fused[i] = float(w_a) * float(an) + float(w_b) * float(bn)
    return fused


# -----------------------------
# BM25
# -----------------------------
@dataclass
class BM25Index:
    bm25: BM25Okapi
    doc_ids: List[Any]
    tokenized_corpus: List[List[str]]

def build_bm25_index(texts: List[str], doc_ids: List[Any]) -> BM25Index:
    tokenized = [tokenize_list(t) for t in texts]
    bm25 = BM25Okapi(tokenized)
    return BM25Index(bm25=bm25, doc_ids=doc_ids, tokenized_corpus=tokenized)

def bm25_search(index: BM25Index, query: str, topn: int) -> Tuple[List[Any], List[float]]:
    q_tok = tokenize_list(query)
    scores = index.bm25.get_scores(q_tok)  # np array
    idx = np.argsort(-scores)[:topn]
    out_ids = [index.doc_ids[int(i)] for i in idx]
    out_scores = [float(scores[int(i)]) for i in idx]
    return out_ids, out_scores


# -----------------------------
# Dense bi-encoder retrieval
# -----------------------------
@dataclass
class DenseIndex:
    doc_ids: List[Any]
    embeddings: np.ndarray  # shape (N, D), normalized
    faiss_index: Optional[Any] = None

def encode_texts_biencoder(model: SentenceTransformer, texts: List[str], batch_size: int = 64) -> np.ndarray:
    emb = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return emb.astype(np.float32)

def build_dense_index(
    model: SentenceTransformer,
    texts: List[str],
    doc_ids: List[Any],
    batch_size: int = 64,
    use_faiss: bool = True,
) -> DenseIndex:
    embs = encode_texts_biencoder(model, texts, batch_size=batch_size)
    fi = None
    if use_faiss and _HAVE_FAISS:
        d = embs.shape[1]
        fi = faiss.IndexFlatIP(d)
        fi.add(embs)
    return DenseIndex(doc_ids=doc_ids, embeddings=embs, faiss_index=fi)

def dense_search(
    index: DenseIndex,
    query_emb: np.ndarray,
    topn: int,
) -> Tuple[List[Any], List[float]]:
    q = query_emb.astype(np.float32).reshape(1, -1)
    if index.faiss_index is not None:
        scores, idx = index.faiss_index.search(q, topn)
        idx = idx[0].tolist()
        scores = scores[0].tolist()
        out_ids = [index.doc_ids[i] for i in idx]
        out_scores = [float(s) for s in scores]
        return out_ids, out_scores

    # brute force
    scores = (index.embeddings @ q.T).reshape(-1)
    idx = np.argsort(-scores)[:topn]
    out_ids = [index.doc_ids[int(i)] for i in idx]
    out_scores = [float(scores[int(i)]) for i in idx]
    return out_ids, out_scores


# -----------------------------
# Cross-encoder rerank
# -----------------------------
def ce_rerank(
    ce: CrossEncoder,
    query: str,
    candidates: List[Dict[str, Any]],
    topk: int,
    batch_size: int = 32,
) -> List[Dict[str, Any]]:
    pairs = [(query, c["text"]) for c in candidates]
    scores = ce.predict(pairs, batch_size=batch_size)
    for c, s in zip(candidates, scores):
        c["scores"]["ce_score"] = float(s)
        c["scores"]["final_score"] = float(s)
    candidates.sort(key=lambda x: x["scores"]["final_score"], reverse=True)
    return candidates[:topk]


# -----------------------------
# Metrics (optional; if gold_doc_ids provided)
# -----------------------------
def dcg(rels: List[float]) -> float:
    out = 0.0
    for i, r in enumerate(rels, start=1):
        out += (2.0 ** r - 1.0) / math.log2(i + 1.0)
    return out

def compute_metrics_for_query(ranked_ids: List[Any], gold_ids: Sequence[Any], k_values=(1, 5, 10)) -> Dict[str, float]:
    gold = set(gold_ids)
    res: Dict[str, float] = {}

    # binary relevance
    rels = [1.0 if i in gold else 0.0 for i in ranked_ids]

    for k in k_values:
        topk = ranked_ids[:k]
        hit = sum(1 for i in topk if i in gold)
        res[f"recall@{k}"] = float(hit / max(1, len(gold)))

    # MRR@10
    mrr = 0.0
    for i, did in enumerate(ranked_ids[:10], start=1):
        if did in gold:
            mrr = 1.0 / i
            break
    res["mrr@10"] = float(mrr)

    # nDCG@10
    dcg10 = dcg(rels[:10])
    ideal = sorted(rels, reverse=True)
    idcg10 = dcg(ideal[:10])
    res["ndcg@10"] = float(dcg10 / idcg10) if idcg10 > 1e-12 else 0.0

    return res


# -----------------------------
# Main pipeline
# -----------------------------
def main():
    ap = argparse.ArgumentParser()

    # Data
    ap.add_argument("--corpus", required=True, help="corpus.jsonl")
    ap.add_argument("--testset", required=True, help="test.json or test.jsonl")
    ap.add_argument("--gaze-concepts", default=None, help="gaze_concepts_consensus.json (optional)")

    # Field names
    ap.add_argument("--corpus-id-field", default="chunk_id")
    ap.add_argument("--corpus-text-field", default="text")
    ap.add_argument("--corpus-anatomy-field", default="anatomy_tag_weights")  # dict[tag]=weight
    ap.add_argument("--test-id-field", default="query_id")
    ap.add_argument("--test-query-field", default="query")
    ap.add_argument("--test-gold-field", default="gold_doc_ids")  # optional list

    # Models
    ap.add_argument("--biencoder", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--cross-encoder", default=None, help="e.g., cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--device", default=None, help="optional, e.g. cpu, cuda")

    # Retrieval sizes
    ap.add_argument("--bm25-topn", type=int, default=200)
    ap.add_argument("--dense-topn", type=int, default=100)
    ap.add_argument("--ce-topn", type=int, default=50)
    ap.add_argument("--topk", type=int, default=10)

    # Fusion weights
    ap.add_argument("--w-sparse", type=float, default=0.4)
    ap.add_argument("--w-dense", type=float, default=0.6)

    # Gaze integration
    ap.add_argument("--mode", choices=[
        "bm25",
        "dense",
        "hybrid",
        "hybrid_expansion",
        "hybrid_gaze_rerank",
        "hybrid_combined",
        "hybrid_ce",
        "hybrid_expansion_ce",
        "hybrid_gaze_rerank_ce",
    ], default="hybrid")

    ap.add_argument("--max-expand-tokens", type=int, default=6)
    ap.add_argument("--repeat-max", type=int, default=4)

    # gaze feature fusion coefficient (after minmax norm)
    ap.add_argument("--gaze-alpha", type=float, default=0.3)
    ap.add_argument("--gaze-normalize", action="store_true",
                    help="Apply min-max normalization to gaze weights (default: off)")
    ap.add_argument(
        "--gaze-no-normalize",
        action="store_true",
        help="Use max-scaling instead of min-max for gaze rerank"
    )

    # Performance / caching
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--use-faiss", action="store_true")
    ap.add_argument("--cache-dir", default=None, help="cache embeddings and indexes here (optional)")

    # Output
    ap.add_argument("--out", required=True, help="results.jsonl")
    ap.add_argument("--metrics-out", default=None, help="metrics.json (if gold labels exist)")

    args = ap.parse_args()

    # Load corpus
    corpus_rows = read_jsonl(args.corpus)
    doc_ids = [r[args.corpus_id_field] for r in corpus_rows]
    texts = [normalize_whitespace(r.get(args.corpus_text_field, "")) for r in corpus_rows]
    doc_text_by_id = {r[args.corpus_id_field]: normalize_whitespace(r.get(args.corpus_text_field, "")) for r in corpus_rows}

    # Anatomy tag weights (optional, but needed for gaze_rerank modes)
    anatomy_dict_by_id: Dict[Any, Dict[str, float]] = {}
    for r in corpus_rows:
        did = r[args.corpus_id_field]
        aw = r.get(args.corpus_anatomy_field, None)
        if isinstance(aw, dict):
            anatomy_dict_by_id[did] = {str(k): float(v) for k, v in aw.items()}
        else:
            anatomy_dict_by_id[did] = {}

    # Load testset (json or jsonl)
    test_rows: List[dict]
    if args.testset.endswith(".jsonl"):
        test_rows = read_jsonl(args.testset)
    else:
        test_rows = read_json(args.testset)
        if not isinstance(test_rows, list):
            raise ValueError("testset .json must be a list of queries")

    # Load gaze concepts (optional)
    gaze_map: Dict[str, Any] = {}
    if args.gaze_concepts:
        gaze_map = read_json(args.gaze_concepts)
        if not isinstance(gaze_map, dict):
            raise ValueError("gaze concepts must be a JSON dict keyed by query_id")

    # Build / load BM25 index
    bm25_index: Optional[BM25Index] = None
    if args.mode in {"bm25", "hybrid", "hybrid_expansion", "hybrid_gaze_rerank", "hybrid_combined", "hybrid_ce", "hybrid_expansion_ce", "hybrid_gaze_rerank_ce"}:
        bm25_index = build_bm25_index(texts, doc_ids)

    # Build / load dense index
    biencoder = SentenceTransformer(args.biencoder, device=args.device) if args.device else SentenceTransformer(args.biencoder)
    dense_index: Optional[DenseIndex] = None
    if args.mode in {"dense", "hybrid", "hybrid_expansion", "hybrid_gaze_rerank", "hybrid_combined", "hybrid_ce", "hybrid_expansion_ce", "hybrid_gaze_rerank_ce"}:
        dense_index = build_dense_index(
            biencoder,
            texts,
            doc_ids,
            batch_size=args.batch_size,
            use_faiss=bool(args.use_faiss),
        )

    # Cross-encoder (optional)
    ce_model: Optional[CrossEncoder] = None
    if "ce" in args.mode:
        if not args.cross_encoder:
            raise ValueError("--cross-encoder is required for *ce modes")
        ce_model = CrossEncoder(args.cross_encoder, device=args.device) if args.device else CrossEncoder(args.cross_encoder)

    # Run queries
    results = []
    all_metrics = []
    have_gold = False

    for qrow in tqdm(test_rows, desc="Queries"):
        qid = str(qrow[args.test_id_field])
        query_text = normalize_whitespace(qrow[args.test_query_field])

        gold_ids = qrow.get(args.test_gold_field, None)
        if gold_ids is not None:
            have_gold = True

        # get gaze concepts for this query
        raw_concepts = gaze_map.get(qid, None) if gaze_map else qrow.get("gaze_concepts", None)
        concept_w = concepts_to_weight_dict(raw_concepts)

        # possibly expand query
        use_expanded = args.mode in {"hybrid_expansion", "hybrid_expansion_ce", "hybrid_combined"}
        expanded_query = query_text
        if use_expanded:
            expanded_query = expand_query_with_concepts(
                query_text,
                concept_w,
                max_expand_tokens=args.max_expand_tokens,
                repeat_max=args.repeat_max,
            )

        # --- Stage A: sparse BM25 retrieval ---
        sparse_ids, sparse_scores = [], []
        if bm25_index is not None:
            sparse_ids, sparse_scores = bm25_search(bm25_index, expanded_query if use_expanded else query_text, topn=args.bm25_topn)

        # --- Stage B: dense retrieval ---
        dense_ids, dense_scores = [], []
        if dense_index is not None:
            q_emb = encode_texts_biencoder(biencoder, [expanded_query if use_expanded else query_text], batch_size=1)[0]
            # Option 1: dense over full corpus
            dense_ids, dense_scores = dense_search(dense_index, q_emb, topn=args.dense_topn)

        # --- Combine depending on mode ---
        # Candidate list as dicts with score breakdown
        candidates: Dict[Any, Dict[str, Any]] = {}

        def ensure_candidate(did: Any):
            if did not in candidates:
                candidates[did] = {
                    "doc_id": did,
                    "text": "",  # filled later if needed
                    "scores": {}
                }

        if args.mode == "bm25":
            for did, s in zip(sparse_ids[:args.topk], sparse_scores[:args.topk]):
                ensure_candidate(did)
                candidates[did]["scores"]["bm25"] = float(s)
                candidates[did]["scores"]["final_score"] = float(s)

        elif args.mode == "dense":
            for did, s in zip(dense_ids[:args.topk], dense_scores[:args.topk]):
                ensure_candidate(did)
                candidates[did]["scores"]["dense"] = float(s)
                candidates[did]["scores"]["final_score"] = float(s)

        else:
            # hybrid family: fuse sparse + dense (minmax) on union of topN sets
            fused = fuse_scores_minmax(
                ids_a=sparse_ids, scores_a=sparse_scores,
                ids_b=dense_ids, scores_b=dense_scores,
                w_a=args.w_sparse, w_b=args.w_dense
            )
            # take top ce_topn candidates for downstream rerank, else topk
            fused_sorted = sorted(fused.items(), key=lambda x: x[1], reverse=True)
            cut = args.ce_topn if ("ce" in args.mode or "gaze_rerank" in args.mode or args.mode == "hybrid_combined") else args.topk
            fused_sorted = fused_sorted[:max(cut, args.topk)]

            for did, fs in fused_sorted:
                ensure_candidate(did)
                candidates[did]["scores"]["fused_sparse_dense"] = float(fs)
                candidates[did]["scores"]["final_score"] = float(fs)

            # Optional gaze feature rerank (concept-tag similarity)
            if args.mode in {"hybrid_gaze_rerank", "hybrid_gaze_rerank_ce", "hybrid_combined"}:
                # compute gaze similarity for each candidate doc
                # normalize gaze_sim across this candidate set, then add alpha * gaze_sim_norm
                cand_ids = list(candidates.keys())
                gaze_sims = []
                for did in cand_ids:
                    doc_tags = anatomy_dict_by_id.get(did, {})
                    gaze_sims.append(weighted_jaccard(concept_w, doc_tags))
                
                if args.gaze_no_normalize:
                    maxv = max(gaze_sims) if gaze_sims else 1.0
                    gaze_sims_scaled = [
                        g / (maxv + 1e-8) for g in gaze_sims
                    ]
                else:
                    gaze_sims_scaled = minmax_norm(gaze_sims)

                for i, did in enumerate(cand_ids):
                    candidates[did]["scores"]["gaze_sim"] = float(gaze_sims_scaled[i])
                    candidates[did]["scores"]["final_score"] = float(candidates[did]["scores"]["final_score"] + args.gaze_alpha * float(gaze_sims_scaled[i]))

                # re-sort after gaze fusion
                # (keep same candidate set size)
                candidates = dict(sorted(candidates.items(), key=lambda kv: kv[1]["scores"]["final_score"], reverse=True))

            # Optional cross-encoder rerank (final)
            if "ce" in args.mode:
                assert ce_model is not None
                # Fill candidate texts
                # For efficiency: build a map doc_id -> text once
                # Here we just index directly from loaded corpus_rows
                # (If corpus is huge, prebuild dict outside loop.)
                doc_text_by_id = {r[args.corpus_id_field]: normalize_whitespace(r.get(args.corpus_text_field, "")) for r in corpus_rows}

                cand_list = []
                for did, obj in list(candidates.items())[:args.ce_topn]:
                    obj["text"] = doc_text_by_id.get(did, "")
                    cand_list.append(obj)

                reranked = ce_rerank(
                    ce=ce_model,
                    query=expanded_query if use_expanded else query_text,
                    candidates=cand_list,
                    topk=args.topk,
                )
                # replace candidates with reranked topk
                candidates = {r["doc_id"]: r for r in reranked}

        ranked = list(candidates.values())
        ranked.sort(key=lambda x: x["scores"].get("final_score", 0.0), reverse=True)
        ranked = ranked[:args.topk]

        ranked_ids = [r["doc_id"] for r in ranked]

        out_row = {
            "query_id": qid,
            "query": query_text,
            "expanded_query": expanded_query if use_expanded else None,
            "mode": args.mode,
            "ranked": [
                {
                    "doc_id": r["doc_id"],
                    "final_score": r["scores"].get("final_score"),
                    "scores": r["scores"],
                }
                for r in ranked
            ],
        }

        # metrics (if gold exists)
        if gold_ids is not None:
            m = compute_metrics_for_query(ranked_ids, gold_ids)
            out_row["metrics"] = m
            all_metrics.append(m)

        results.append(out_row)

    # Write outputs
    write_jsonl(args.out, results)

    if args.metrics_out and have_gold:
        # aggregate metrics
        keys = sorted({k for m in all_metrics for k in m.keys()})
        agg = {}
        for k in keys:
            vals = [m.get(k, 0.0) for m in all_metrics]
            agg[k] = float(np.mean(vals)) if vals else 0.0
        with open(args.metrics_out, "w", encoding="utf-8") as f:
            json.dump({"n_queries": len(all_metrics), "avg": agg}, f, ensure_ascii=False, indent=2)

    print(f"[OK] Wrote results to: {args.out}")
    if args.metrics_out and have_gold:
        print(f"[OK] Wrote metrics to: {args.metrics_out}")


if __name__ == "__main__":
    main()

