#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

def load_corpus_jsonl(path: Path) -> List[dict]:
    corpus = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            corpus.append(json.loads(line))
    return corpus

# You can extend this keyword list anytime (start with a small one to get it working)
KEY_TERMS = [
    # common findings / conditions
    "effusion", "pleural effusion", "pneumothorax", "pneumonia", "atelectasis",
    "edema", "consolidation", "opacity", "opacities", "infiltrate", "cardiomegaly",
    "heart size", "enlarged heart", "pulmonary edema",
    "fracture", "line", "tube", "sternotomy", "wires",
    # anatomy terms (help match guideline sections)
    "lung", "pleura", "mediastinum", "heart", "diaphragm",
]

def normalize_text(t: str) -> str:
    t = t.lower()
    t = re.sub(r"\s+", " ", t).strip()
    return t

def extract_terms(text: str) -> List[str]:
    t = normalize_text(text)
    hits = []
    for term in KEY_TERMS:
        if term in t:
            hits.append(term)
    # Deduplicate while preserving order
    seen = set()
    out = []
    for x in hits:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out

def find_relevant_docs(terms: List[str], corpus: List[dict], min_hits: int = 1) -> List[str]:
    """
    Weak labeling: mark chunk as relevant if it contains >= min_hits terms.
    """
    if not terms:
        return []
    rel = []
    for doc in corpus:
        chunk_id = doc.get("chunk_id")
        text = doc.get("text_content") or doc.get("content") or ""
        tt = normalize_text(text)
        hit_count = sum(1 for term in terms if term in tt)
        if hit_count >= min_hits:
            rel.append(chunk_id)
    return rel

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True, help="data/processed/corpus_chunks.jsonl")
    ap.add_argument("--egd-root", type=Path, required=True, help="data/external/EGD-CXR/audio_segmentation_transcripts")
    ap.add_argument("--gaze-concepts", type=Path, required=True, help="data/processed/gaze_egd/gaze_concepts.json")
    ap.add_argument("--out", type=Path, required=True, help="data/test/egd_test.json")
    ap.add_argument("--num-queries", type=int, default=200)
    ap.add_argument("--min-concepts", type=int, default=1)
    ap.add_argument("--min-term-hits", type=int, default=1, help="min keyword hits in a doc to be relevant")
    ap.add_argument("--max-relevant", type=int, default=30, help="cap relevant_docs list to avoid huge labels")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import random
    random.seed(args.seed)

    corpus = load_corpus_jsonl(args.corpus)
    gaze_map: Dict[str, List[str]] = json.loads(args.gaze_concepts.read_text(encoding="utf-8"))

    # collect all transcript.json
    transcript_files = sorted(args.egd_root.glob("*/transcript.json"))
    items = []
    for fp in transcript_files:
        case_id = fp.parent.name  # folder name is dicom_id in EGD
        if case_id not in gaze_map:
            continue
        concepts = gaze_map.get(case_id, [])
        if len(concepts) < args.min_concepts:
            continue

        try:
            obj = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue

        full_text = obj.get("full_text", "") or ""
        full_text = full_text.strip()
        if len(full_text) < 20:
            continue

        terms = extract_terms(full_text)
        
        # === NEW: keep only queries where gaze adds novel info ===
        query_norm = normalize_text(full_text)

        novel_gaze = [
            g for g in concepts
            if g.replace("_", " ") not in query_norm
        ]

        if not novel_gaze:
            continue  # gaze does NOT add new information → drop

        rel = find_relevant_docs(terms, corpus, min_hits=args.min_term_hits)
        if not rel:
            continue

        if len(rel) > args.max_relevant:
            rel = rel[: args.max_relevant]

        items.append({
            "query_id": case_id,
            "query": full_text,
            "terms": terms,
            "gaze_concepts": novel_gaze,   # ⭐ 用 novel 的
            "relevant_docs": rel,
        })

    random.shuffle(items)
    items = items[: args.num_queries]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[OK] wrote: {args.out}")
    print(f"  kept queries: {len(items)} / transcripts: {len(transcript_files)}")
    if items:
        print("  sample item keys:", list(items[0].keys()))

if __name__ == "__main__":
    main()

