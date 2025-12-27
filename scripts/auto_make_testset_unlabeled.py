#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, random, re
from pathlib import Path

def normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s

def concept_to_query(concepts, style="clinical"):
    c = [x.replace("_", " ") for x in concepts]
    if style == "keywords":
        return " ".join(c)
    if len(c) == 1:
        return f"chest x-ray findings related to {c[0]}"
    if len(c) == 2:
        return f"chest x-ray interpretation focusing on {c[0]} and {c[1]}"
    return f"chest x-ray interpretation focusing on {', '.join(c[:-1])}, and {c[-1]}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaze-concepts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-queries", type=int, default=80)
    ap.add_argument("--min-concepts", type=int, default=1)
    ap.add_argument("--query-style", choices=["clinical","keywords"], default="clinical")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    gaze = json.load(args.gaze_concepts.open("r", encoding="utf-8"))

    items = []
    for case_id, concepts in gaze.items():
        if not isinstance(concepts, list):
            continue
        concepts = [str(x) for x in concepts if isinstance(x, str) and x.strip()]
        if len(concepts) >= args.min_concepts:
            items.append((str(case_id), concepts))

    random.seed(args.seed)
    random.shuffle(items)
    items = items[: min(args.num_queries, len(items))]

    testset = []
    for case_id, concepts in items:
        testset.append({
            "id": case_id,
            "query": concept_to_query(concepts, style=args.query_style),
            "concepts": concepts
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(testset, args.out.open("w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"[OK] wrote unlabeled test set: {args.out} (n={len(testset)})")

if __name__ == "__main__":
    main()





