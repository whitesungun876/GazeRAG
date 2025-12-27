#!/usr/bin/env python3
"""
Make a permuted (shuffled) gaze_concepts mapping for causal control.

Input:
  - test JSON: list of items, each has 'query_id' and 'gaze_concepts'
Output:
  - gaze_concepts JSON: dict {query_id: [concepts...]}, permuted across queries

This keeps the marginal distribution of concept-list lengths,
but breaks the correct pairing between query_id and gaze.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List


def load_test_items(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Test set must be a JSON list.")
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, required=True, help="e.g., data/test/egd_test.json")
    ap.add_argument("--out", type=Path, required=True, help="e.g., data/processed/gaze_egd/gaze_concepts_permuted.json")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for permutation")
    args = ap.parse_args()

    items = load_test_items(args.test)

    # Extract (query_id, concepts)
    ids: List[str] = []
    concepts_list: List[List[str]] = []

    for it in items:
        qid = str(it.get("query_id", "")).strip()
        if not qid:
            raise ValueError("Found an item missing 'query_id'.")
        gc = it.get("gaze_concepts", [])
        if gc is None:
            gc = []
        if not isinstance(gc, list):
            raise ValueError(f"gaze_concepts must be a list, got {type(gc)} for query_id={qid}")
        # ensure strings
        gc = [str(x) for x in gc]
        ids.append(qid)
        concepts_list.append(gc)

    rng = random.Random(args.seed)
    permuted = concepts_list[:]  # shallow copy
    rng.shuffle(permuted)

    out: Dict[str, List[str]] = {qid: permuted[i] for i, qid in enumerate(ids)}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # quick sanity prints
    n = len(ids)
    same = sum(1 for i in range(n) if concepts_list[i] == permuted[i])
    print(f"[OK] wrote permuted gaze concepts: {args.out}")
    print(f"  queries: {n}")
    print(f"  seed: {args.seed}")
    print(f"  identical positions (by chance): {same}/{n} ({same/n:.3f})")


if __name__ == "__main__":
    main()

