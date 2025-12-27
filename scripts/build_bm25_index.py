#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_bm25_index.py

Build and save a BM25 index for your corpus.jsonl.

- Handles duplicate doc IDs by keeping the first occurrence (logs dupes).
- Tokenization is deterministic and lightweight.

Input corpus schema (your current):
  {"chunk_id": "...", "text_content": "...", ...}

Output:
  bm25_index.pkl containing:
    {
      "doc_ids": [chunk_id...],
      "bm25": BM25Okapi instance,
      "tokenized": tokenized_corpus (optional, can be large),
      "meta": {...}
    }

Dependencies:
  pip install rank-bm25 numpy
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

_NONWORD = re.compile(r"[^a-z0-9_]+")
_WS = re.compile(r"\s+")

def read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as e:
                raise ValueError(f"Failed to parse JSONL at {path}:{ln}: {e}") from e
    return rows

def normalize_text(s: str) -> str:
    s = (s or "").replace("\n", " ").replace("\r", " ")
    s = _WS.sub(" ", s).strip()
    return s

def tokenize_list(text: str) -> List[str]:
    if not text:
        return []
    t = text.lower()
    t = _NONWORD.sub(" ", t)
    return [x for x in t.split() if x]

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="corpus.jsonl")
    ap.add_argument("--out", required=True, help="bm25_index.pkl")
    ap.add_argument("--id-field", default="chunk_id")
    ap.add_argument("--text-field", default="text_content")
    ap.add_argument("--keep-tokenized", action="store_true", help="store tokenized corpus (bigger file)")
    ap.add_argument("--dupe-log", default=None, help="optional path to save duplicate IDs")
    args = ap.parse_args()

    rows = read_jsonl(args.corpus)

    seen = set()
    doc_ids: List[Any] = []
    texts: List[str] = []
    dupes: List[Any] = []

    missing_id = 0
    missing_text = 0

    for r in rows:
        if args.id_field not in r:
            missing_id += 1
            continue
        did = r[args.id_field]
        if did in seen:
            dupes.append(did)
            continue
        seen.add(did)

        txt = normalize_text(str(r.get(args.text_field, "")))
        if not txt:
            missing_text += 1
            # still keep the doc to preserve id space? Here we skip empty.
            continue

        doc_ids.append(did)
        texts.append(txt)

    tokenized = [tokenize_list(t) for t in texts]
    bm25 = BM25Okapi(tokenized)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    payload: Dict[str, Any] = {
        "doc_ids": doc_ids,
        "bm25": bm25,
        "meta": {
            "corpus_path": os.path.abspath(args.corpus),
            "n_rows_read": len(rows),
            "n_docs_indexed": len(doc_ids),
            "n_dupes_skipped": len(dupes),
            "n_missing_id_rows": missing_id,
            "n_missing_text_rows_skipped": missing_text,
        },
    }
    if args.keep_tokenized:
        payload["tokenized"] = tokenized

    with open(args.out, "wb") as f:
        pickle.dump(payload, f)

    if args.dupe_log:
        os.makedirs(os.path.dirname(os.path.abspath(args.dupe_log)), exist_ok=True)
        with open(args.dupe_log, "w", encoding="utf-8") as f:
            json.dump({"duplicates": dupes, "n": len(dupes)}, f, ensure_ascii=False, indent=2)

    print("=== BM25 Index Built ===")
    print(json.dumps(payload["meta"], ensure_ascii=False, indent=2))
    if dupes:
        print(f"[WARN] Found {len(dupes)} duplicate ids (kept first). Example: {dupes[:5]}")
    print(f"[OK] Saved BM25 index to: {args.out}")

if __name__ == "__main__":
    main()





