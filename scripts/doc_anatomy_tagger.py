#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
doc_anatomy_tagger.py

Rule-based anatomy tagger for corpus chunks.

Input corpus jsonl (your format):
  {"chunk_id": "...", "text_content": "...", ...}

Output corpus_tagged jsonl:
  adds:
    - anatomy_tags: [tag, ...]
    - anatomy_tag_weights: {tag: weight}
  where weight is term frequency (tf) by default (optionally normalized).

Lexicon:
- If --lexicon is provided, expect JSON:
    {
      "heart": ["heart", "cardiac", "cardiomediastinal"],
      "mediastinum": ["mediastinum", "mediastinal"],
      ...
    }
- If not provided, uses a built-in minimal chest anatomy lexicon (good enough for v1).

Notes:
- This is intentionally transparent and reproducible for paper methods.
- You can later swap lexicon to RadLex/FMA-driven mapping without changing pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from typing import Any, Dict, List, Tuple


_WS = re.compile(r"\s+")
_NONPRINTABLE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")


def read_jsonl(path: str) -> List[dict]:
    rows: List[dict] = []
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


def write_jsonl(path: str, rows: List[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def normalize_text(s: str) -> str:
    s = s or ""
    s = _NONPRINTABLE.sub(" ", s)
    s = s.replace("\n", " ").replace("\r", " ")
    s = _WS.sub(" ", s).strip()
    return s


def load_lexicon(path: str | None) -> Dict[str, List[str]]:
    if not path:
        # Minimal chest anatomy lexicon for radiology reports / pleural disease guideline chunks.
        # Expand freely as needed.
        return {
            "lung": ["lung", "lungs", "pulmonary", "alveolar", "bronch", "bronchi", "bronchial"],
            "left_lung": ["left lung", "left pulmonary", "left hemithorax", "left thorax"],
            "right_lung": ["right lung", "right pulmonary", "right hemithorax", "right thorax"],
            "pleura": ["pleura", "pleural"],
            "pleural_space": ["pleural space"],
            "diaphragm": ["diaphragm", "diaphragmatic"],
            "heart": ["heart", "cardiac", "cardiomediastinal"],
            "mediastinum": ["mediastinum", "mediastinal"],
            "trachea": ["trachea", "tracheal"],
            "bronchus": ["bronchus", "main bronchus", "bronchi"],
            "rib": ["rib", "ribs", "costal"],
            "spine": ["spine", "spinal", "vertebra", "vertebral", "scoliosis"],
            "clavicle": ["clavicle", "clavicular"],
            "aorta": ["aorta", "aortic"],
            "hilum": ["hilum", "hilar"],
            "chest_wall": ["chest wall", "thoracic wall"],
            "thorax": ["thorax", "thoracic", "hemithorax"],
        }

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("lexicon must be a JSON dict: {tag: [synonyms...]}")
    out: Dict[str, List[str]] = {}
    for tag, syns in data.items():
        if not isinstance(syns, list):
            continue
        out[str(tag)] = [str(s).lower().strip() for s in syns if str(s).strip()]
    return out


def compile_patterns(lexicon: Dict[str, List[str]]) -> Dict[str, List[re.Pattern]]:
    pats: Dict[str, List[re.Pattern]] = {}
    for tag, syns in lexicon.items():
        tag_pats = []
        for s in syns:
            # word-boundary-ish; allow spaces in phrases
            s_esc = re.escape(s)
            # make phrase flexible on whitespace
            s_esc = s_esc.replace(r"\ ", r"\s+")
            tag_pats.append(re.compile(rf"\b{s_esc}\b", flags=re.IGNORECASE))
        pats[tag] = tag_pats
    return pats


def tag_text(text: str, patterns: Dict[str, List[re.Pattern]]) -> Tuple[List[str], Dict[str, float]]:
    """
    Returns:
      - anatomy_tags: tags with >=1 match
      - anatomy_tag_weights: tf counts (float)
    """
    t = normalize_text(text)
    if not t:
        return [], {}
    weights: Dict[str, float] = {}
    for tag, pats in patterns.items():
        cnt = 0
        for p in pats:
            cnt += len(p.findall(t))
        if cnt > 0:
            weights[tag] = float(cnt)
    tags = sorted(weights.keys())
    return tags, weights


def normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    s = sum(max(0.0, float(v)) for v in weights.values())
    if s <= 1e-12:
        return weights
    return {k: float(v) / s for k, v in weights.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="input corpus jsonl")
    ap.add_argument("--out", required=True, help="output corpus_tagged jsonl")
    ap.add_argument("--lexicon", default=None, help="optional anatomy lexicon json")
    ap.add_argument("--id-field", default="chunk_id")
    ap.add_argument("--text-field", default="text_content")
    ap.add_argument("--write-tags-field", default="anatomy_tags")
    ap.add_argument("--write-weights-field", default="anatomy_tag_weights")
    ap.add_argument("--normalize", action="store_true", help="normalize weights to sum to 1")
    args = ap.parse_args()

    rows = read_jsonl(args.corpus)
    lexicon = load_lexicon(args.lexicon)
    patterns = compile_patterns(lexicon)

    n = 0
    n_tagged = 0
    tag_freq = Counter()

    out_rows: List[dict] = []

    for r in rows:
        n += 1
        did = r.get(args.id_field, None)
        txt = r.get(args.text_field, "")
        tags, weights = tag_text(str(txt), patterns)
        if args.normalize:
            weights = normalize_weights(weights)
        if tags:
            n_tagged += 1
            tag_freq.update(tags)

        r[args.write_tags_field] = tags
        r[args.write_weights_field] = weights
        out_rows.append(r)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_jsonl(args.out, out_rows)

    print("=== Anatomy Tagger Done ===")
    print(f"Rows: {n}")
    print(f"Tagged rows (>=1 tag): {n_tagged} ({(n_tagged/max(1,n))*100:.1f}%)")
    print("Top tags:", tag_freq.most_common(20))
    print(f"[OK] Wrote: {args.out}")


if __name__ == "__main__":
    main()





