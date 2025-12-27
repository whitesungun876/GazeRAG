#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sanity_check_schema.py

Schema + integrity checks for GazeRAG data.

Supports your current EGD formats:
- Testset (json or jsonl): each item has
    query_id, query, gaze_concepts (optional), relevant_docs (optional gold)
- Corpus (jsonl): each item has
    chunk_id, text_content, (optional) anatomy_tag_weights / anatomy_tags

Also supports external gaze_concepts.json:
- {query_id: [tag, ...]} or {query_id: {tag: weight}}

Outputs:
- schema_report.json: structured report
- prints a readable summary

Example:
python sanity_check_schema.py \
  --corpus corpus.jsonl \
  --testset egd_test.jsonl \
  --corpus-id-field chunk_id \
  --corpus-text-field text_content \
  --test-id-field query_id \
  --test-query-field query \
  --test-gaze-field gaze_concepts \
  --test-gold-field relevant_docs \
  --report-out runs/schema_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


_NONPRINTABLE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F]")
_WS = re.compile(r"\s+")


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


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


def safe_str(x: Any) -> str:
    if x is None:
        return ""
    return str(x)


def normalize_text(s: str) -> str:
    s = s or ""
    s = _NONPRINTABLE.sub(" ", s)
    s = s.replace("\n", " ").replace("\r", " ")
    s = _WS.sub(" ", s).strip()
    return s


def is_jsonl(path: str) -> bool:
    return path.lower().endswith(".jsonl")


def load_testset(path: str) -> List[dict]:
    if is_jsonl(path):
        return read_jsonl(path)
    data = read_json(path)
    if not isinstance(data, list):
        raise ValueError("testset .json must be a list of objects")
    return data


def load_gaze_concepts(path: str) -> Dict[str, Any]:
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError("gaze concepts JSON must be a dict keyed by query_id")
    # normalize keys to str
    out: Dict[str, Any] = {}
    for k, v in data.items():
        out[str(k)] = v
    return out


def coerce_concepts_to_dict(concepts: Any) -> Dict[str, float]:
    """
    Accept:
      - None
      - list[str]
      - dict[tag] = weight (any numeric)
    Return dict[tag] = float weight (>=0 not enforced here).
    """
    if concepts is None:
        return {}
    if isinstance(concepts, list):
        return {safe_str(t): 1.0 for t in concepts if safe_str(t)}
    if isinstance(concepts, dict):
        out: Dict[str, float] = {}
        for k, v in concepts.items():
            kk = safe_str(k)
            if not kk:
                continue
            try:
                out[kk] = float(v)
            except Exception:
                out[kk] = 1.0
        return out
    # unknown type
    return {}


def check_required_fields(obj: dict, required: Sequence[str]) -> List[str]:
    missing = []
    for f in required:
        if f not in obj:
            missing.append(f)
    return missing


@dataclass
class SampleRef:
    kind: str
    idx: int
    id_value: str
    detail: str


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, help="corpus.jsonl")
    ap.add_argument("--testset", required=True, help="test.json or test.jsonl")

    ap.add_argument("--gaze-concepts", default=None, help="optional gaze_concepts.json (query_id -> concepts)")

    # Field mappings
    ap.add_argument("--corpus-id-field", default="chunk_id")
    ap.add_argument("--corpus-text-field", default="text_content")
    ap.add_argument("--corpus-anatomy-field", default="anatomy_tag_weights")  # optional dict
    ap.add_argument("--corpus-anatomy-tags-field", default="anatomy_tags")    # optional list

    ap.add_argument("--test-id-field", default="query_id")
    ap.add_argument("--test-query-field", default="query")
    ap.add_argument("--test-gaze-field", default="gaze_concepts")            # optional list/dict
    ap.add_argument("--test-gold-field", default="relevant_docs")            # optional list

    # Thresholds
    ap.add_argument("--min-corpus-text-len", type=int, default=20)
    ap.add_argument("--min-query-len", type=int, default=10)
    ap.add_argument("--max-sample-issues", type=int, default=20)

    ap.add_argument("--report-out", required=True, help="schema_report.json")
    args = ap.parse_args()

    corpus = read_jsonl(args.corpus)
    testset = load_testset(args.testset)
    gaze_map: Dict[str, Any] = load_gaze_concepts(args.gaze_concepts) if args.gaze_concepts else {}

    # ----------------------------
    # Corpus checks
    # ----------------------------
    corpus_missing_field_count = Counter()
    corpus_text_stats = {
        "n_docs": len(corpus),
        "n_empty_text": 0,
        "n_short_text": 0,
        "min_len": None,
        "max_len": None,
        "avg_len": 0.0,
    }

    corpus_ids: List[str] = []
    corpus_id_dupes: List[str] = []
    seen_ids = set()

    corpus_samples_issues: List[SampleRef] = []
    total_text_len = 0

    anatomy_presence = {
        "n_with_anatomy_weights": 0,
        "n_with_anatomy_tags": 0,
        "n_invalid_anatomy_weights": 0,
        "n_invalid_anatomy_tags": 0,
        "n_empty_anatomy_weights": 0,
        "n_empty_anatomy_tags": 0,
    }

    for i, row in enumerate(corpus):
        if not isinstance(row, dict):
            corpus_missing_field_count["__row_not_dict__"] += 1
            if len(corpus_samples_issues) < args.max_sample_issues:
                corpus_samples_issues.append(SampleRef("corpus", i, "", "row is not a dict"))
            continue

        missing = check_required_fields(row, [args.corpus_id_field, args.corpus_text_field])
        for f in missing:
            corpus_missing_field_count[f] += 1
        if missing:
            if len(corpus_samples_issues) < args.max_sample_issues:
                corpus_samples_issues.append(SampleRef("corpus", i, safe_str(row.get(args.corpus_id_field)), f"missing fields: {missing}"))
            continue

        did = safe_str(row.get(args.corpus_id_field))
        if did in seen_ids:
            corpus_id_dupes.append(did)
        else:
            seen_ids.add(did)
        corpus_ids.append(did)

        text = normalize_text(safe_str(row.get(args.corpus_text_field)))
        L = len(text)
        total_text_len += L

        if corpus_text_stats["min_len"] is None or L < corpus_text_stats["min_len"]:
            corpus_text_stats["min_len"] = L
        if corpus_text_stats["max_len"] is None or L > corpus_text_stats["max_len"]:
            corpus_text_stats["max_len"] = L

        if L == 0:
            corpus_text_stats["n_empty_text"] += 1
            if len(corpus_samples_issues) < args.max_sample_issues:
                corpus_samples_issues.append(SampleRef("corpus", i, did, "empty text_content"))
        elif L < args.min_corpus_text_len:
            corpus_text_stats["n_short_text"] += 1
            if len(corpus_samples_issues) < args.max_sample_issues:
                corpus_samples_issues.append(SampleRef("corpus", i, did, f"short text_content len={L} (<{args.min_corpus_text_len})"))

        # anatomy fields (optional)
        aw = row.get(args.corpus_anatomy_field, None)
        if aw is not None:
            if isinstance(aw, dict):
                anatomy_presence["n_with_anatomy_weights"] += 1
                if len(aw) == 0:
                    anatomy_presence["n_empty_anatomy_weights"] += 1
                # validate weights
                bad = 0
                for k, v in aw.items():
                    if not safe_str(k):
                        bad += 1
                        continue
                    try:
                        float(v)
                    except Exception:
                        bad += 1
                if bad > 0:
                    anatomy_presence["n_invalid_anatomy_weights"] += 1
                    if len(corpus_samples_issues) < args.max_sample_issues:
                        corpus_samples_issues.append(SampleRef("corpus", i, did, f"invalid anatomy_tag_weights entries={bad}"))
            else:
                anatomy_presence["n_invalid_anatomy_weights"] += 1
                if len(corpus_samples_issues) < args.max_sample_issues:
                    corpus_samples_issues.append(SampleRef("corpus", i, did, f"{args.corpus_anatomy_field} exists but is not dict (type={type(aw).__name__})"))

        at = row.get(args.corpus_anatomy_tags_field, None)
        if at is not None:
            if isinstance(at, list):
                anatomy_presence["n_with_anatomy_tags"] += 1
                if len(at) == 0:
                    anatomy_presence["n_empty_anatomy_tags"] += 1
                bad = sum(1 for t in at if not safe_str(t))
                if bad > 0:
                    anatomy_presence["n_invalid_anatomy_tags"] += 1
                    if len(corpus_samples_issues) < args.max_sample_issues:
                        corpus_samples_issues.append(SampleRef("corpus", i, did, f"invalid anatomy_tags empty_entries={bad}"))
            else:
                anatomy_presence["n_invalid_anatomy_tags"] += 1
                if len(corpus_samples_issues) < args.max_sample_issues:
                    corpus_samples_issues.append(SampleRef("corpus", i, did, f"{args.corpus_anatomy_tags_field} exists but is not list (type={type(at).__name__})"))

    corpus_text_stats["avg_len"] = float(total_text_len / max(1, len(corpus)))

    # ----------------------------
    # Testset checks
    # ----------------------------
    test_missing_field_count = Counter()
    test_text_stats = {
        "n_queries": len(testset),
        "n_empty_query": 0,
        "n_short_query": 0,
        "min_len": None,
        "max_len": None,
        "avg_len": 0.0,
    }
    test_ids: List[str] = []
    test_id_dupes: List[str] = []
    seen_qids = set()

    gold_stats = {
        "n_with_gold": 0,
        "n_empty_gold": 0,
        "n_gold_ids_not_in_corpus": 0,
        "n_queries_with_any_missing_gold": 0,
        "max_gold_per_query": 0,
        "avg_gold_per_query": 0.0,
    }

    gaze_stats = {
        "n_with_gaze": 0,
        "n_empty_gaze": 0,
        "n_nonempty_gaze": 0,
        "n_invalid_gaze_type": 0,
        "avg_gaze_tokens": 0.0,
        "max_gaze_tokens": 0,
    }

    test_samples_issues: List[SampleRef] = []
    total_query_len = 0
    total_gold = 0
    total_gaze = 0

    corpus_id_set = set(corpus_ids)

    for i, row in enumerate(testset):
        if not isinstance(row, dict):
            test_missing_field_count["__row_not_dict__"] += 1
            if len(test_samples_issues) < args.max_sample_issues:
                test_samples_issues.append(SampleRef("test", i, "", "row is not a dict"))
            continue

        missing = check_required_fields(row, [args.test_id_field, args.test_query_field])
        for f in missing:
            test_missing_field_count[f] += 1
        if missing:
            if len(test_samples_issues) < args.max_sample_issues:
                test_samples_issues.append(SampleRef("test", i, safe_str(row.get(args.test_id_field)), f"missing fields: {missing}"))
            continue

        qid = safe_str(row.get(args.test_id_field))
        if qid in seen_qids:
            test_id_dupes.append(qid)
        else:
            seen_qids.add(qid)
        test_ids.append(qid)

        query = normalize_text(safe_str(row.get(args.test_query_field)))
        L = len(query)
        total_query_len += L

        if test_text_stats["min_len"] is None or L < test_text_stats["min_len"]:
            test_text_stats["min_len"] = L
        if test_text_stats["max_len"] is None or L > test_text_stats["max_len"]:
            test_text_stats["max_len"] = L

        if L == 0:
            test_text_stats["n_empty_query"] += 1
            if len(test_samples_issues) < args.max_sample_issues:
                test_samples_issues.append(SampleRef("test", i, qid, "empty query"))
        elif L < args.min_query_len:
            test_text_stats["n_short_query"] += 1
            if len(test_samples_issues) < args.max_sample_issues:
                test_samples_issues.append(SampleRef("test", i, qid, f"short query len={L} (<{args.min_query_len})"))

        # gold / relevant docs (optional)
        gold = row.get(args.test_gold_field, None)
        if gold is not None:
            if isinstance(gold, list):
                gold_stats["n_with_gold"] += 1
                if len(gold) == 0:
                    gold_stats["n_empty_gold"] += 1
                    if len(test_samples_issues) < args.max_sample_issues:
                        test_samples_issues.append(SampleRef("test", i, qid, f"{args.test_gold_field} is empty list"))
                else:
                    gold_stats["max_gold_per_query"] = max(gold_stats["max_gold_per_query"], len(gold))
                total_gold += len(gold)

                # check if gold ids exist in corpus
                missing_gold = [safe_str(d) for d in gold if safe_str(d) not in corpus_id_set]
                if missing_gold:
                    gold_stats["n_gold_ids_not_in_corpus"] += len(missing_gold)
                    gold_stats["n_queries_with_any_missing_gold"] += 1
                    if len(test_samples_issues) < args.max_sample_issues:
                        test_samples_issues.append(
                            SampleRef("test", i, qid, f"{len(missing_gold)} gold ids not in corpus (e.g., {missing_gold[:3]})")
                        )
            else:
                if len(test_samples_issues) < args.max_sample_issues:
                    test_samples_issues.append(SampleRef("test", i, qid, f"{args.test_gold_field} exists but is not list (type={type(gold).__name__})"))

        # gaze concepts from test row OR gaze_map
        raw_gaze = None
        if gaze_map:
            raw_gaze = gaze_map.get(qid, None)
        else:
            raw_gaze = row.get(args.test_gaze_field, None)

        if raw_gaze is not None:
            gaze_stats["n_with_gaze"] += 1
            gdict = coerce_concepts_to_dict(raw_gaze)
            if not gdict and raw_gaze not in ([], {}, None):
                gaze_stats["n_invalid_gaze_type"] += 1
                if len(test_samples_issues) < args.max_sample_issues:
                    test_samples_issues.append(SampleRef("test", i, qid, f"gaze concepts type unsupported (type={type(raw_gaze).__name__})"))
            if len(gdict) == 0:
                gaze_stats["n_empty_gaze"] += 1
            else:
                gaze_stats["n_nonempty_gaze"] += 1
                gaze_stats["max_gaze_tokens"] = max(gaze_stats["max_gaze_tokens"], len(gdict))
                total_gaze += len(gdict)
                # simple typo heuristic: flag tokens that contain unlikely patterns
                suspicious = [t for t in gdict.keys() if len(t) >= 6 and ("aa" in t or "uu" in t)]
                if suspicious and len(test_samples_issues) < args.max_sample_issues:
                    test_samples_issues.append(SampleRef("test", i, qid, f"suspicious gaze tokens (e.g., {suspicious[:3]})"))

    test_text_stats["avg_len"] = float(total_query_len / max(1, len(testset)))
    gold_stats["avg_gold_per_query"] = float(total_gold / max(1, gold_stats["n_with_gold"])) if gold_stats["n_with_gold"] else 0.0
    gaze_stats["avg_gaze_tokens"] = float(total_gaze / max(1, gaze_stats["n_with_gaze"])) if gaze_stats["n_with_gaze"] else 0.0

    # ----------------------------
    # Cross checks
    # ----------------------------
    test_id_set = set(test_ids)

    cross = {
        "n_corpus_docs": len(corpus_ids),
        "n_unique_corpus_docs": len(set(corpus_ids)),
        "n_test_queries": len(test_ids),
        "n_unique_test_queries": len(set(test_ids)),
        "n_duplicate_corpus_ids": len(corpus_id_dupes),
        "n_duplicate_test_ids": len(test_id_dupes),
    }

    if gaze_map:
        gaze_key_set = set(gaze_map.keys())
        cross.update({
            "gaze_source": "external_json",
            "n_gaze_keys": len(gaze_key_set),
            "n_gaze_keys_missing_in_testset": len(gaze_key_set - test_id_set),
            "n_test_queries_missing_gaze_key": len(test_id_set - gaze_key_set),
        })
    else:
        cross.update({
            "gaze_source": "from_test_rows",
            "n_gaze_keys": None,
            "n_gaze_keys_missing_in_testset": None,
            "n_test_queries_missing_gaze_key": None,
        })

    # ----------------------------
    # Build report
    # ----------------------------
    report = {
        "paths": {
            "corpus": os.path.abspath(args.corpus),
            "testset": os.path.abspath(args.testset),
            "gaze_concepts": os.path.abspath(args.gaze_concepts) if args.gaze_concepts else None,
        },
        "field_mapping": {
            "corpus_id_field": args.corpus_id_field,
            "corpus_text_field": args.corpus_text_field,
            "corpus_anatomy_field": args.corpus_anatomy_field,
            "corpus_anatomy_tags_field": args.corpus_anatomy_tags_field,
            "test_id_field": args.test_id_field,
            "test_query_field": args.test_query_field,
            "test_gaze_field": args.test_gaze_field,
            "test_gold_field": args.test_gold_field,
        },
        "thresholds": {
            "min_corpus_text_len": args.min_corpus_text_len,
            "min_query_len": args.min_query_len,
        },
        "corpus": {
            "missing_field_count": dict(corpus_missing_field_count),
            "text_stats": corpus_text_stats,
            "anatomy_presence": anatomy_presence,
            "duplicate_ids_count": len(corpus_id_dupes),
            "duplicate_ids_examples": corpus_id_dupes[:10],
            "sample_issues": [s.__dict__ for s in corpus_samples_issues],
        },
        "testset": {
            "missing_field_count": dict(test_missing_field_count),
            "text_stats": test_text_stats,
            "gold_stats": gold_stats,
            "gaze_stats": gaze_stats,
            "duplicate_ids_count": len(test_id_dupes),
            "duplicate_ids_examples": test_id_dupes[:10],
            "sample_issues": [s.__dict__ for s in test_samples_issues],
        },
        "cross": cross,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.report_out)), exist_ok=True)
    with open(args.report_out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # ----------------------------
    # Print summary
    # ----------------------------
    def _fmt_counter(c: Counter) -> str:
        if not c:
            return "none"
        items = sorted(c.items(), key=lambda x: (-x[1], x[0]))
        return ", ".join([f"{k}:{v}" for k, v in items[:10]])

    print("=== Sanity Check Summary ===")
    print(f"Corpus docs: {len(corpus)} (unique ids: {len(set(corpus_ids))}, dupes: {len(corpus_id_dupes)})")
    print(f"Test queries: {len(testset)} (unique ids: {len(set(test_ids))}, dupes: {len(test_id_dupes)})")
    print("")
    print("[Corpus] Missing required fields:", _fmt_counter(corpus_missing_field_count))
    print("[Corpus] Empty text:", corpus_text_stats["n_empty_text"], "| Short text:", corpus_text_stats["n_short_text"])
    print("[Corpus] Text len min/avg/max:", corpus_text_stats["min_len"], f"{corpus_text_stats['avg_len']:.1f}", corpus_text_stats["max_len"])
    print("[Corpus] Anatomy weights present:", anatomy_presence["n_with_anatomy_weights"],
          " | invalid:", anatomy_presence["n_invalid_anatomy_weights"])
    print("[Corpus] Anatomy tags present:", anatomy_presence["n_with_anatomy_tags"],
          " | invalid:", anatomy_presence["n_invalid_anatomy_tags"])
    print("")
    print("[Test] Missing required fields:", _fmt_counter(test_missing_field_count))
    print("[Test] Empty query:", test_text_stats["n_empty_query"], "| Short query:", test_text_stats["n_short_query"])
    print("[Test] Query len min/avg/max:", test_text_stats["min_len"], f"{test_text_stats['avg_len']:.1f}", test_text_stats["max_len"])
    print("[Test] Gold provided:", gold_stats["n_with_gold"], "/", len(testset),
          "| missing gold ids in corpus:", gold_stats["n_gold_ids_not_in_corpus"],
          "| queries with any missing gold:", gold_stats["n_queries_with_any_missing_gold"])
    print("[Test] Gaze provided:", gaze_stats["n_with_gaze"], "/", len(testset),
          "| non-empty:", gaze_stats["n_nonempty_gaze"],
          "| avg tokens:", f"{gaze_stats['avg_gaze_tokens']:.2f}",
          "| invalid gaze type:", gaze_stats["n_invalid_gaze_type"])
    print("")
    if gaze_map:
        print("[Cross] gaze keys:", cross["n_gaze_keys"],
              "| gaze keys missing in testset:", cross["n_gaze_keys_missing_in_testset"],
              "| test queries missing gaze key:", cross["n_test_queries_missing_gaze_key"])
    print(f"\n[OK] Wrote report to: {args.report_out}")


if __name__ == "__main__":
    main()





