#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
from collections import defaultdict

K = 5  # 用 Recall@5 做 case study，够直观

def load_test(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.loads(f.read())
    return {d["query_id"]: d for d in data}

def load_run(path):
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            qid = r["query_id"]
            ranked = [x["doc_id"] for x in r["ranked"][:K]]
            out[qid] = {
                "ranked": ranked,
                "metrics": r["metrics"]
            }
    return out

def hit(ranked, gold):
    return any(d in gold for d in ranked)

def main():
    test = load_test("data/test/egd_test.json")
    base = load_run("experiments/runs/hybrid.jsonl")
    gaze = load_run("experiments/runs/hybrid_expansion.jsonl")

    success = []
    failure = []

    for qid, q in test.items():
        gold = q["relevant_docs"]

        if qid not in base or qid not in gaze:
            continue

        base_hit = hit(base[qid]["ranked"], gold)
        gaze_hit = hit(gaze[qid]["ranked"], gold)

        if (not base_hit) and gaze_hit:
            success.append(qid)

        if base_hit and (not gaze_hit):
            failure.append(qid)

    print(f"Success cases (gaze helps): {len(success)}")
    print(f"Failure cases (gaze hurts): {len(failure)}")

    print("\nSample success cases:")
    for qid in success[:5]:
        print(qid, "-", test[qid]["query"])

    print("\nSample failure cases:")
    for qid in failure[:5]:
        print(qid, "-", test[qid]["query"])

if __name__ == "__main__":
    main()





