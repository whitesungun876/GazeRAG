#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import argparse
import numpy as np

def load_metric(path, metric_key):
    """Return list of per-query metric values."""
    values = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            m = r.get("metrics", {})
            if metric_key in m:
                values.append(m[metric_key])
    return np.array(values, dtype=float)

def bootstrap_ci(values, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n, len(values)), replace=True)
    means = samples.mean(axis=1)
    return means.mean(), np.percentile(means, [2.5, 97.5])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="run jsonl file")
    parser.add_argument("--metric", required=True, help="metric key, e.g. ndcg@10 or recall@10")
    parser.add_argument("--n", type=int, default=1000)
    args = parser.parse_args()

    values = load_metric(args.run, args.metric)
    mean, (lo, hi) = bootstrap_ci(values, n=args.n)

    print(f"Metric: {args.metric}")
    print(f"N queries: {len(values)}")
    print(f"Mean: {mean:.4f}")
    print(f"95% CI: [{lo:.4f}, {hi:.4f}]")

if __name__ == "__main__":
    main()





