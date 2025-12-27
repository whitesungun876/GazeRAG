#!/usr/bin/env python

import argparse

from pathlib import Path

import pandas as pd

import requests


def download_files(meta_csv: Path, mimic_root: Path, num_samples: int = 10):
    df = pd.read_csv(meta_csv)

    if "image" not in df.columns:
        raise ValueError("metadata CSV must contain 'image' column with files/...dcm paths")

    sample_paths = df["image"].dropna().unique()[:num_samples]

    print(f"[INFO] Sampling {len(sample_paths)} MIMIC-CXR files to download.")

    for rel in sample_paths:
        rel = rel.strip()
        url = "https://physionet.org/" + rel

        local_path = mimic_root / rel
        local_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"[INFO] downloading:\n  URL:  {url}\n  → {local_path}")

        resp = requests.get(url, allow_redirects=True)

        # check for HTML page (not a real DICOM)
        if resp.headers.get("Content-Type", "").startswith("text/html"):
            print(f"[ERROR] URL returned HTML instead of DICOM — auth issue? {url}")
            continue

        with local_path.open("wb") as f:
            f.write(resp.content)

        print("[OK] saved", local_path)

    print(f"\n[DONE] Downloaded subset under: {mimic_root}")
    print("Use this folder as --mimic-root in visualize_heatmaps.py")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-csv", required=True, type=Path)
    ap.add_argument("--mimic-root", required=True, type=Path)
    ap.add_argument("--num-samples", type=int, default=10)
    return ap.parse_args()


def main():
    args = parse_args()
    download_files(args.meta_csv, args.mimic_root, args.num_samples)


if __name__ == "__main__":
    main()


