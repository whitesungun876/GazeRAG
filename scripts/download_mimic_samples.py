#!/usr/bin/env python

import argparse

from pathlib import Path

import subprocess

import pandas as pd


def download_samples(
    meta_csv: Path,
    out_root: Path,
    num_samples: int = 10,
    seed: int = 42,
    user: str = "",
    image_col: str = "image",
):
    if not meta_csv.exists():
        raise FileNotFoundError(f"metadata CSV not found: {meta_csv}")

    out_root.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(meta_csv)
    if image_col not in df.columns:
        raise ValueError(f"metadata CSV must contain column '{image_col}'")

    # Drop missing paths and random sample
    paths = df[image_col].dropna().unique()
    if len(paths) == 0:
        raise ValueError(f"No non-empty values found in column '{image_col}'")

    sample_n = min(num_samples, len(paths))
    print(f"[INFO] sampling {sample_n} of {len(paths)} available image paths.")
    sampled = pd.Series(paths).sample(n=sample_n, random_state=seed)

    for rel in sampled:
        rel = str(rel)
        # Construct download URL
        if rel.startswith("http://") or rel.startswith("https://"):
            url = rel
            rel_path = rel.replace("https://", "").replace("http://", "")
        else:
            url = "https://" + rel
            rel_path = rel

        # Save REFLACX relative paths as local relative paths for later use with mimic_root + image_rel
        local_path = out_root / rel_path
        local_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"\n[INFO] downloading:")
        print(f"  URL   : {url}")
        print(f"  → file: {local_path}")

        # Call wget (requires wget installed)
        cmd = [
            "wget",
            "--user", user,
            "--ask-password",
            "-O", str(local_path),
            url,
        ]
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"[WARN] wget failed for {url}: {e}")
            continue

    print(f"\n[OK] Done. Local files are under: {out_root}")
    print("You can now use this folder as --mimic-root in visualize_heatmaps.py")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Download a small sample of MIMIC-CXR DICOM files referenced by REFLACX metadata."
    )
    ap.add_argument(
        "--meta-csv",
        type=Path,
        required=True,
        help="Path to REFLACX metadata_phase_*.csv (must contain an 'image' column).",
    )
    ap.add_argument(
        "--out-root",
        type=Path,
        required=True,
        help="Local root directory where DICOMs will be stored (used later as mimic-root).",
    )
    ap.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="How many distinct images to download.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling.",
    )
    ap.add_argument(
        "--user",
        type=str,
        required=True,
        help="Your PhysioNet username (e.g., 'jieyulian').",
    )
    ap.add_argument(
        "--image-col",
        type=str,
        default="image",
        help="Column name in metadata CSV that stores the MIMIC-CXR image path.",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    download_samples(
        meta_csv=args.meta_csv,
        out_root=args.out_root,
        num_samples=args.num_samples,
        seed=args.seed,
        user=args.user,
        image_col=args.image_col,
    )


if __name__ == "__main__":
    main()


