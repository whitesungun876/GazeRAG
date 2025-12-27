#!/usr/bin/env python

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import pydicom


def resolve_cxr_path(root: Path, image_rel: str) -> Path | None:
    """
    Convert metadata image relative path to local path:
    - For REFLACX: image like files/mimic-cxr/...dcm
    - For EGD-CXR: image like audio_segmentation_transcripts/<id>/<id>.png
    """
    if not isinstance(image_rel, str) or not image_rel:
        return None

    rel_path = Path(image_rel)

    # If already has suffix (.dcm / .png / .jpg)
    if rel_path.suffix:
        cand = root / rel_path
        return cand if cand.exists() else None

    # Otherwise try common suffixes
    for ext in [".dcm", ".png", ".jpg", ".jpeg"]:
        cand = root / (str(rel_path) + ext)
        if cand.exists():
            return cand

    return None


def load_cxr_as_uint8(img_path: Path) -> np.ndarray:
    """
    Read DICOM or PNG/JPG, convert to 0-255 uint8 grayscale image
    """
    suf = img_path.suffix.lower()
    if suf == ".dcm":
        # Some EGD / MIMIC files have incomplete meta, force=True is more robust
        ds = pydicom.dcmread(str(img_path), force=True)
        arr = ds.pixel_array.astype(np.float32)
        arr -= arr.min()
        arr /= max(arr.max(), 1e-6)
        return (arr * 255).astype(np.uint8)

    # Regular image
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Failed to read image as grayscale: {img_path}")
    return img


def visualize(
    gaze_csv: Path,
    heatmap_dir: Path,
    meta_csv: Path,
    root: Path,
    out_dir: Path,
    num_samples: int = 10,
    seed: int = 42,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    df_g = pd.read_csv(gaze_csv)
    df_m = pd.read_csv(meta_csv)

    # EGD compat: use dicom_id + path
    if "id" not in df_m.columns and "dicom_id" in df_m.columns:
        df_m = df_m.copy()
        df_m["id"] = df_m["dicom_id"].astype(str)

    # EGD: use dicom_id to locate a local PNG under audio_segmentation_transcripts
    if "path" in df_m.columns and "dicom_id" in df_m.columns and "image" not in df_m.columns:
        df_m = df_m.copy()
        df_m["image"] = df_m["dicom_id"].apply(
            lambda x: f"audio_segmentation_transcripts/{x}/left_lung.png"
        )

    # gaze_tokens must have id
    if "id" not in df_g.columns:
        raise ValueError("gaze_tokens.csv must contain column 'id'.")

    # Unify image_rel column
    if "image" in df_m.columns:
        df_m["image_rel"] = df_m["image"].astype(str)
    elif "path" in df_m.columns:
        df_m["image_rel"] = df_m["path"].astype(str)
    else:
        raise ValueError("metadata must contain either 'image' (REFLACX) or 'path' (EGD).")

    df = df_g.merge(df_m[["id", "image_rel"]], on="id", how="left")

    # Resolve which samples actually have local images
    def _resolve_safe(rel):
        return resolve_cxr_path(root, rel)

    df["image_path"] = df["image_rel"].apply(_resolve_safe)
    df_valid = df[df["image_path"].notna()].copy()

    if df_valid.empty:
        print("[ERROR] No cases have local images under root, please check --root path.")
        return

    # 6) Random sample num_samples from cases that have images
    if len(df_valid) <= num_samples:
        sampled = df_valid
    else:
        sampled = df_valid.sample(n=num_samples, random_state=seed)

    print(f"[INFO] sampled {len(sampled)} cases for visualization.")

    # 7) Draw overlay for each case
    for _, row in sampled.iterrows():
        case_id = str(row["id"])
        heat_path = heatmap_dir / f"{case_id}.npy"

        if not heat_path.exists():
            print(f"[WARN] heatmap not found for id={case_id}, path={heat_path}")
            continue

        img_path = Path(row["image_path"])

        try:
            heat = np.load(heat_path)
        except Exception as e:
            print(f"[ERROR] failed to load heatmap for {case_id}: {e}")
            continue

        try:
            img_uint8 = load_cxr_as_uint8(img_path)
        except Exception as e:
            print(f"[ERROR] failed to process {case_id}: {e}")
            continue

        H, W = img_uint8.shape
        hH, hW = heat.shape

        # resize to match CXR
        if (hH, hW) != (H, W):
            heat_resized = cv2.resize(heat, (W, H), interpolation=cv2.INTER_CUBIC)
        else:
            heat_resized = heat

        # normalize + colormap
        if heat_resized.max() > 0:
            heat_norm = heat_resized / heat_resized.max()
        else:
            heat_norm = heat_resized

        heat_uint8 = (heat_norm * 255).astype(np.uint8)
        heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)

        img_color = cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2BGR)
        overlay = cv2.addWeighted(img_color, 0.6, heat_color, 0.4, 0)

        out_path = out_dir / f"{case_id}_overlay.png"
        cv2.imwrite(str(out_path), overlay)
        print(f"[OK] saved overlay: {out_path}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Visualize gaze heatmaps overlaid on CXR images (REFLACX / EGD-CXR)."
    )
    ap.add_argument(
        "--gaze-csv",
        type=Path,
        required=True,
        help="Path to gaze_tokens.csv (output from make_gaze_tokens.py).",
    )
    ap.add_argument(
        "--heatmap-dir",
        type=Path,
        required=True,
        help="Directory containing per-case heatmaps (e.g., .../heatmaps).",
    )
    ap.add_argument(
        "--meta-csv",
        type=Path,
        required=True,
        help="Metadata CSV. For REFLACX: metadata_phase_*.csv; for EGD-CXR: master_sheet.csv.",
    )
    ap.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Root directory for images. For REFLACX: MIMIC-CXR root; for EGD-CXR: EGD-CXR root.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Where to store overlay PNGs.",
    )
    ap.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="How many random cases to visualize.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    visualize(
        gaze_csv=args.gaze_csv,
        heatmap_dir=args.heatmap_dir,
        meta_csv=args.meta_csv,
        root=args.root,
        out_dir=args.out_dir,
        num_samples=args.num_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
