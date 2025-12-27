import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
from tqdm import tqdm
import cv2


DEFAULT_MAIN_ROOT = Path("/Users/whitesungun/Desktop/GazeRAG/data/external/REFLACX/main_data")
DEFAULT_META_CSV  = DEFAULT_MAIN_ROOT / "metadata_phase_3.csv"
DEFAULT_OUT_DIR   = Path("/Users/whitesungun/Desktop/GazeRAG/data/processed/gaze")

EGD_ROOT = Path("/Users/whitesungun/Desktop/GazeRAG/data/external/EGD-CXR")  
EGD_FIX_CSV = EGD_ROOT / "fixations.csv"

_egd_fix_df = None  


def load_fixations(main_root: Path,
                   case_id: str,
                   min_duration: float = 0.06,
                   use_duration_weight: bool = True) -> np.ndarray:

    fpath = main_root / case_id / "fixations.csv"
    if not fpath.exists():
        return np.zeros((0, 3), dtype=np.float32)

    df = pd.read_csv(fpath)

    required_cols = [
        "x_position", "y_position",
        "timestamp_start_fixation", "timestamp_end_fixation"
    ]
    df = df.dropna(subset=required_cols)

    if df.empty:
        return np.zeros((0, 3), dtype=np.float32)

    df["duration"] = (
        df["timestamp_end_fixation"] - df["timestamp_start_fixation"]
    ).astype(float)

    if min_duration is not None and min_duration > 0:
        df = df[df["duration"] >= min_duration]

    if df.empty:
        return np.zeros((0, 3), dtype=np.float32)

    xs = df["x_position"].astype(float).to_numpy()
    ys = df["y_position"].astype(float).to_numpy()

    if use_duration_weight:
        ws = df["duration"].astype(float).to_numpy()
    else:
        ws = np.ones_like(xs, dtype=float)

    fix = np.stack([xs, ys, ws], axis=1).astype(np.float32)
    return fix


def load_fixations_egd(
    dicom_id: str,
    min_duration: float | None = None,
    use_duration_weight: bool = False
) -> np.ndarray:
    global _egd_fix_df

    if _egd_fix_df is None:
        if not EGD_FIX_CSV.exists():
            print(f"[WARN] EGD fixations.csv not found at: {EGD_FIX_CSV}")
            return np.zeros((0, 3), dtype=np.float32)
        _egd_fix_df = pd.read_csv(EGD_FIX_CSV)

    df = _egd_fix_df[_egd_fix_df["DICOM_ID"] == dicom_id].copy()
    if df.empty:
        return np.zeros((0, 3), dtype=np.float32)

    df = df.dropna(subset=["X_ORIGINAL", "Y_ORIGINAL"])

    if df.empty:
        return np.zeros((0, 3), dtype=np.float32)

    xs = df["X_ORIGINAL"].astype(float).to_numpy()
    ys = df["Y_ORIGINAL"].astype(float).to_numpy()

    ws = np.ones_like(xs, dtype=float)

    fix = np.stack([xs, ys, ws], axis=1).astype(np.float32)
    return fix


def generate_gaze_heatmap_weighted(
    fixations: np.ndarray,
    img_shape: tuple[int, int],
    sigma: float = 25.0,
    normalize: bool = True
) -> np.ndarray:
    H, W = img_shape
    heatmap = np.zeros((H, W), dtype=np.float32)

    if fixations.size == 0:
        return heatmap

    for x, y, w in fixations:
        xi = int(round(x))
        yi = int(round(y))
        if 0 <= xi < W and 0 <= yi < H:
            heatmap[yi, xi] += float(w)

    ksize = int(6 * sigma + 1)
    if ksize % 2 == 0:
        ksize += 1
    ksize = max(3, ksize)  

    heatmap = cv2.GaussianBlur(
        heatmap,
        (ksize, ksize),
        sigmaX=sigma,
        sigmaY=sigma
    )

    if normalize and heatmap.max() > 0:
        heatmap /= heatmap.max()

    return heatmap


def load_chest_bbox(main_root: Path, case_id: str) -> tuple[int, int, int, int] | None:
    fpath = main_root / case_id / "chest_bounding_box.csv"
    if not fpath.exists():
        return None

    df = pd.read_csv(fpath)
    if df.empty:
        return None

    row = df.iloc[0]
    try:
        xmin = int(row["xmin"])
        ymin = int(row["ymin"])
        xmax = int(row["xmax"])
        ymax = int(row["ymax"])
    except Exception:
        return None

    return xmin, ymin, xmax, ymax


def compute_chest_roi_stats(
    heatmap: np.ndarray,
    bbox: tuple[int, int, int, int] | None
) -> dict:
    total = float(heatmap.sum())
    if bbox is None or total <= 0:
        return {
            "gaze_sum_total": total,
            "gaze_sum_chest": None,
            "gaze_frac_chest": None,
        }

    H, W = heatmap.shape
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, W - 1))
    x2 = max(0, min(x2, W - 1))
    y1 = max(0, min(y1, H - 1))
    y2 = max(0, min(y2, H - 1))

    if x2 <= x1 or y2 <= y1:
        return {
            "gaze_sum_total": total,
            "gaze_sum_chest": None,
            "gaze_frac_chest": None,
        }

    chest_map = heatmap[y1:y2 + 1, x1:x2 + 1]
    chest_sum = float(chest_map.sum())
    frac = chest_sum / total if total > 0 else None

    return {
        "gaze_sum_total": total,
        "gaze_sum_chest": chest_sum,
        "gaze_frac_chest": frac,
    }


def process_case(
    case_id: str,
    meta_row: pd.Series,
    main_root: Path,
    out_heat_dir: Path,
    sigma: float,
    min_duration: float,
    use_duration_weight: bool,
    dataset: str = "reflex"
) -> dict | None:

    try:
        W = int(meta_row["image_size_x"])
        H = int(meta_row["image_size_y"])
    except Exception:
        return None

    if H <= 0 or W <= 0:
        return None

    if dataset == "reflex":
        fixations = load_fixations(
            main_root=main_root,
            case_id=case_id,
            min_duration=min_duration,
            use_duration_weight=use_duration_weight,
        )
    elif dataset == "egd":
        dicom_id = meta_row["dicom_id"]
        fixations = load_fixations_egd(
            dicom_id=dicom_id,
            use_duration_weight=False
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    if fixations.size == 0:
        return None

    num_fix = fixations.shape[0]
    total_duration = float(fixations[:, 2].sum())

    heatmap = generate_gaze_heatmap_weighted(
        fixations=fixations,
        img_shape=(H, W),
        sigma=sigma,
        normalize=True,
    )

    target_size = 512
    orig_H, orig_W = heatmap.shape
    scale = target_size / max(orig_H, orig_W)
    new_W = max(1, int(orig_W * scale))
    new_H = max(1, int(orig_H * scale))
    heatmap_small = cv2.resize(
        heatmap,
        (new_W, new_H),
        interpolation=cv2.INTER_AREA,
    )

    out_heat_dir.mkdir(parents=True, exist_ok=True)
    heat_path = out_heat_dir / f"{case_id}.npy"
    np.save(heat_path, heatmap_small.astype(np.float32))

    if dataset == "reflex":
        bbox = load_chest_bbox(main_root, case_id)
    else:  # egd
        bbox = None
    chest_stats = compute_chest_roi_stats(heatmap, bbox)

    rec = {
        "id": case_id,
        "split": meta_row.get("split", None),
        "eye_tracking_data_discarded": bool(
            meta_row.get("eye_tracking_data_discarded", False)
        ),
        "image_size_x": W,
        "image_size_y": H,
        "num_fixations": int(num_fix),
        "total_fixation_duration": total_duration,
        "sigma": float(sigma),
        "min_duration": float(min_duration),
        "use_duration_weight": bool(use_duration_weight),
        "heatmap_path": str(heat_path),
        "gaze_sum_total": chest_stats["gaze_sum_total"],
        "gaze_sum_chest": chest_stats["gaze_sum_chest"],
        "gaze_frac_chest": chest_stats["gaze_frac_chest"],
    }

    if bbox is not None:
        rec["chest_xmin"], rec["chest_ymin"], rec["chest_xmax"], rec["chest_ymax"] = bbox
    else:
        rec["chest_xmin"] = rec["chest_ymin"] = rec["chest_xmax"] = rec["chest_ymax"] = None

    return rec


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Generate gaze heatmaps and simple gaze tokens from REFLACX fixations."
    )
    ap.add_argument(
        "--main-root",
        type=Path,
        default=DEFAULT_MAIN_ROOT,
        help="Path to REFLACX main_data directory (contains metadata_phase_*.csv and per-id folders).",
    )
    ap.add_argument(
        "--meta-csv",
        type=Path,
        default=DEFAULT_META_CSV,
        help="Path to metadata_phase_*.csv (contains id, split, image_size_x/y).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for gaze heatmaps and tokens.",
    )
    ap.add_argument(
        "--sigma",
        type=float,
        default=25.0,
        help="Gaussian sigma (in pixels) for gaze heatmap.",
    )
    ap.add_argument(
        "--min-duration",
        type=float,
        default=0.06,
        help="Minimum fixation duration in seconds; shorter fixations will be discarded.",
    )
    ap.add_argument(
        "--no-duration-weight",
        action="store_true",
        help="If set, each fixation gets weight=1 instead of using fixation duration.",
    )
    ap.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Optional cap on number of cases to process (for debugging / quick runs).",
    )
    ap.add_argument(
        "--only-split",
        type=str,
        default=None,
        choices=["train", "validate", "test"],
        help="If set, only process cases with this split.",
    )
    ap.add_argument(
        "--dataset",
        type=str,
        default="reflex",
        choices=["reflex", "egd"],
        help="Which dataset to process: REFLACX (default) or EGD-CXR.",
    )
    return ap.parse_args()


def main():
    args = parse_args()

    main_root: Path = args.main_root
    meta_csv: Path = args.meta_csv
    out_dir: Path = args.out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    out_heat_dir = out_dir / "heatmaps"

    use_duration_weight = not args.no_duration_weight

    if not meta_csv.exists():
        raise FileNotFoundError(f"metadata CSV not found: {meta_csv}")

    meta = pd.read_csv(meta_csv)

    if args.dataset == "reflex":
        if "id" not in meta.columns:
            raise ValueError("REFLACX metadata must contain an 'id' column.")
        # REFLACX has split + eye_tracking_data_discarded, can be used for filtering
        if args.only_split:
            if "split" not in meta.columns:
                raise ValueError("metadata CSV does not have a 'split' column.")
            meta = meta[meta["split"] == args.only_split].copy()
        if "eye_tracking_data_discarded" in meta.columns:
            meta = meta[meta["eye_tracking_data_discarded"] == False].copy()
    elif args.dataset == "egd":
        # EGD: use dicom_id as unified id
        if "dicom_id" not in meta.columns:
            raise ValueError("EGD metadata must contain 'dicom_id' column.")
        meta["id"] = meta["dicom_id"].astype(str)
        meta["image_size_x"] = 512
        meta["image_size_y"] = 512
        if args.only_split:
            print("[WARN] --only-split is ignored for dataset='egd' (no split column).")
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    if args.max_cases is not None and args.max_cases > 0:
        meta = meta.head(args.max_cases)

    print(f"[INFO] main_root: {main_root}")
    print(f"[INFO] meta_csv : {meta_csv}")
    print(f"[INFO] out_dir  : {out_dir}")
    print(f"[INFO] dataset  : {args.dataset}")
    print(f"[INFO] cases to process: {len(meta)}")
    print(f"[INFO] sigma={args.sigma}, min_duration={args.min_duration}, "
          f"use_duration_weight={use_duration_weight}")

    records = []
    for _, row in tqdm(meta.iterrows(), total=len(meta), desc="Processing cases"):
        case_id = str(row["id"])
        rec = process_case(
            case_id=case_id,
            meta_row=row,
            main_root=main_root,
            out_heat_dir=out_heat_dir,
            sigma=args.sigma,
            min_duration=args.min_duration,
            use_duration_weight=use_duration_weight,
            dataset=args.dataset,
        )
        if rec is not None:
            records.append(rec)

    if not records:
        print("[WARN] No records processed successfully. Check paths or filters.")
        return

    df = pd.DataFrame(records)

    out_csv = out_dir / "gaze_tokens.csv"
    out_jsonl = out_dir / "gaze_tokens.jsonl"

    df.to_csv(out_csv, index=False)

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[OK] Processed {len(records)} cases.")
    print(f"  CSV  : {out_csv}")
    print(f"  JSONL: {out_jsonl}")
    print(f"  Heatmaps stored in: {out_heat_dir}")


if __name__ == "__main__":
    main()

