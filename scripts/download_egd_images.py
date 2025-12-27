#!/usr/bin/env python

import argparse
from pathlib import Path
import pandas as pd
import requests
from tqdm import tqdm

# Two possible PhysioNet bases
BASE_JPG = "https://physionet.org/files/mimic-cxr-jpg/2.0.0/"
BASE_DCM = "https://physionet.org/files/mimic-cxr/2.0.0/"

def ensure_suffix(rel: str, suffix: str) -> str:
    rel = rel.lstrip("/")
    if rel.lower().endswith(suffix):
        return rel
    # if already has some suffix, keep it
    if Path(rel).suffix:
        return rel
    return rel + suffix

def try_download(session: requests.Session, url: str, out_path: Path, timeout: int = 60) -> bool:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Skip if already downloaded with non-trivial size
    if out_path.exists() and out_path.stat().st_size > 1024:
        return True

    try:
        r = session.get(url, stream=True, timeout=timeout)
        if r.status_code != 200:
            return False

        # Some auth failures return HTML; try to detect
        ctype = (r.headers.get("Content-Type") or "").lower()
        if "text/html" in ctype:
            return False

        tmp = out_path.with_suffix(out_path.suffix + ".part")
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

        # Basic sanity size check
        if tmp.stat().st_size < 1024:
            tmp.unlink(missing_ok=True)
            return False

        tmp.replace(out_path)
        return True

    except Exception:
        return False

def main():
    ap = argparse.ArgumentParser(description="Download a small local subset of MIMIC-CXR images referenced by EGD-CXR master_sheet.csv.")
    ap.add_argument("--meta-csv", type=Path, required=True, help="EGD master_sheet.csv path")
    ap.add_argument("--out-root", type=Path, required=True, help="Local root folder to store downloaded images")
    ap.add_argument("--max-cases", type=int, default=50, help="How many rows to download (default 50)")
    ap.add_argument("--start", type=int, default=0, help="Start row offset (default 0)")
    args = ap.parse_args()

    df = pd.read_csv(args.meta_csv)
    if "path" not in df.columns or "dicom_id" not in df.columns:
        raise ValueError("meta CSV must have columns: path, dicom_id")

    df = df.dropna(subset=["path", "dicom_id"]).reset_index(drop=True)
    df = df.iloc[args.start : args.start + args.max_cases].copy()

    print("[INFO] rows to download:", len(df))
    print("[INFO] out_root:", args.out_root)

    sess = requests.Session()

    ok, fail = 0, 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Downloading"):
        rel = str(row["path"]).lstrip("/")
        dicom_id = str(row["dicom_id"])

        # Try JPG first (most common for master_sheet-style paths)
        rel_jpg = ensure_suffix(rel, ".jpg")
        url_jpg = BASE_JPG + rel_jpg
        out_jpg = args.out_root / "mimic-cxr-jpg" / "2.0.0" / rel_jpg

        if try_download(sess, url_jpg, out_jpg):
            ok += 1
            continue

        # Then try DCM
        rel_dcm = ensure_suffix(rel, ".dcm")
        url_dcm = BASE_DCM + rel_dcm
        out_dcm = args.out_root / "mimic-cxr" / "2.0.0" / rel_dcm

        if try_download(sess, url_dcm, out_dcm):
            ok += 1
            continue

        fail += 1
        # Helpful debug line
        tqdm.write(f"[FAIL] dicom_id={dicom_id} rel={rel} (tried jpg+dcm)")

    print(f"\n[OK] downloaded: {ok}, failed: {fail}")
    print("[INFO] local images under:", args.out_root)

if __name__ == "__main__":
    main()






