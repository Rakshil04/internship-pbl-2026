"""Helper script to guide or validate the real PlantVillage dataset setup.

Usage:
    python -m src.download_dataset --check
    python -m src.download_dataset --kaggle
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from .config import IMAGE_EXTENSIONS, RAW_DATA_DIR, ensure_directories

KAGGLE_DATASET = "emmarex/plantdisease"


def check_raw_dataset() -> None:
    """Inspect ``data/raw/`` and print per-class image counts."""
    ensure_directories()
    class_dirs = sorted([p for p in RAW_DATA_DIR.iterdir() if p.is_dir()])
    if not class_dirs:
        print(f"No class folders found in {RAW_DATA_DIR}.")
        print("Options:")
        print("  1. Quick offline demo: python -m src.generate_sample_data")
        print(f"  2. Real PlantVillage dataset via Kaggle CLI: python -m src.download_dataset --kaggle")
        print("  3. Manual download from https://www.kaggle.com/datasets/emmarex/plantdisease")
        print(f"     and extract class folders into: {RAW_DATA_DIR}")
        return

    total = 0
    print(f"Dataset directory: {RAW_DATA_DIR}")
    print(f"Found {len(class_dirs)} class folders:")
    for d in class_dirs:
        imgs = [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS]
        total += len(imgs)
        print(f"  - {d.name}: {len(imgs)} images")
    print(f"Total images: {total}")


def download_from_kaggle() -> None:
    """Download PlantVillage via Kaggle CLI if installed and authenticated."""
    ensure_directories()
    kaggle_bin = shutil.which("kaggle")
    if not kaggle_bin:
        print("Kaggle CLI not found. Install with: pip install kaggle")
        print("Then place your API token at ~/.kaggle/kaggle.json (or %USERPROFILE%\\.kaggle\\kaggle.json).")
        return

    cmd = [
        kaggle_bin,
        "datasets",
        "download",
        "-d",
        KAGGLE_DATASET,
        "-p",
        str(RAW_DATA_DIR),
        "--unzip",
    ]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    # Handle nested PlantVillage folder if extracted under data/raw/PlantVillage
    nested = RAW_DATA_DIR / "PlantVillage"
    if nested.is_dir():
        for child in nested.iterdir():
            target = RAW_DATA_DIR / child.name
            if not target.exists():
                shutil.move(str(child), str(target))
        shutil.rmtree(nested, ignore_errors=True)
    print("Download complete! Run `python -m src.dataset` to build splits.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate or download PlantVillage dataset.")
    parser.add_argument("--check", action="store_true", help="Inspect current data/raw/ directory.")
    parser.add_argument("--kaggle", action="store_true", help="Download PlantVillage via Kaggle CLI.")
    args = parser.parse_args()

    if args.kaggle:
        download_from_kaggle()
    check_raw_dataset()


if __name__ == "__main__":
    main()
