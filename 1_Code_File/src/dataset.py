"""Dataset loading, metadata profiling (Pandas), and stratified splitting (Scikit-learn)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from .config import (
    CLASS_NAMES_PATH,
    DATASET_CSV,
    IMAGE_EXTENSIONS,
    RANDOM_SEED,
    RAW_DATA_DIR,
    TEST_CSV,
    TEST_RATIO,
    TRAIN_CSV,
    TRAIN_RATIO,
    VAL_CSV,
    VAL_RATIO,
    ensure_directories,
)
from .disease_info import get_disease_info


def scan_dataset(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Scan ``data/raw/<class>/`` and return a Pandas metadata DataFrame."""
    ensure_directories()
    records = []
    class_dirs = sorted([p for p in raw_dir.iterdir() if p.is_dir()])
    for cls_dir in class_dirs:
        cls_name = cls_dir.name
        info = get_disease_info(cls_name)
        for img_path in sorted(cls_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(img_path) as im:
                    width, height = im.size
                    mode = im.mode
                    rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
                    mean_r, mean_g, mean_b = rgb.mean(axis=(0, 1))
                    brightness = rgb.mean()
            except Exception:
                # Skip corrupt files gracefully
                continue

            records.append(
                {
                    "filepath": str(img_path.resolve()),
                    "filename": img_path.name,
                    "class_name": cls_name,
                    "display_name": info["display_name"],
                    "crop": info["crop"],
                    "condition": info["condition"],
                    "status": info["status"],
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "file_size_kb": round(img_path.stat().st_size / 1024.0, 2),
                    "mean_r": round(float(mean_r), 2),
                    "mean_g": round(float(mean_g), 2),
                    "mean_b": round(float(mean_b), 2),
                    "brightness": round(float(brightness), 2),
                }
            )

    df = pd.DataFrame(records)
    if df.empty:
        raise FileNotFoundError(
            f"No valid images found in {raw_dir}. Run `python -m src.generate_sample_data` "
            "or place PlantVillage class folders in `data/raw/`."
        )

    class_names = sorted(df["class_name"].unique().tolist())
    label_to_idx = {name: idx for idx, name in enumerate(class_names)}
    df["label_idx"] = df["class_name"].map(label_to_idx)
    return df


def create_stratified_splits(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform stratified train / validation / test split using Scikit-learn."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0")

    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_ratio),
        stratify=df["class_name"],
        random_state=seed,
    )
    relative_test = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        stratify=temp_df["class_name"],
        random_state=seed,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def compute_weights(train_df: pd.DataFrame) -> Dict[int, float]:
    """Compute balanced class weights using Scikit-learn to mitigate imbalance."""
    classes = np.sort(train_df["label_idx"].unique())
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_df["label_idx"].to_numpy(),
    )
    return {int(c): float(w) for c, w in zip(classes, weights)}


def prepare_and_save_splits(raw_dir: Path = RAW_DATA_DIR) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Build metadata, stratified splits, and persist CSVs + class names JSON."""
    ensure_directories()
    df = scan_dataset(raw_dir)
    class_names = sorted(df["class_name"].unique().tolist())

    train_df, val_df, test_df = create_stratified_splits(df)
    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)

    combined.to_csv(DATASET_CSV, index=False)
    train_df.to_csv(TRAIN_CSV, index=False)
    val_df.to_csv(VAL_CSV, index=False)
    test_df.to_csv(TEST_CSV, index=False)

    CLASS_NAMES_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    return train_df, val_df, test_df, class_names


def load_splits() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Load previously saved CSV splits or generate them if missing."""
    if TRAIN_CSV.exists() and VAL_CSV.exists() and TEST_CSV.exists() and CLASS_NAMES_PATH.exists():
        train_df = pd.read_csv(TRAIN_CSV)
        val_df = pd.read_csv(VAL_CSV)
        test_df = pd.read_csv(TEST_CSV)
        class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
        return train_df, val_df, test_df, class_names
    return prepare_and_save_splits()


def main() -> None:
    train_df, val_df, test_df, class_names = prepare_and_save_splits()
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Split sizes -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    print(f"Saved manifests to: {DATASET_CSV.parent}")


if __name__ == "__main__":
    main()
