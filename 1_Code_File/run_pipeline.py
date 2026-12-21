"""One-command end-to-end AI/ML pipeline runner for the Plant Disease Detection System.

Runs:
  1. Synthetic dataset check/generation (if data/raw/ is empty)
  2. Metadata profiling & Scikit-learn stratified train/val/test split
  3. Classical ML baselines (Random Forest, SVM, Logistic Regression)
  4. Deep Learning model training (MobileNetV2 Transfer Learning or Custom CNN)
  5. Static Matplotlib/Seaborn report figure export

Usage:
    python run_pipeline.py
    python run_pipeline.py --arch cnn --epochs 14
    python run_pipeline.py --arch mobilenetv2 --epochs 10 --fine-tune
"""

from __future__ import annotations

import argparse

from src.baseline_ml import train_classical_baselines
from src.config import DEFAULT_EPOCHS, RAW_DATA_DIR, ensure_directories
from src.dataset import prepare_and_save_splits
from src.evaluate import generate_all_report_figures
from src.generate_sample_data import generate_dataset
from src.train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Plant Disease Detection AI/ML pipeline.")
    parser.add_argument("--arch", choices=["mobilenetv2", "cnn"], default="mobilenetv2")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--per-class", type=int, default=40, help="Images per class if generating synthetic demo data.")
    parser.add_argument("--fine-tune", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--skip-baseline", action="store_true")
    args = parser.parse_args()

    ensure_directories()
    has_data = any(p.is_dir() and any(p.iterdir()) for p in RAW_DATA_DIR.iterdir())

    if not has_data:
        print("\n[1/5] Generating realistic synthetic leaf dataset (offline quickstart)...")
        total = generate_dataset(images_per_class=args.per_class)
        print(f"      Generated {total} images.")
    else:
        print("\n[1/5] Found existing dataset in data/raw/. Skipping synthetic generation.")

    print("\n[2/5] Building Pandas metadata & Scikit-learn stratified splits...")
    train_df, val_df, test_df, class_names = prepare_and_save_splits()
    print(f"      Classes: {len(class_names)} | Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    if not args.skip_baseline:
        print("\n[3/5] Training Scikit-learn Classical ML baselines...")
        train_classical_baselines()
    else:
        print("\n[3/5] Skipping Classical ML baselines.")

    print(f"\n[4/5] Training TensorFlow/Keras Deep Learning model ({args.arch})...")
    train_model(
        arch=args.arch,
        epochs=args.epochs,
        fine_tune=args.fine_tune,
        pretrained=not args.no_pretrained,
    )

    print("\n[5/5] Generating Matplotlib & Seaborn report figures...")
    figs = generate_all_report_figures()
    for path in figs:
        print(f"      Saved: {path}")

    print("\nPipeline complete! Launch the web app with:")
    print("    streamlit run app.py")


if __name__ == "__main__":
    main()
