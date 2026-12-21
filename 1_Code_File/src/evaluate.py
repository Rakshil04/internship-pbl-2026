"""Generate all static Matplotlib & Seaborn report figures from saved artifacts.

Usage:
    python -m src.evaluate
"""

from __future__ import annotations

import pandas as pd

from .config import (
    CONFUSION_MATRIX_PATH,
    DATASET_CSV,
    MODEL_COMPARISON_PATH,
    TRAINING_HISTORY_PATH,
)
from .eda_plots import (
    save_class_distribution_plot,
    save_confusion_matrix_plot,
    save_model_comparison_plot,
    save_rgb_correlation_heatmap,
    save_sample_grid_plot,
    save_training_curves_plot,
)


def generate_all_report_figures() -> list[str]:
    """Generate all available EDA, training, confusion matrix, and comparison PNGs."""
    created = []
    if DATASET_CSV.exists():
        df = pd.read_csv(DATASET_CSV)
        created.append(str(save_class_distribution_plot(df)))
        created.append(str(save_sample_grid_plot(df)))
        created.append(str(save_rgb_correlation_heatmap(df)))

    if TRAINING_HISTORY_PATH.exists():
        hist_df = pd.read_csv(TRAINING_HISTORY_PATH)
        created.append(str(save_training_curves_plot(hist_df)))

    if CONFUSION_MATRIX_PATH.exists():
        cm_df = pd.read_csv(CONFUSION_MATRIX_PATH, index_col=0)
        created.append(str(save_confusion_matrix_plot(cm_df)))

    if MODEL_COMPARISON_PATH.exists():
        comp_df = pd.read_csv(MODEL_COMPARISON_PATH)
        created.append(str(save_model_comparison_plot(comp_df)))

    return created


def main() -> None:
    paths = generate_all_report_figures()
    if not paths:
        print("No dataset or training artifacts found yet. Run data generation and training first.")
        return
    print(f"Generated {len(paths)} report figures:")
    for p in paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
