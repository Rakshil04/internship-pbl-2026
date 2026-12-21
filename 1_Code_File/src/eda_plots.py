"""Matplotlib, Seaborn, and Plotly visualizations for EDA, training, and evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from PIL import Image

from .config import (
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    DATASET_CSV,
    FIGURES_DIR,
    MODEL_COMPARISON_PATH,
    TRAINING_HISTORY_PATH,
    ensure_directories,
)
from .disease_info import get_disease_info

sns.set_theme(style="whitegrid", palette="Greens_d")


# ---------------------------------------------------------------------------
# Matplotlib / Seaborn Static Figure Exports (for reports, PPT & viva)
# ---------------------------------------------------------------------------

def save_class_distribution_plot(df: pd.DataFrame, out_path: Path = FIGURES_DIR / "class_distribution.png") -> Path:
    """Save horizontal Seaborn bar chart of image counts per class."""
    ensure_directories()
    counts = (
        df.groupby(["display_name", "status"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(10, 5.5))
    palette = {"Healthy": "#2E7D32", "Diseased": "#C65D2B"}
    sns.barplot(data=counts, y="display_name", x="count", hue="status", dodge=False, palette=palette, ax=ax)
    ax.set_title("Plant Leaf Dataset — Class Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Number of Images")
    ax.set_ylabel("")
    ax.legend(title="Leaf Status", loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, padding=3, fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_sample_grid_plot(df: pd.DataFrame, out_path: Path = FIGURES_DIR / "sample_leaves_grid.png") -> Path:
    """Save Matplotlib grid showing one representative image from each class."""
    ensure_directories()
    classes = sorted(df["class_name"].unique().tolist())
    n = len(classes)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.4))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, cls in zip(axes_flat, classes):
        sample_row = df[df["class_name"] == cls].iloc[0]
        with Image.open(sample_row["filepath"]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(sample_row["display_name"], fontsize=10, fontweight="bold", pad=6)
        ax.axis("off")

    for ax in axes_flat[n:]:
        ax.axis("off")

    plt.suptitle("Sample Leaf Images by Class", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_rgb_correlation_heatmap(df: pd.DataFrame, out_path: Path = FIGURES_DIR / "feature_correlation.png") -> Path:
    """Save Seaborn correlation heatmap of image metadata and color channels."""
    ensure_directories()
    cols = ["mean_r", "mean_g", "mean_b", "brightness", "file_size_kb", "width", "height"]
    valid = [c for c in cols if c in df.columns and df[c].nunique() > 1]
    corr = df[valid].corr()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGn", vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Dataset Image Metadata & Color Correlation Heatmap", fontsize=13, fontweight="bold", pad=10)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_training_curves_plot(
    hist_df: pd.DataFrame,
    out_path: Path = FIGURES_DIR / "training_curves.png",
) -> Path:
    """Save Matplotlib accuracy & loss curves across training epochs."""
    ensure_directories()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    epochs = hist_df["epoch"]

    ax1.plot(epochs, hist_df["accuracy"], marker="o", linewidth=2, color="#2E7D32", label="Train Accuracy")
    if "val_accuracy" in hist_df.columns:
        ax1.plot(epochs, hist_df["val_accuracy"], marker="s", linewidth=2, color="#1565C0", label="Val Accuracy")
    ax1.set_title("Model Accuracy per Epoch", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(0, 1.05)
    ax1.legend()

    ax2.plot(epochs, hist_df["loss"], marker="o", linewidth=2, color="#C65D2B", label="Train Loss")
    if "val_loss" in hist_df.columns:
        ax2.plot(epochs, hist_df["val_loss"], marker="s", linewidth=2, color="#6A1B9A", label="Val Loss")
    ax2.set_title("Model Loss per Epoch", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.legend()

    plt.suptitle("Deep Learning Training History", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_confusion_matrix_plot(
    cm_df: pd.DataFrame,
    out_path: Path = FIGURES_DIR / "confusion_matrix.png",
) -> Path:
    """Save Seaborn annotated confusion matrix heatmap."""
    ensure_directories()
    short_labels = [str(get_disease_info(c)["display_name"]) for c in cm_df.index]
    fig, ax = plt.subplots(figsize=(9, 7.2))
    sns.heatmap(
        cm_df.to_numpy(),
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=short_labels,
        yticklabels=short_labels,
        cbar_kws={"label": "Sample Count"},
        ax=ax,
    )
    ax.set_title("Test Set Confusion Matrix", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Class", fontweight="bold")
    ax.set_ylabel("True Class", fontweight="bold")
    plt.xticks(rotation=35, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_model_comparison_plot(
    comp_df: pd.DataFrame,
    out_path: Path = FIGURES_DIR / "model_comparison.png",
) -> Path:
    """Save Seaborn comparison chart contrasting Scikit-learn baselines vs Keras DL."""
    ensure_directories()
    melted = comp_df.melt(
        id_vars=["model", "family"],
        value_vars=["accuracy", "f1_weighted"],
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].map({"accuracy": "Accuracy", "f1_weighted": "Weighted F1"})
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=melted, x="model", y="Score", hue="Metric", palette=["#2E7D32", "#43A047"], ax=ax)
    ax.set_title("Model Benchmark: Classical ML vs Deep Learning", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("Test Score")
    ax.set_ylim(0, 1.12)
    plt.xticks(rotation=18, ha="right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Plotly Interactive Charts (for Streamlit UI)
# ---------------------------------------------------------------------------

def plotly_top_predictions(top_predictions: List[Dict[str, object]]) -> go.Figure:
    """Interactive horizontal bar chart showing top-K disease probabilities."""
    df = pd.DataFrame(top_predictions).sort_values("confidence_pct", ascending=True)
    colors = ["#2E7D32" if s == "Healthy" else "#C65D2B" for s in df["status"]]
    fig = go.Figure(
        go.Bar(
            x=df["confidence_pct"],
            y=df["display_name"],
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(0,0,0,0.08)", width=1)),
            text=[f"{v:.1f}%" for v in df["confidence_pct"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Confidence: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="Top Prediction Confidence Breakdown",
        xaxis_title="Confidence (%)",
        xaxis=dict(range=[0, 112]),
        yaxis_title="",
        height=max(260, 52 * len(df) + 70),
        margin=dict(l=10, r=30, t=45, b=35),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plotly_class_distribution(df: pd.DataFrame) -> go.Figure:
    """Interactive grouped class distribution bar chart."""
    counts = df.groupby(["display_name", "status"]).size().reset_index(name="count")
    fig = px.bar(
        counts.sort_values("count", ascending=True),
        x="count",
        y="display_name",
        color="status",
        orientation="h",
        color_discrete_map={"Healthy": "#2E7D32", "Diseased": "#C65D2B"},
        title="Dataset Distribution by Class & Health Status",
        labels={"count": "Image Count", "display_name": "", "status": "Status"},
        text="count",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        height=400,
        margin=dict(l=10, r=30, t=50, b=35),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plotly_rgb_box(df: pd.DataFrame) -> go.Figure:
    """Interactive Plotly RGB channel distribution across healthy vs diseased leaves."""
    melted = df.melt(
        id_vars=["status", "crop"],
        value_vars=["mean_r", "mean_g", "mean_b"],
        var_name="Channel",
        value_name="Mean Intensity",
    )
    melted["Channel"] = melted["Channel"].map({"mean_r": "Red", "mean_g": "Green", "mean_b": "Blue"})
    fig = px.box(
        melted,
        x="Channel",
        y="Mean Intensity",
        color="status",
        color_discrete_map={"Healthy": "#2E7D32", "Diseased": "#C65D2B"},
        title="Mean RGB Intensity: Healthy vs Diseased Leaves",
    )
    fig.update_layout(
        height=380,
        margin=dict(l=10, r=20, t=50, b=35),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plotly_training_curves(hist_df: pd.DataFrame) -> go.Figure:
    """Interactive dual-panel Plotly chart of training accuracy and loss."""
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Accuracy", "Cross-Entropy Loss"))
    fig.add_trace(
        go.Scatter(x=hist_df["epoch"], y=hist_df["accuracy"], mode="lines+markers", name="Train Acc", line=dict(color="#2E7D32", width=2.5)),
        row=1, col=1,
    )
    if "val_accuracy" in hist_df.columns:
        fig.add_trace(
            go.Scatter(x=hist_df["epoch"], y=hist_df["val_accuracy"], mode="lines+markers", name="Val Acc", line=dict(color="#1565C0", width=2.5, dash="dash")),
            row=1, col=1,
        )
    fig.add_trace(
        go.Scatter(x=hist_df["epoch"], y=hist_df["loss"], mode="lines+markers", name="Train Loss", line=dict(color="#C65D2B", width=2.5)),
        row=1, col=2,
    )
    if "val_loss" in hist_df.columns:
        fig.add_trace(
            go.Scatter(x=hist_df["epoch"], y=hist_df["val_loss"], mode="lines+markers", name="Val Loss", line=dict(color="#6A1B9A", width=2.5, dash="dash")),
            row=1, col=2,
        )
    fig.update_xaxes(title_text="Epoch", row=1, col=1)
    fig.update_xaxes(title_text="Epoch", row=1, col=2)
    fig.update_yaxes(title_text="Accuracy", range=[0, 1.05], row=1, col=1)
    fig.update_yaxes(title_text="Loss", row=1, col=2)
    fig.update_layout(
        height=380,
        hovermode="x unified",
        margin=dict(l=10, r=20, t=55, b=35),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plotly_model_comparison(comp_df: pd.DataFrame) -> go.Figure:
    """Interactive grouped bar chart comparing classical ML and deep learning models."""
    melted = comp_df.melt(
        id_vars=["model", "family"],
        value_vars=["accuracy", "precision_weighted", "recall_weighted", "f1_weighted"],
        var_name="Metric",
        value_name="Score",
    )
    metric_labels = {
        "accuracy": "Accuracy",
        "precision_weighted": "Precision",
        "recall_weighted": "Recall",
        "f1_weighted": "Weighted F1",
    }
    melted["Metric"] = melted["Metric"].map(metric_labels)
    fig = px.bar(
        melted,
        x="model",
        y="Score",
        color="Metric",
        barmode="group",
        color_discrete_sequence=["#1B5E20", "#2E7D32", "#66BB6A", "#0277BD"],
        title="Model Benchmark: Scikit-learn Baselines vs TensorFlow/Keras DL",
        text=melted["Score"].map(lambda x: f"{x:.2f}"),
    )
    fig.update_layout(
        yaxis=dict(range=[0, 1.12]),
        xaxis_title="",
        height=400,
        margin=dict(l=10, r=20, t=50, b=45),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plotly_leaf_health_breakdown(health_metrics: Dict[str, float]) -> go.Figure:
    """Interactive donut chart showing estimated green vs chlorotic vs necrotic leaf area."""
    healthy = max(0.0, health_metrics["healthy_green_pct"])
    yellow = max(0.0, health_metrics["yellowing_pct"])
    necrotic = max(0.0, health_metrics["necrotic_pct"])
    other = max(0.0, 100.0 - (healthy + yellow + necrotic))

    labels = ["Healthy Green Tissue", "Yellow Chlorosis", "Dark / Necrotic Spots"]
    values = [healthy, yellow, necrotic]
    colors = ["#2E7D32", "#E6B422", "#8D3B26"]
    if other > 1.0:
        labels.append("Other / Shaded Tissue")
        values.append(round(other, 1))
        colors.append("#90A4AE")

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="percent",
                hovertemplate="<b>%{label}</b><br>%{value:.1f}% of leaf area<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Leaf Surface Pigment Analysis",
        height=300,
        margin=dict(l=10, r=10, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plotly_history_breakdown(history_df: pd.DataFrame) -> go.Figure:
    """Interactive bar chart of predictions logged in history."""
    counts = history_df.groupby(["display_name", "status"]).size().reset_index(name="scans")
    fig = px.bar(
        counts.sort_values("scans", ascending=True),
        x="scans",
        y="display_name",
        color="status",
        orientation="h",
        color_discrete_map={"Healthy": "#2E7D32", "Diseased": "#C65D2B"},
        title="Logged Leaf Scans by Detected Condition",
        labels={"scans": "Number of Scans", "display_name": ""},
        text="scans",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        height=340,
        margin=dict(l=10, r=30, t=45, b=35),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig
