"""Scikit-learn Classical ML baseline benchmark (Random Forest, SVM, Logistic Regression).

Demonstrates why Deep Learning (CNNs / Transfer Learning) outperforms hand-crafted
feature models on complex leaf disease imagery, fulfilling the Scikit-learn component
of the AI/ML internship curriculum.
"""

from __future__ import annotations

import json
import time
from typing import Dict, List

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import (
    BASELINE_METRICS_PATH,
    BASELINE_MODEL_PATH,
    MODEL_COMPARISON_PATH,
    RANDOM_SEED,
    ensure_directories,
)
from .dataset import load_splits
from .features import extract_features_from_df


def train_classical_baselines() -> Dict[str, object]:
    """Train and evaluate classical ML classifiers on color/texture features."""
    ensure_directories()
    train_df, val_df, test_df, class_names = load_splits()

    print("Extracting hand-crafted RGB/HSV/texture features for Classical ML baselines...")
    X_train, y_train = extract_features_from_df(pd.concat([train_df, val_df], ignore_index=True))
    X_test, y_test = extract_features_from_df(test_df)

    candidates = {
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=220,
                        max_depth=14,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "SVM (RBF Kernel)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        C=3.0,
                        kernel="rbf",
                        probability=True,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
    }

    results: List[Dict[str, object]] = []
    best_name = ""
    best_f1 = -1.0
    best_pipeline = None

    for name, pipe in candidates.items():
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_sec = round(time.perf_counter() - t0, 2)

        preds = pipe.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, preds, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))

        row = {
            "model": name,
            "family": "Classical ML (Scikit-learn)",
            "accuracy": round(acc, 4),
            "precision_weighted": round(prec, 4),
            "recall_weighted": round(rec, 4),
            "f1_weighted": round(f1, 4),
            "train_time_sec": train_sec,
            "num_features": int(X_train.shape[1]),
        }
        results.append(row)
        print(f"  {name:22s} | Acc: {acc:.4f} | F1: {f1:.4f} | Time: {train_sec:.2f}s")

        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_pipeline = pipe

    joblib.dump(
        {"pipeline": best_pipeline, "model_name": best_name, "class_names": class_names},
        BASELINE_MODEL_PATH,
    )

    payload = {
        "best_model": best_name,
        "best_f1_weighted": round(best_f1, 4),
        "test_samples": int(len(y_test)),
        "models": results,
    }
    BASELINE_METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Update or create unified model comparison CSV (preserve DL row if already trained)
    comp_df = pd.DataFrame(results)
    if MODEL_COMPARISON_PATH.exists():
        existing = pd.read_csv(MODEL_COMPARISON_PATH)
        dl_rows = existing[existing["family"].str.contains("Deep Learning", na=False)]
        comp_df = pd.concat([comp_df, dl_rows], ignore_index=True)
    comp_df.to_csv(MODEL_COMPARISON_PATH, index=False)

    print(f"Saved best classical baseline ({best_name}) to {BASELINE_MODEL_PATH}")
    return payload


def main() -> None:
    train_classical_baselines()


if __name__ == "__main__":
    main()
