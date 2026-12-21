"""End-to-end Deep Learning training script for Plant Disease Detection.

Usage examples:
    python -m src.train --arch mobilenetv2 --epochs 12 --fine-tune
    python -m src.train --arch cnn --epochs 18
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from tensorflow import keras

from .config import (
    BATCH_SIZE,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    DEFAULT_EPOCHS,
    DL_METRICS_PATH,
    DL_MODEL_PATH,
    FINE_TUNE_LR,
    IMG_SIZE,
    LEARNING_RATE,
    MODEL_COMPARISON_PATH,
    RANDOM_SEED,
    TRAINING_HISTORY_PATH,
    ensure_directories,
)
from .dataset import compute_weights, load_splits
from .model import build_custom_cnn, build_mobilenetv2, get_default_callbacks


def _build_tf_dataset(
    df: pd.DataFrame,
    img_size=IMG_SIZE,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = False,
) -> tf.data.Dataset:
    """Create a tf.data.Dataset from a Pandas split DataFrame."""
    paths = df["filepath"].astype(str).to_numpy()
    labels = df["label_idx"].astype(np.int32).to_numpy()

    def _load(path, label):
        raw = tf.io.read_file(path)
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, img_size)
        img = tf.cast(img, tf.float32)
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(df), seed=RANDOM_SEED, reshuffle_each_iteration=True)
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def train_model(
    arch: str = "mobilenetv2",
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = BATCH_SIZE,
    fine_tune: bool = False,
    fine_tune_epochs: int = 5,
    pretrained: bool = True,
) -> dict:
    """Train, optionally fine-tune, evaluate, and persist the Deep Learning model."""
    ensure_directories()
    keras.utils.set_random_seed(RANDOM_SEED)

    train_df, val_df, test_df, class_names = load_splits()
    num_classes = len(class_names)
    class_weights = compute_weights(train_df)

    print(f"Loaded splits -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print(f"Classes ({num_classes}): {class_names}")

    train_ds = _build_tf_dataset(train_df, batch_size=batch_size, shuffle=True)
    val_ds = _build_tf_dataset(val_df, batch_size=batch_size, shuffle=False)
    test_ds = _build_tf_dataset(test_df, batch_size=batch_size, shuffle=False)

    base_model = None
    if arch.lower() == "mobilenetv2":
        model, base_model = build_mobilenetv2(
            num_classes=num_classes,
            img_size=IMG_SIZE,
            learning_rate=LEARNING_RATE,
            pretrained=pretrained,
        )
        display_arch = "MobileNetV2 (Transfer Learning)" if pretrained else "MobileNetV2 (From Scratch)"
    elif arch.lower() == "cnn":
        model = build_custom_cnn(
            num_classes=num_classes,
            img_size=IMG_SIZE,
            learning_rate=LEARNING_RATE,
        )
        display_arch = "Custom CNN (Keras)"
    else:
        raise ValueError(f"Unsupported architecture '{arch}'. Choose 'mobilenetv2' or 'cnn'.")

    model.summary()
    callbacks = get_default_callbacks(DL_MODEL_PATH)

    t0 = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}

    # Optional Phase 2 fine-tuning for MobileNetV2
    if fine_tune and base_model is not None and pretrained:
        print("\nStarting Phase 2 Fine-Tuning (unfreezing top 30 MobileNetV2 layers)...")
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        ft_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1,
        )
        for k, vals in ft_history.history.items():
            history_dict.setdefault(k, []).extend([float(v) for v in vals])

    train_sec = round(time.perf_counter() - t0, 2)

    # Save training history CSV
    hist_df = pd.DataFrame(history_dict)
    hist_df.insert(0, "epoch", np.arange(1, len(hist_df) + 1))
    hist_df.to_csv(TRAINING_HISTORY_PATH, index=False)

    # Load best checkpoint for unbiased test evaluation
    best_model = keras.models.load_model(DL_MODEL_PATH)
    y_true = test_df["label_idx"].astype(np.int32).to_numpy()
    y_prob = best_model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    prec_w = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec_w = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    k_top = min(3, num_classes)
    top_k_acc = float(top_k_accuracy_score(y_true, y_prob, k=k_top, labels=list(range(num_classes))))

    # Save Scikit-learn classification report & confusion matrix
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report_dict).T.to_csv(CLASSIFICATION_REPORT_PATH)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(CONFUSION_MATRIX_PATH)

    metrics = {
        "model_name": display_arch,
        "architecture": arch.lower(),
        "pretrained": bool(pretrained),
        "fine_tuned": bool(fine_tune and pretrained and base_model is not None),
        "num_classes": num_classes,
        "img_size": list(IMG_SIZE),
        "epochs_completed": int(len(hist_df)),
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
        "accuracy": round(acc, 4),
        "top_3_accuracy": round(top_k_acc, 4),
        "precision_weighted": round(prec_w, 4),
        "recall_weighted": round(rec_w, 4),
        "f1_weighted": round(f1_w, 4),
        "f1_macro": round(f1_macro, 4),
        "train_time_sec": train_sec,
        "total_params": int(best_model.count_params()),
    }
    DL_METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Update unified model comparison CSV (Scikit-learn baselines vs Keras DL)
    dl_row = pd.DataFrame(
        [
            {
                "model": display_arch,
                "family": "Deep Learning (TensorFlow/Keras)",
                "accuracy": round(acc, 4),
                "precision_weighted": round(prec_w, 4),
                "recall_weighted": round(rec_w, 4),
                "f1_weighted": round(f1_w, 4),
                "train_time_sec": train_sec,
                "num_features": int(IMG_SIZE[0] * IMG_SIZE[1] * 3),
            }
        ]
    )
    if MODEL_COMPARISON_PATH.exists():
        existing = pd.read_csv(MODEL_COMPARISON_PATH)
        keep = existing[~existing["family"].str.contains("Deep Learning", na=False)]
        comp_df = pd.concat([keep, dl_row], ignore_index=True)
    else:
        comp_df = dl_row
    comp_df.to_csv(MODEL_COMPARISON_PATH, index=False)

    print("\n=== Deep Learning Test Evaluation ===")
    print(f"Model: {display_arch}")
    print(f"Accuracy: {acc:.4f} | Top-{k_top} Acc: {top_k_acc:.4f} | Weighted F1: {f1_w:.4f}")
    print(f"Saved model to: {DL_MODEL_PATH}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Plant Disease Detection Deep Learning model.")
    parser.add_argument("--arch", choices=["mobilenetv2", "cnn"], default="mobilenetv2")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--fine-tune", action="store_true", help="Run Phase 2 MobileNetV2 fine-tuning.")
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--no-pretrained", action="store_true", help="Skip ImageNet weights download.")
    args = parser.parse_args()

    train_model(
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        fine_tune=args.fine_tune,
        fine_tune_epochs=args.fine_tune_epochs,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
