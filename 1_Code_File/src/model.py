"""TensorFlow / Keras Deep Learning architectures for plant leaf disease classification."""

from __future__ import annotations

from typing import Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .config import DL_MODEL_PATH, IMG_CHANNELS, IMG_SIZE, LEARNING_RATE


def build_augmentation_layer(name: str = "data_augmentation") -> keras.Sequential:
    """In-graph data augmentation applied automatically during training only."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.18),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.12),
        ],
        name=name,
    )


def build_custom_cnn(
    num_classes: int,
    img_size: Tuple[int, int] = IMG_SIZE,
    learning_rate: float = LEARNING_RATE,
) -> keras.Model:
    """Compact yet expressive CNN architecture designed for leaf lesion classification.

    Trains cleanly from scratch on CPU in minutes and provides a crisp final
    convolutional layer (``gradcam_conv``) for Grad-CAM explainability.
    """
    inputs = keras.Input(shape=(img_size[0], img_size[1], IMG_CHANNELS), name="leaf_image")
    x = build_augmentation_layer()(inputs)
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(x)

    # Block 1
    x = layers.Conv2D(32, 3, padding="same", use_bias=False, name="conv1")(x)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Activation("relu", name="relu1")(x)
    x = layers.MaxPooling2D(name="pool1")(x)

    # Block 2
    x = layers.Conv2D(64, 3, padding="same", use_bias=False, name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.Activation("relu", name="relu2")(x)
    x = layers.MaxPooling2D(name="pool2")(x)

    # Block 3
    x = layers.Conv2D(128, 3, padding="same", use_bias=False, name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.Activation("relu", name="relu3")(x)
    x = layers.MaxPooling2D(name="pool3")(x)

    # Block 4 (target layer for Grad-CAM)
    x = layers.Conv2D(192, 3, padding="same", use_bias=False, name="gradcam_conv")(x)
    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.Activation("relu", name="relu4")(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.35, name="drop1")(x)
    x = layers.Dense(128, activation="relu", name="fc1")(x)
    x = layers.Dropout(0.25, name="drop2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="PlantLeafCNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_mobilenetv2(
    num_classes: int,
    img_size: Tuple[int, int] = IMG_SIZE,
    learning_rate: float = LEARNING_RATE,
    pretrained: bool = True,
) -> Tuple[keras.Model, keras.Model]:
    """Transfer Learning model using MobileNetV2 backbone + custom classification head.

    Returns ``(model, base_model)`` so the training script can optionally unfreeze
    top layers for fine-tuning.
    """
    inputs = keras.Input(shape=(img_size[0], img_size[1], IMG_CHANNELS), name="leaf_image")
    x = build_augmentation_layer()(inputs)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenet_preprocess")(x)

    weights = "imagenet" if pretrained else None
    try:
        base_model = keras.applications.MobileNetV2(
            input_shape=(img_size[0], img_size[1], IMG_CHANNELS),
            include_top=False,
            weights=weights,
        )
    except Exception as exc:
        if not pretrained:
            raise
        print(f"Warning: Could not download ImageNet weights ({exc}). Falling back to random init.")
        base_model = keras.applications.MobileNetV2(
            input_shape=(img_size[0], img_size[1], IMG_CHANNELS),
            include_top=False,
            weights=None,
        )

    base_model.trainable = not pretrained
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.30, name="drop1")(x)
    x = layers.Dense(128, activation="relu", name="fc1")(x)
    x = layers.Dropout(0.20, name="drop2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="PlantLeafMobileNetV2")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def get_default_callbacks(model_path=DL_MODEL_PATH):
    """Standard Keras callbacks for stable convergence and checkpointing."""
    return [
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]
