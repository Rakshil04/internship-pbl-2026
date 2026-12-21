"""Grad-CAM explainability generator for TensorFlow/Keras plant disease models."""

from __future__ import annotations

from typing import Optional, Tuple

import matplotlib
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras


def _find_last_conv_model_and_layer(model: keras.Model) -> Tuple[Optional[keras.Model], Optional[str]]:
    """Locate the best convolutional feature map layer for both Custom CNN and nested MobileNetV2."""
    # Check directly on outer model first (e.g. PlantLeafCNN)
    for layer in reversed(model.layers):
        if isinstance(layer, keras.layers.Conv2D):
            return model, layer.name

    # Check nested backbone (e.g. MobileNetV2 inside functional model)
    for layer in reversed(model.layers):
        if isinstance(layer, keras.Model):
            for sub_layer in reversed(layer.layers):
                if isinstance(sub_layer, keras.layers.Conv2D):
                    return layer, sub_layer.name

    return None, None


def compute_gradcam_overlay(
    model: keras.Model,
    original_image: Image.Image,
    img_array: np.ndarray,
    class_idx: int,
    alpha: float = 0.42,
) -> Optional[Image.Image]:
    """Compute a Grad-CAM heatmap overlay showing which leaf regions drove the prediction.

    Args:
        model: Loaded Keras classification model.
        original_image: PIL RGB image at display resolution.
        img_array: Preprocessed batch array of shape ``(1, H, W, 3)`` (float32, 0..255).
        class_idx: Predicted class index to explain.
        alpha: Blend ratio of heatmap over original leaf image.

    Returns:
        PIL RGB image with Grad-CAM jet overlay, or ``None`` if architecture cannot be traced.
    """
    try:
        input_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)

        # Case 1: Custom CNN where Conv2D lives directly in outer model
        outer_conv_name = None
        for layer in reversed(model.layers):
            if isinstance(layer, keras.layers.Conv2D):
                outer_conv_name = layer.name
                break

        if outer_conv_name is not None:
            grad_model = keras.Model(
                inputs=model.inputs,
                outputs=[model.get_layer(outer_conv_name).output, model.output],
            )
            with tf.GradientTape() as tape:
                conv_outputs, predictions = grad_model(input_tensor, training=False)
                loss = predictions[:, class_idx]
            grads = tape.gradient(loss, conv_outputs)
        else:
            # Case 2: Nested backbone (e.g. MobileNetV2) — find the sub-model containing Conv2D
            backbone = None
            backbone_idx = None
            last_conv_name = None
            for idx, layer in enumerate(model.layers):
                if isinstance(layer, keras.Model) and not isinstance(layer, keras.Sequential):
                    for sub_layer in reversed(layer.layers):
                        if isinstance(sub_layer, keras.layers.Conv2D):
                            backbone = layer
                            backbone_idx = idx
                            last_conv_name = sub_layer.name
                            break
                if backbone is not None:
                    break
            if backbone is None or backbone_idx is None or last_conv_name is None:
                return None

            # Pass through layers preceding backbone (augmentation + rescaling)
            x = input_tensor
            for pre_layer in model.layers[1:backbone_idx]:
                x = pre_layer(x, training=False)

            sub_grad_model = keras.Model(
                inputs=backbone.inputs,
                outputs=[backbone.get_layer(last_conv_name).output, backbone.output],
            )
            with tf.GradientTape() as tape:
                conv_outputs, backbone_out = sub_grad_model(x, training=False)
                y = backbone_out
                for post_layer in model.layers[backbone_idx + 1:]:
                    y = post_layer(y, training=False)
                loss = y[:, class_idx]
            grads = tape.gradient(loss, conv_outputs)

        if grads is None:
            return None

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0.0)
        max_val = tf.reduce_max(heatmap)
        if float(max_val) > 1e-8:
            heatmap = heatmap / max_val
        heatmap_np = heatmap.numpy()

        # Resize heatmap smoothly to original image dimensions
        disp_img = original_image.convert("RGB")
        hm_img = Image.fromarray(np.uint8(np.clip(heatmap_np * 255.0, 0, 255)), mode="L")
        hm_img = hm_img.resize(disp_img.size, resample=Image.Resampling.BILINEAR)
        hm_norm = np.asarray(hm_img, dtype=np.float32) / 255.0

        # Apply perceptual jet colormap
        colormap = matplotlib.colormaps["jet"]
        hm_rgb = (colormap(hm_norm)[..., :3] * 255.0).astype(np.float32)
        orig_np = np.asarray(disp_img, dtype=np.float32)

        blended = (1.0 - alpha) * orig_np + alpha * hm_rgb
        return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
    except Exception:
        return None
