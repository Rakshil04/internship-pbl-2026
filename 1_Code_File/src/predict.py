"""Unified inference engine for Plant Disease Detection (Keras DL + Leaf Health + Grad-CAM)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from tensorflow import keras

from .config import CLASS_NAMES_PATH, DL_MODEL_PATH, IMG_SIZE
from .disease_info import get_disease_info
from .features import compute_leaf_health_metrics
from .gradcam import compute_gradcam_overlay


@dataclass
class PredictionResult:
    """Structured output returned by ``PlantDiseasePredictor.predict``."""

    class_name: str
    display_name: str
    crop: str
    condition: str
    status: str
    severity: str
    confidence: float
    top_predictions: List[Dict[str, object]]
    disease_info: Dict[str, object]
    health_metrics: Dict[str, float]
    gradcam_image: Optional[Image.Image]
    model_name: str


class PlantDiseasePredictor:
    """Loads the trained Keras model and performs end-to-end leaf disease inference."""

    def __init__(self, model_path=DL_MODEL_PATH, class_names_path=CLASS_NAMES_PATH):
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained Deep Learning model not found at {model_path}. "
                "Run `python -m src.train` first."
            )
        if not class_names_path.exists():
            raise FileNotFoundError(
                f"Class names mapping not found at {class_names_path}. "
                "Run `python -m src.dataset` or `python -m src.train` first."
            )
        self.model = keras.models.load_model(model_path)
        self.class_names: List[str] = json.loads(class_names_path.read_text(encoding="utf-8"))
        # Auto-detect expected spatial input size from loaded model
        input_shape = self.model.input_shape
        if isinstance(input_shape, tuple) and len(input_shape) >= 3 and input_shape[1] and input_shape[2]:
            self.img_size: Tuple[int, int] = (int(input_shape[1]), int(input_shape[2]))
        else:
            self.img_size = IMG_SIZE

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        """Resize RGB leaf image to model input tensor (float32 0..255; model rescales internally)."""
        rgb = image.convert("RGB").resize(self.img_size, resample=Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32)
        return np.expand_dims(arr, axis=0)

    def predict(
        self,
        image: Image.Image,
        top_k: int = 5,
        generate_gradcam: bool = True,
        gradcam_alpha: float = 0.42,
    ) -> PredictionResult:
        """Run prediction, top-K ranking, health metrics, and optional Grad-CAM explainability."""
        batch = self._preprocess(image)
        probs = self.model.predict(batch, verbose=0)[0]

        k = min(top_k, len(self.class_names))
        top_indices = np.argsort(probs)[::-1][:k]
        best_idx = int(top_indices[0])
        best_class = self.class_names[best_idx]
        best_conf = float(probs[best_idx])

        top_preds = []
        for idx in top_indices:
            cls = self.class_names[int(idx)]
            info = get_disease_info(cls)
            top_preds.append(
                {
                    "class_name": cls,
                    "display_name": str(info["display_name"]),
                    "crop": str(info["crop"]),
                    "status": str(info["status"]),
                    "probability": float(probs[int(idx)]),
                    "confidence_pct": round(float(probs[int(idx)]) * 100.0, 2),
                }
            )

        best_info = get_disease_info(best_class)
        health_metrics = compute_leaf_health_metrics(image)
        gradcam_img = (
            compute_gradcam_overlay(self.model, image, batch, best_idx, alpha=gradcam_alpha)
            if generate_gradcam
            else None
        )

        return PredictionResult(
            class_name=best_class,
            display_name=str(best_info["display_name"]),
            crop=str(best_info["crop"]),
            condition=str(best_info["condition"]),
            status=str(best_info["status"]),
            severity=str(best_info["severity"]),
            confidence=best_conf,
            top_predictions=top_preds,
            disease_info=best_info,
            health_metrics=health_metrics,
            gradcam_image=gradcam_img,
            model_name=self.model.name,
        )
