"""Hand-crafted leaf feature extraction (NumPy/Pillow) and Leaf Health Index analytics."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from PIL import Image


FEATURE_NAMES: List[str] = [
    "r_mean", "g_mean", "b_mean",
    "r_std", "g_std", "b_std",
    "h_mean", "s_mean", "v_mean",
    "h_std", "s_std", "v_std",
    "green_ratio", "yellow_ratio", "dark_lesion_ratio", "brown_ratio",
    "excess_green", "texture_grad", "leaf_area_ratio",
    "dark_spot_contrast",
    *[f"r_hist_{i}" for i in range(8)],
    *[f"g_hist_{i}" for i in range(8)],
    *[f"b_hist_{i}" for i in range(8)],
]


def _rgb_to_hsv_np(rgb_01: np.ndarray) -> np.ndarray:
    """Vectorized RGB [0,1] -> HSV [0,1] conversion without OpenCV."""
    r, g, b = rgb_01[..., 0], rgb_01[..., 1], rgb_01[..., 2]
    maxc = np.max(rgb_01, axis=-1)
    minc = np.min(rgb_01, axis=-1)
    delta = maxc - minc

    h = np.zeros_like(maxc)
    mask = delta > 1e-6
    r_m = mask & (maxc == r)
    g_m = mask & (maxc == g)
    b_m = mask & (maxc == b)
    h[r_m] = ((g[r_m] - b[r_m]) / delta[r_m]) % 6.0
    h[g_m] = ((b[g_m] - r[g_m]) / delta[g_m]) + 2.0
    h[b_m] = ((r[b_m] - g[b_m]) / delta[b_m]) + 4.0
    h /= 6.0

    s = np.zeros_like(maxc)
    nz = maxc > 1e-6
    s[nz] = delta[nz] / maxc[nz]
    v = maxc
    return np.stack([h, s, v], axis=-1)


def _segment_leaf_mask(rgb_01: np.ndarray, hsv: np.ndarray) -> np.ndarray:
    """Approximate foreground leaf mask separating foliage from neutral background."""
    s = hsv[..., 1]
    v = hsv[..., 2]
    exg = 2.0 * rgb_01[..., 1] - rgb_01[..., 0] - rgb_01[..., 2]
    mask = (s > 0.14) | (exg > 0.08) | (v < 0.42)
    if mask.mean() < 0.05:
        mask = np.ones(mask.shape, dtype=bool)
    return mask


def compute_leaf_health_metrics(image: Image.Image) -> Dict[str, float]:
    """Compute interpretable RGB/HSV vegetation & lesion metrics for the uploaded leaf."""
    img = image.convert("RGB").resize((160, 160))
    rgb_01 = np.asarray(img, dtype=np.float32) / 255.0
    hsv = _rgb_to_hsv_np(rgb_01)
    mask = _segment_leaf_mask(rgb_01, hsv)

    r, g, b = rgb_01[..., 0][mask], rgb_01[..., 1][mask], rgb_01[..., 2][mask]
    h, s, v = hsv[..., 0][mask], hsv[..., 1][mask], hsv[..., 2][mask]

    # Healthy green foliage
    healthy_green = (h >= 0.19) & (h <= 0.46) & (v >= 0.25) & (s >= 0.18)
    # Yellow chlorosis / halo tissue
    yellow_tissue = (h >= 0.11) & (h < 0.19) & (s >= 0.22) & (v >= 0.35)
    # Brown/necrotic/dark blight spots
    dark_lesion = (v < 0.32) | ((r > g * 0.92) & (v < 0.56) & (s > 0.18))
    # Affected ratio excludes healthy green overlap
    affected = (yellow_tissue | dark_lesion) & (~healthy_green)

    green_pct = float(healthy_green.mean() * 100.0)
    yellow_pct = float(yellow_tissue.mean() * 100.0)
    necrotic_pct = float(dark_lesion.mean() * 100.0)
    affected_pct = float(np.clip(affected.mean() * 100.0, 0.0, 100.0))

    # Weighted vegetation health score (0-100)
    health_score = float(np.clip(100.0 - (necrotic_pct * 1.9 + yellow_pct * 0.9), 5.0, 100.0))
    exg = float(np.mean(2.0 * g - r - b))

    return {
        "health_score": round(health_score, 1),
        "healthy_green_pct": round(green_pct, 1),
        "yellowing_pct": round(yellow_pct, 1),
        "necrotic_pct": round(necrotic_pct, 1),
        "affected_area_pct": round(affected_pct, 1),
        "mean_r": round(float(r.mean() * 255.0), 1),
        "mean_g": round(float(g.mean() * 255.0), 1),
        "mean_b": round(float(b.mean() * 255.0), 1),
        "excess_green_index": round(exg, 3),
        "leaf_coverage_pct": round(float(mask.mean() * 100.0), 1),
    }


def extract_feature_vector(image: Image.Image) -> np.ndarray:
    """Extract a fixed-length numeric feature vector for Scikit-learn baseline models."""
    img = image.convert("RGB").resize((128, 128))
    rgb_01 = np.asarray(img, dtype=np.float32) / 255.0
    hsv = _rgb_to_hsv_np(rgb_01)
    mask = _segment_leaf_mask(rgb_01, hsv)

    r, g, b = rgb_01[..., 0][mask], rgb_01[..., 1][mask], rgb_01[..., 2][mask]
    h, s, v = hsv[..., 0][mask], hsv[..., 1][mask], hsv[..., 2][mask]

    green_ratio = float(((h >= 0.19) & (h <= 0.46) & (v >= 0.25)).mean())
    yellow_ratio = float(((h >= 0.11) & (h < 0.19) & (s >= 0.22)).mean())
    dark_lesion_ratio = float((v < 0.30).mean())
    brown_ratio = float(((r > g * 0.90) & (v < 0.56) & (s > 0.18)).mean())
    excess_green = float(np.mean(2.0 * g - r - b))

    gray = 0.299 * rgb_01[..., 0] + 0.587 * rgb_01[..., 1] + 0.114 * rgb_01[..., 2]
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    texture_grad = float((gx + gy) / 2.0)

    leaf_area_ratio = float(mask.mean())
    dark_spot_contrast = float(np.percentile(v, 90) - np.percentile(v, 10))

    r_hist, _ = np.histogram(r, bins=8, range=(0.0, 1.0), density=True)
    g_hist, _ = np.histogram(g, bins=8, range=(0.0, 1.0), density=True)
    b_hist, _ = np.histogram(b, bins=8, range=(0.0, 1.0), density=True)

    feats = np.concatenate(
        [
            np.array(
                [
                    r.mean(), g.mean(), b.mean(),
                    r.std(), g.std(), b.std(),
                    h.mean(), s.mean(), v.mean(),
                    h.std(), s.std(), v.std(),
                    green_ratio, yellow_ratio, dark_lesion_ratio, brown_ratio,
                    excess_green, texture_grad, leaf_area_ratio,
                    dark_spot_contrast,
                ],
                dtype=np.float32,
            ),
            (r_hist / 8.0).astype(np.float32),
            (g_hist / 8.0).astype(np.float32),
            (b_hist / 8.0).astype(np.float32),
        ]
    )
    return feats


def extract_features_from_df(df) -> Tuple[np.ndarray, np.ndarray]:
    """Extract feature matrix X and integer label array y from a split DataFrame."""
    X_list = []
    y_list = []
    for _, row in df.iterrows():
        with Image.open(row["filepath"]) as im:
            X_list.append(extract_feature_vector(im))
        y_list.append(int(row["label_idx"]))
    return np.vstack(X_list), np.asarray(y_list, dtype=np.int32)
