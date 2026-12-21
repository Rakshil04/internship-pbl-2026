"""Generate realistic synthetic plant leaf images for offline testing & demo.

Creates PlantVillage-compatible class folders under ``data/raw/`` and curated
one-click test images under ``sample_images/``.

IMPORTANT: These synthetic images are strictly for verifying the end-to-end
AI/ML pipeline (EDA -> Baseline ML -> Keras DL -> Grad-CAM -> Streamlit UI)
without needing a 2 GB dataset download. For real-world agricultural accuracy,
replace ``data/raw/`` with the real PlantVillage dataset and re-run training.
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .config import DEFAULT_CLASSES, RAW_DATA_DIR, RANDOM_SEED, SAMPLE_IMAGES_DIR, ensure_directories


def _build_background(size: Tuple[int, int], rng: random.Random) -> Image.Image:
    """Create a soft, slightly textured natural/neutral laboratory background."""
    w, h = size
    base = np.zeros((h, w, 3), dtype=np.float32)
    tone = rng.randint(200, 232)
    warmth = rng.randint(-6, 8)
    base[..., 0] = tone + warmth
    base[..., 1] = tone + rng.randint(-4, 6)
    base[..., 2] = tone - warmth // 2

    # Gentle radial vignette
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    vignette = np.clip(1.0 - 0.14 * dist, 0.8, 1.0)[..., None]
    np_rng = np.random.default_rng(rng.randint(0, 10_000_000))
    noise = np_rng.normal(0, 3.0, (h, w, 3))
    arr = np.clip(base * vignette + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _leaf_polygon(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_rad: float,
    crop_style: str,
    rng: random.Random,
    n_pts: int = 96,
):
    """Return rotated polygon points for tomato, potato, or bell pepper leaf shapes."""
    pts = []
    serration_amp = 0.045 if crop_style == "tomato" else (0.015 if crop_style == "potato" else 0.008)
    serration_freq = 16 if crop_style == "tomato" else (10 if crop_style == "potato" else 6)
    phase = rng.uniform(0, 2 * math.pi)
    for i in range(n_pts):
        t = (2 * math.pi * i) / n_pts
        # Taper tip at t = -pi/2
        taper = 0.82 + 0.18 * math.sin(t)
        if math.sin(t) < 0:  # top tip
            taper *= 0.88 + 0.12 * math.cos(t)
        serr = 1.0 + serration_amp * math.sin(serration_freq * t + phase)
        if crop_style == "pepper":
            # Smooth glossy ovate shape
            local_x = rx * math.cos(t) * (0.95 + 0.15 * math.sin(t)) * serr
            local_y = ry * math.sin(t) * (1.05 if math.sin(t) < 0 else 0.92)
        elif crop_style == "potato":
            # Broader rounded leaflet
            local_x = rx * 1.12 * math.cos(t) * taper * serr
            local_y = ry * 0.96 * math.sin(t)
        else:
            # Classic pointed serrated tomato leaflet
            local_x = rx * 0.86 * math.cos(t) * (0.85 + 0.25 * math.cos(t / 2)) * serr
            local_y = ry * 1.08 * math.sin(t)
        rot_x = cx + local_x * math.cos(angle_rad) - local_y * math.sin(angle_rad)
        rot_y = cy + local_x * math.sin(angle_rad) + local_y * math.cos(angle_rad)
        pts.append((rot_x, rot_y))
    return pts


def _draw_veins(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    ry: float,
    rx: float,
    angle_rad: float,
    vein_color: Tuple[int, int, int],
) -> None:
    """Draw a central midrib and symmetric lateral veins."""
    def rot(lx: float, ly: float):
        return (
            cx + lx * math.cos(angle_rad) - ly * math.sin(angle_rad),
            cy + lx * math.sin(angle_rad) + ly * math.cos(angle_rad),
        )

    # Stem / petiole and midrib
    draw.line([rot(0, ry * 1.22), rot(0, -ry * 0.88)], fill=vein_color, width=3)
    for k in range(5):
        y_start = ry * (0.65 - k * 0.30)
        span = rx * (0.66 - 0.08 * abs(k - 2))
        y_end = y_start - ry * 0.20
        draw.line([rot(0, y_start), rot(-span, y_end)], fill=vein_color, width=2)
        draw.line([rot(0, y_start), rot(span, y_end)], fill=vein_color, width=2)


def _apply_disease_pathology(
    leaf_img: Image.Image,
    mask: Image.Image,
    condition: str,
    rng: random.Random,
) -> Image.Image:
    """Overlay distinctive visual disease symptoms clipped strictly to the leaf mask."""
    w, h = leaf_img.size
    overlay = leaf_img.copy()
    draw = ImageDraw.Draw(overlay, "RGBA")
    mask_arr = np.array(mask)
    ys, xs = np.where(mask_arr > 180)
    if len(xs) == 0:
        return leaf_img

    def pick_leaf_point():
        idx = rng.randint(0, len(xs) - 1)
        return int(xs[idx]), int(ys[idx])

    if condition == "Early_blight":
        # Concentric brown 'target-board' rings surrounded by yellow halos
        num_lesions = rng.randint(5, 10)
        for _ in range(num_lesions):
            px, py = pick_leaf_point()
            r = rng.randint(9, 20)
            # Yellow chlorotic halo
            draw.ellipse([px - r - 5, py - r - 5, px + r + 5, py + r + 5], fill=(195, 185, 58, 170))
            # Outer dark brown ring
            draw.ellipse([px - r, py - r, px + r, py + r], fill=(92, 56, 30, 235))
            # Middle lighter ring
            r2 = max(4, int(r * 0.65))
            draw.ellipse([px - r2, py - r2, px + r2, py + r2], fill=(130, 86, 46, 230))
            # Inner dark bullseye
            r3 = max(2, int(r * 0.34))
            draw.ellipse([px - r3, py - r3, px + r3, py + r3], fill=(60, 35, 18, 245))

    elif condition == "Late_blight":
        # Large irregular dark water-soaked olive-black blotches
        num_blotches = rng.randint(3, 6)
        for _ in range(num_blotches):
            px, py = pick_leaf_point()
            rx = rng.randint(20, 40)
            ry = rng.randint(18, 36)
            # Water-soaked olive rim
            draw.ellipse([px - rx - 5, py - ry - 5, px + rx + 5, py + ry + 5], fill=(78, 86, 48, 165))
            # Irregular dark necrotic patch built from overlapping ellipses
            for _j in range(4):
                ox = rng.randint(-rx // 2, rx // 2)
                oy = rng.randint(-ry // 2, ry // 2)
                sr = rng.randint(10, 22)
                draw.ellipse(
                    [px + ox - sr, py + oy - sr, px + ox + sr, py + oy + sr],
                    fill=(rng.randint(34, 58), rng.randint(30, 46), rng.randint(22, 34), 225),
                )

    elif condition == "Leaf_Mold":
        # Pale yellow irregular patches with fuzzy olive-gray velvety mold spots
        num_patches = rng.randint(6, 11)
        for _ in range(num_patches):
            px, py = pick_leaf_point()
            r = rng.randint(12, 26)
            draw.ellipse([px - r, py - r, px + r, py + r], fill=(214, 206, 82, 165))
            r_mold = max(5, int(r * 0.58))
            draw.ellipse(
                [px - r_mold, py - r_mold, px + r_mold, py + r_mold],
                fill=(112, 116, 78, 175),
            )
            for _j in range(5):
                ox = rng.randint(-r_mold, r_mold)
                oy = rng.randint(-r_mold, r_mold)
                draw.ellipse([px + ox - 3, py + oy - 3, px + ox + 3, py + oy + 3], fill=(92, 98, 66, 145))

    elif condition == "Bacterial_spot":
        # Many tiny dark brown-black angular spots with faint yellow margins
        num_spots = rng.randint(22, 42)
        for _ in range(num_spots):
            px, py = pick_leaf_point()
            r = rng.randint(2, 6)
            draw.ellipse([px - r - 2, py - r - 2, px + r + 2, py + r + 2], fill=(182, 178, 62, 130))
            draw.polygon(
                [
                    (px - r, py - r // 2),
                    (px, py - r),
                    (px + r, py - r // 2),
                    (px + r - 1, py + r),
                    (px - r + 1, py + r - 1),
                ],
                fill=(rng.randint(36, 56), rng.randint(26, 38), rng.randint(18, 28), 240),
            )

    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=0.5))
    return Image.composite(overlay, leaf_img, mask)


def generate_leaf_image(
    class_name: str,
    size: Tuple[int, int] = (224, 224),
    seed: int = 0,
) -> Image.Image:
    """Synthesize one realistic leaf image for the given PlantVillage class label."""
    rng = random.Random(seed)
    w, h = size

    if "tomato" in class_name.lower():
        crop_style = "tomato"
        base_rgb = (rng.randint(52, 82), rng.randint(128, 165), rng.randint(44, 72))
    elif "potato" in class_name.lower():
        crop_style = "potato"
        base_rgb = (rng.randint(60, 92), rng.randint(135, 170), rng.randint(48, 76))
    else:
        crop_style = "pepper"
        base_rgb = (rng.randint(32, 58), rng.randint(110, 148), rng.randint(38, 64))

    condition = class_name.split("___", 1)[-1] if "___" in class_name else "healthy"

    bg = _build_background(size, rng)
    cx = w / 2 + rng.uniform(-10, 10)
    cy = h / 2 + rng.uniform(-8, 10)
    rx = w * rng.uniform(0.27, 0.34)
    ry = h * rng.uniform(0.32, 0.40)
    angle = rng.uniform(-0.45, 0.45)

    poly = _leaf_polygon(cx, cy, rx, ry, angle, crop_style, rng)

    # Subtle drop shadow for depth
    shadow_mask = Image.new("L", size, 0)
    shadow_poly = [(x + 5, y + 7) for x, y in poly]
    ImageDraw.Draw(shadow_mask).polygon(shadow_poly, fill=70)
    shadow_mask = shadow_mask.filter(ImageFilter.GaussianBlur(radius=6))
    shadow_layer = Image.new("RGB", size, (30, 35, 30))
    bg = Image.composite(shadow_layer, bg, shadow_mask)

    # Leaf silhouette mask
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon(poly, fill=255)

    # Leaf lamina shading (natural gradient + fine chlorophyll texture)
    yy, xx = np.mgrid[0:h, 0:w]
    grad = 1.0 + 0.16 * np.sin((xx - cx) / max(rx, 1.0) * 1.1) - 0.12 * ((yy - cy) / max(ry, 1.0))
    np_rng = np.random.default_rng(seed + 1337)
    tex = np_rng.normal(0, 5.5, (h, w, 3))
    leaf_arr = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        leaf_arr[..., c] = base_rgb[c] * grad + tex[..., c]
    leaf_img = Image.fromarray(np.clip(leaf_arr, 0, 255).astype(np.uint8), mode="RGB")

    # Subtle leaf veins
    vein_color = (
        min(255, base_rgb[0] + 34),
        min(255, base_rgb[1] + 36),
        min(255, base_rgb[2] + 24),
    )
    vein_draw = ImageDraw.Draw(leaf_img)
    _draw_veins(vein_draw, cx, cy, ry, rx, angle, vein_color)

    # Apply disease lesions if not healthy
    if condition.lower() != "healthy":
        leaf_img = _apply_disease_pathology(leaf_img, mask, condition, rng)

    # Composite onto background
    soft_mask = mask.filter(ImageFilter.GaussianBlur(radius=0.8))
    return Image.composite(leaf_img, bg, soft_mask)


def generate_dataset(
    images_per_class: int = 40,
    size: Tuple[int, int] = (224, 224),
    seed: int = RANDOM_SEED,
    overwrite: bool = False,
) -> int:
    """Populate ``data/raw/<class>/`` and ``sample_images/`` with synthetic leaf images."""
    ensure_directories()
    total = 0
    for cls_idx, cls_name in enumerate(DEFAULT_CLASSES):
        cls_dir = RAW_DATA_DIR / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        existing = list(cls_dir.glob("*.jpg"))
        if existing and not overwrite:
            total += len(existing)
            continue

        # Vary counts slightly to mirror mild real-world class imbalance
        rng = random.Random(seed + cls_idx * 97)
        count = images_per_class + rng.randint(-4, 6)
        for i in range(max(12, count)):
            img_seed = seed * 1000 + cls_idx * 100 + i
            img = generate_leaf_image(cls_name, size=size, seed=img_seed)
            out_path = cls_dir / f"{cls_name}_{i + 1:03d}.jpg"
            img.save(out_path, quality=92)
            total += 1

        # Save one clean sample image per class for one-click Streamlit demo
        sample_img = generate_leaf_image(cls_name, size=size, seed=seed * 5000 + cls_idx)
        sample_img.save(SAMPLE_IMAGES_DIR / f"sample_{cls_name}.jpg", quality=94)

    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic leaf dataset for offline pipeline testing.")
    parser.add_argument("--per-class", type=int, default=40, help="Approximate images per class.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing generated images.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed.")
    args = parser.parse_args()

    total = generate_dataset(images_per_class=args.per_class, seed=args.seed, overwrite=args.overwrite)
    print(f"Generated/verified {total} synthetic leaf images across {len(DEFAULT_CLASSES)} classes in {RAW_DATA_DIR}")
    print(f"Curated demo images saved to {SAMPLE_IMAGES_DIR}")


if __name__ == "__main__":
    main()
