#!/usr/bin/env python3

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


ROOT = Path(__file__).resolve().parents[1]
TEXTURE_DIR = ROOT / "materials" / "textures"
SOURCE_PHOTO = ROOT / "firewatch_real_fire.png"


def _rgba(size: tuple[int, int]) -> Image.Image:
    return Image.new("RGBA", size, (0, 0, 0, 0))


def _blurred_layer(base: Image.Image, radius: float) -> Image.Image:
    return base.filter(ImageFilter.GaussianBlur(radius=radius))


def _draw_flame(path: Path, seed: int, width: int = 768, height: int = 1024) -> None:
    rng = random.Random(seed)
    img = _rgba((width, height))

    # Soft orange glow, widest near the root.
    glow = _rgba((width, height))
    draw = ImageDraw.Draw(glow, "RGBA")
    for i in range(42):
        t = i / 41.0
        cy = int(height * (0.94 - t * 0.70 + rng.uniform(-0.012, 0.012)))
        half_w = int(width * (0.34 * (1.0 - t) + 0.035) * rng.uniform(0.82, 1.18))
        half_h = int(height * (0.11 * (1.0 - t) + 0.025))
        cx = int(width * (0.50 + math.sin(t * 9.0 + seed) * 0.055 + rng.uniform(-0.055, 0.055)))
        alpha = int(95 * (1.0 - t) + 28)
        draw.ellipse(
            [cx - half_w, cy - half_h, cx + half_w, cy + half_h],
            fill=(255, 88 + int(95 * t), 7, alpha),
        )
    img.alpha_composite(_blurred_layer(glow, 18))

    # Distinct flame tongues. These are intentionally irregular so the result
    # reads as a fire volume from the drone instead of a repeated icon.
    tongues = _rgba((width, height))
    draw = ImageDraw.Draw(tongues, "RGBA")
    for i in range(13):
        root_x = width * (0.32 + 0.36 * rng.random())
        root_y = height * (0.91 + rng.uniform(-0.025, 0.018))
        tip_x = width * (0.38 + 0.24 * rng.random())
        tip_y = height * (0.08 + 0.36 * rng.random())
        shoulder = width * rng.uniform(0.08, 0.20)
        base = width * rng.uniform(0.08, 0.18)
        color = rng.choice(
            [
                (255, 122, 12, 210),
                (255, 82, 4, 205),
                (255, 177, 30, 190),
                (210, 37, 4, 175),
            ]
        )
        points = [
            (root_x - base, root_y),
            (root_x - shoulder, root_y - height * rng.uniform(0.23, 0.46)),
            (tip_x, tip_y),
            (root_x + shoulder, root_y - height * rng.uniform(0.17, 0.38)),
            (root_x + base, root_y),
        ]
        draw.polygon(points, fill=color)
    img.alpha_composite(_blurred_layer(tongues, 3.2))

    # Hot inner core.
    core = _rgba((width, height))
    draw = ImageDraw.Draw(core, "RGBA")
    for i in range(8):
        t = i / 7.0
        cx = int(width * (0.50 + rng.uniform(-0.075, 0.075)))
        cy = int(height * (0.82 - t * 0.42))
        half_w = int(width * (0.13 * (1.0 - t) + 0.018))
        half_h = int(height * (0.11 * (1.0 - t) + 0.035))
        draw.ellipse(
            [cx - half_w, cy - half_h, cx + half_w, cy + half_h],
            fill=(255, 232, 102, int(175 * (1.0 - t) + 35)),
        )
    img.alpha_composite(_blurred_layer(core, 5.5))

    img.save(path)


def _draw_smoke(path: Path, seed: int, width: int = 1024, height: int = 1536) -> None:
    rng = random.Random(seed)
    img = _rgba((width, height))
    layer = _rgba((width, height))
    draw = ImageDraw.Draw(layer, "RGBA")

    for i in range(95):
        t = i / 94.0
        plume_w = width * (0.18 + 0.34 * t)
        cx = width * (0.50 + math.sin(t * 7.0 + seed) * 0.11 + rng.uniform(-0.13, 0.13))
        cy = height * (0.90 - 0.74 * t + rng.uniform(-0.035, 0.035))
        rx = plume_w * rng.uniform(0.16, 0.38)
        ry = height * rng.uniform(0.030, 0.082)
        gray = int(rng.uniform(42, 112) + 52 * t)
        alpha = int(rng.uniform(22, 74) * (1.08 - 0.45 * t))
        draw.ellipse(
            [cx - rx, cy - ry, cx + rx, cy + ry],
            fill=(gray, gray, gray, max(10, min(82, alpha))),
        )

    img.alpha_composite(_blurred_layer(layer, 19))

    # Dense lower smoke column, darker where it leaves the flame.
    core = _rgba((width, height))
    draw = ImageDraw.Draw(core, "RGBA")
    for i in range(28):
        t = i / 27.0
        cx = width * (0.50 + rng.uniform(-0.16, 0.16) * (1.0 - t * 0.35))
        cy = height * (0.86 - 0.42 * t)
        rx = width * rng.uniform(0.10, 0.22)
        ry = height * rng.uniform(0.035, 0.080)
        gray = int(rng.uniform(30, 78))
        draw.ellipse(
            [cx - rx, cy - ry, cx + rx, cy + ry],
            fill=(gray, gray, gray, int(rng.uniform(36, 82))),
        )
    img.alpha_composite(_blurred_layer(core, 11))

    img.save(path)


def _draw_scorch(path: Path, seed: int, size: int = 1024) -> None:
    rng = random.Random(seed)
    img = _rgba((size, size))
    draw = ImageDraw.Draw(img, "RGBA")
    cx = cy = size // 2

    for i in range(150):
        angle = rng.uniform(0, math.tau)
        dist = rng.uniform(0, size * 0.34)
        x = cx + math.cos(angle) * dist
        y = cy + math.sin(angle) * dist
        rx = rng.uniform(size * 0.025, size * 0.115)
        ry = rng.uniform(size * 0.014, size * 0.080)
        shade = rng.randint(16, 58)
        alpha = rng.randint(28, 105)
        draw.ellipse([x - rx, y - ry, x + rx, y + ry], fill=(shade, shade, shade, alpha))

    for i in range(45):
        angle = rng.uniform(0, math.tau)
        r1 = rng.uniform(size * 0.05, size * 0.12)
        r2 = rng.uniform(size * 0.26, size * 0.45)
        x1 = cx + math.cos(angle) * r1
        y1 = cy + math.sin(angle) * r1
        x2 = cx + math.cos(angle + rng.uniform(-0.12, 0.12)) * r2
        y2 = cy + math.sin(angle + rng.uniform(-0.12, 0.12)) * r2
        draw.line([x1, y1, x2, y2], fill=(18, 14, 11, rng.randint(35, 95)), width=rng.randint(3, 10))

    img = _blurred_layer(img, 5)
    draw = ImageDraw.Draw(img, "RGBA")
    for i in range(80):
        x = rng.gauss(cx, size * 0.12)
        y = rng.gauss(cy, size * 0.12)
        r = rng.uniform(2.0, 8.0)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=(255, rng.randint(70, 150), 8, rng.randint(70, 150)))

    img.save(path)


def _edge_fade(width: int, height: int, margin_x: float = 0.14, margin_y: float = 0.14) -> np.ndarray:
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    dx = np.minimum(xx / margin_x, (1.0 - xx) / margin_x)
    dy = np.minimum(yy / margin_y, (1.0 - yy) / margin_y)
    return np.clip(np.minimum(dx, dy), 0.0, 1.0) ** 0.85


def _photo_cutout(
    out_path: Path,
    box: tuple[int, int, int, int],
    output_size: tuple[int, int],
    mode: str,
    opacity: float,
    seed: int,
) -> None:
    if not SOURCE_PHOTO.exists():
        return

    rng = random.Random(seed)
    crop = Image.open(SOURCE_PHOTO).convert("RGB").crop(box)
    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
    crop = crop.resize(output_size, resample)
    crop = crop.filter(ImageFilter.GaussianBlur(radius=0.45))
    arr = np.asarray(crop).astype(np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    maxc = np.max(arr, axis=2)
    minc = np.min(arr, axis=2)
    sat = (maxc - minc) / np.maximum(maxc, 1.0)
    brightness = maxc / 255.0

    fire_score = np.clip((r - b - 18.0) / 95.0, 0.0, 1.0) * np.clip((g - b) / 70.0, 0.0, 1.0)
    fire_score = np.maximum(fire_score, np.clip((r - 145.0) / 90.0, 0.0, 1.0) * sat)

    # Smoke is mostly low-saturation, medium/dark structure. This mask keeps
    # the plume texture while letting the sky-like edges dissolve away.
    smoke_score = np.clip((0.78 - brightness) / 0.42, 0.0, 1.0)
    smoke_score *= np.clip((0.55 - sat) / 0.38, 0.0, 1.0)
    smoke_score += np.clip((b - g + 20.0) / 85.0, 0.0, 0.45)
    smoke_score = np.clip(smoke_score, 0.0, 1.0)

    if mode == "fire":
        alpha = np.maximum(fire_score * 1.10, smoke_score * 0.24)
        # Suppress scenery residue in fire sprites.
        alpha *= np.clip((r + g - 145.0) / 170.0, 0.0, 1.0)
        alpha = np.where(alpha < 0.18, 0.0, alpha)
    elif mode == "smoke":
        alpha = np.maximum(smoke_score * 0.90, fire_score * 0.75)
    else:
        alpha = np.maximum(smoke_score * 0.72, fire_score * 0.90)

    alpha *= _edge_fade(*output_size, margin_x=0.16, margin_y=0.16)
    alpha = np.clip(alpha * opacity, 0.0, 1.0)

    # Give each sprite a slightly different density profile.
    noise = np.asarray(
        Image.effect_noise(output_size, rng.uniform(38.0, 62.0)).filter(ImageFilter.GaussianBlur(5))
    ).astype(np.float32)
    noise = (noise - noise.min()) / max(1.0, noise.max() - noise.min())
    alpha *= 0.82 + noise * 0.26

    if mode == "fire":
        # Avoid pale rectangular residue if the renderer samples color from
        # low-alpha pixels at billboard edges.
        arr *= np.clip(alpha[..., None] * 2.6, 0.0, 1.0)
    else:
        arr *= 0.85

    rgba = np.dstack([arr, (alpha * 255.0).astype(np.uint8)])
    Image.fromarray(np.clip(rgba, 0, 255).astype(np.uint8), "RGBA").save(out_path)


def _boost_photo_cutout(src_path: Path, out_path: Path) -> None:
    if not src_path.exists():
        return

    arr = np.asarray(Image.open(src_path).convert("RGBA")).astype(np.float32)
    rgb = arr[..., :3]
    alpha = arr[..., 3] / 255.0

    # Preserve the irregular smoke/flame cutout while making it solid enough
    # that Gazebo's alpha blending still leaves a detector-positive plume.
    mean = rgb.mean(axis=2, keepdims=True)
    rgb = mean + (rgb - mean) * 1.55
    rgb[..., 0] *= 1.22
    rgb[..., 1] *= 1.09
    rgb[..., 2] *= 0.92

    alpha = np.where(alpha > 0.035, np.clip(alpha * 3.4 + 0.18, 0.0, 0.96), 0.0)
    alpha_img = Image.fromarray((alpha * 255).astype(np.uint8), "L").filter(
        ImageFilter.GaussianBlur(0.8)
    )
    alpha = np.asarray(alpha_img).astype(np.float32) / 255.0
    rgba = np.dstack([rgb, (alpha * 255.0).astype(np.uint8)])
    Image.fromarray(np.clip(rgba, 0, 255).astype(np.uint8), "RGBA").save(out_path)


def main() -> None:
    TEXTURE_DIR.mkdir(parents=True, exist_ok=True)
    for i, seed in enumerate((11, 17, 29, 43)):
        _draw_flame(TEXTURE_DIR / f"firewatch_flame_{i}.png", seed)
    for i, seed in enumerate((101, 131, 167, 197)):
        _draw_smoke(TEXTURE_DIR / f"firewatch_smoke_{i}.png", seed)
    _draw_scorch(TEXTURE_DIR / "firewatch_scorch.png", 311)
    _photo_cutout(
        TEXTURE_DIR / "firewatch_photo_plume_0.png",
        (0, 0, 1240, 820),
        (1024, 1024),
        "mixed",
        0.98,
        401,
    )
    _photo_cutout(
        TEXTURE_DIR / "firewatch_photo_plume_1.png",
        (60, 20, 1120, 860),
        (1024, 1180),
        "mixed",
        0.94,
        419,
    )
    _photo_cutout(
        TEXTURE_DIR / "firewatch_photo_plume_2.png",
        (200, 70, 1000, 830),
        (768, 1024),
        "mixed",
        0.98,
        443,
    )
    _boost_photo_cutout(
        TEXTURE_DIR / "firewatch_photo_plume_0.png",
        TEXTURE_DIR / "firewatch_boosted_plume_0.png",
    )
    _boost_photo_cutout(
        TEXTURE_DIR / "firewatch_photo_plume_1.png",
        TEXTURE_DIR / "firewatch_boosted_plume_1.png",
    )

if __name__ == "__main__":
    main()
