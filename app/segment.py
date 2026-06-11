"""
Classic cutout, no neural network and no onnxruntime. OpenCV (GrabCut) only.
Lightweight, starts instantly, no model to download.

Two modes:
  - automatic: centered rectangular prior (no gesture).
  - assisted:  the user taps once on the pebble; that point seeds the
               foreground, making the cutout far more robust on textured
               backgrounds (grass, leaf...).

The image is first downscaled (long side <= MAX_SIDE) to bound RAM and time.
GrabCut itself runs on an even smaller copy (SEG_SIDE): its cost is roughly
proportional to the pixel count, and the resulting mask is scaled back up with
no useful loss. Color and fingerprint stay computed at full resolution.
Returns (rgb uint8 HxWx3, mask bool HxW).
"""
from __future__ import annotations
import io
import os
import numpy as np
import cv2
from PIL import Image, ImageOps

MAX_SIDE = int(os.environ.get("MAX_SIDE", "1024"))
SEG_SIDE = int(os.environ.get("SEG_SIDE", "512"))


def _resize(pil: Image.Image) -> Image.Image:
    w, h = pil.size
    scale = min(1.0, MAX_SIDE / max(w, h))
    if scale < 1.0:
        pil = pil.resize((max(1, int(w * scale)), max(1, int(h * scale))),
                         Image.LANCZOS)
    return pil


def _clean(mask: np.ndarray) -> np.ndarray:
    """Keep the largest contour and fill holes (without scipy)."""
    m = (mask.astype(np.uint8)) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return mask.astype(bool)
    c = max(cnts, key=cv2.contourArea)
    out = np.zeros_like(m)
    cv2.drawContours(out, [c], -1, 255, thickness=cv2.FILLED)
    return out > 0


def _center_box(h, w):
    m = np.zeros((h, w), bool)
    m[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)] = True
    return m


def cutout(pil: Image.Image, seed=None):
    """seed = (x, y) in normalized 0..1 coordinates, or None. EXIF orientation
    is applied first: the browser shows the upright photo, so the seed is
    expressed in that frame."""
    pil = ImageOps.exif_transpose(pil)
    pil = _resize(pil.convert("RGB"))
    rgb = np.asarray(pil)
    H, W = rgb.shape[:2]

    scale = min(1.0, SEG_SIDE / max(H, W))
    if scale < 1.0:
        small = cv2.resize(rgb, (max(1, int(W * scale)), max(1, int(H * scale))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = rgb
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    mside = min(h, w)

    try:
        if seed is not None:
            sx = int(np.clip(seed[0], 0, 1) * (w - 1))
            sy = int(np.clip(seed[1], 0, 1) * (h - 1))
            mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
            b = max(2, int(0.04 * mside))                 # border = certain background
            mask[:b, :] = cv2.GC_BGD; mask[-b:, :] = cv2.GC_BGD
            mask[:, :b] = cv2.GC_BGD; mask[:, -b:] = cv2.GC_BGD
            cv2.circle(mask, (sx, sy), int(0.20 * mside), cv2.GC_PR_FGD, -1)
            cv2.circle(mask, (sx, sy), int(0.06 * mside), cv2.GC_FGD, -1)
            cv2.grabCut(bgr, mask, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
        else:
            rect = (int(w * 0.08), int(h * 0.08), int(w * 0.84), int(h * 0.84))
            mask = np.zeros((h, w), np.uint8)
            cv2.grabCut(bgr, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        m = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    except Exception as e:
        print(f"[segment] GrabCut failed, center fallback: {e}")
        m = _center_box(h, w)

    if m.shape != (H, W):
        m = cv2.resize(m.astype(np.uint8), (W, H),
                       interpolation=cv2.INTER_NEAREST) > 0
    if m.sum() < 0.01 * m.size:        # cutout failed -> center fallback
        m = _center_box(H, W)
    return rgb, _clean(m)


def thumbnail_webp(rgb: np.ndarray, mask: np.ndarray, size: int = 256) -> bytes:
    """Cut-out thumbnail as WebP with alpha: 5-10x more compact than PNG for
    equivalent visual quality — this is what sizes the DB."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        y0, y1, x0, x1 = 0, rgb.shape[0] - 1, 0, rgb.shape[1] - 1
    else:
        pad = 6
        y0 = max(0, ys.min() - pad); y1 = min(rgb.shape[0] - 1, ys.max() + pad)
        x0 = max(0, xs.min() - pad); x1 = min(rgb.shape[1] - 1, xs.max() + pad)
    crop = rgb[y0:y1 + 1, x0:x1 + 1]
    m = mask[y0:y1 + 1, x0:x1 + 1]
    rgba = np.dstack([crop, np.where(m, 255, 0).astype(np.uint8)])
    img = Image.fromarray(rgba, "RGBA")
    img.thumbnail((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=80, method=4)
    return buf.getvalue()
