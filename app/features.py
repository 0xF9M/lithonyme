"""
Signature of a pebble from the cut-out image (RGB) and its mask (boolean
foreground). Everything is computed only on the pebble's pixels, which makes
the signature nearly independent of the background.

Components:
  - color:       median Lab (distance) + HSV (labels / name), on an eroded mask
  - fingerprint: 64-bit dHash on the cropped pebble, rotated onto its principal
                 axis (invariant to the shooting angle)
  - shape:       elongation (rotation-invariant) + roundness (circularity)
"""
from __future__ import annotations
import math
import cv2
import numpy as np

HUE_CONS = ["m", "n", "r", "l", "v", "s", "k", "t"]   # hue (8-spoke ring)
NEU_CONS = ["g", "d", "b", "p"]                        # gray / neutral
TEX_CONS = ["b", "d", "f", "g", "j", "k", "l", "m",
            "n", "p", "r", "s", "t", "v", "z", "ch"]   # texture (16)
VOW = ["ou", "o", "a", "e", "i"]                       # dark -> light

FAMILIES = ["rougeatre", "orange", "jaune", "verdatre",
            "cyan", "bleute", "violace", "rose"]
LIGHT_WORDS = ["tres sombre", "sombre", "moyen", "clair", "tres clair"]
SAT_WORDS = ["neutre", "peu sature", "sature", "tres sature"]
SHAPE_WORDS = ["rond", "ovale", "allonge", "tres allonge"]
ROUND_WORDS = ["anguleux", "irregulier", "lisse", "tres lisse"]


def rgb_to_hsv(r, g, b):
    r, g, b = r / 255.0, g / 255.0, b / 255.0
    mx, mn = max(r, g, b), min(r, g, b)
    df = mx - mn
    h = 0.0
    if df != 0:
        if mx == r:
            h = ((g - b) / df) % 6
        elif mx == g:
            h = (b - r) / df + 2
        else:
            h = (r - g) / df + 4
        h *= 60
        if h < 0:
            h += 360
    s = 0.0 if mx == 0 else df / mx
    return h, s, mx


def rgb_to_lab(r, g, b):
    def f(c):
        c = c / 255.0
        c = ((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92
        return c
    R, G, B = f(r), f(g), f(b)
    X = (R * 0.4124 + G * 0.3576 + B * 0.1805) / 0.95047
    Y = (R * 0.2126 + G * 0.7152 + B * 0.0722) / 1.0
    Z = (R * 0.0193 + G * 0.1192 + B * 0.9505) / 1.08883

    def g_(t):
        return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116
    X, Y, Z = g_(X), g_(Y), g_(Z)
    return [116 * Y - 16, 500 * (X - Y), 200 * (Y - Z)]


def delta_e(a, b):
    """Lab distance with L attenuated: lightness depends mostly on the photo's
    exposure (shade, sun), far more than on the pebble itself."""
    dl, da, db = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    return math.sqrt((0.6 * dl) ** 2 + da ** 2 + db ** 2)


def _bbox(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        h, w = mask.shape
        return 0, h - 1, 0, w - 1
    return ys.min(), ys.max(), xs.min(), xs.max()


def erode_mask(mask: np.ndarray) -> np.ndarray:
    """Erode the mask by a few pixels: the cutout border is a pebble/background
    blend (halo) that would skew color and texture. Radius scales with the
    pebble size. Falls back to the raw mask if erosion empties it."""
    area = int(mask.sum())
    if area == 0:
        return mask
    r = max(2, int(0.015 * math.sqrt(area)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    er = cv2.erode(mask.astype(np.uint8), k) > 0
    return er if er.any() else mask


def median_color(rgb: np.ndarray, mask: np.ndarray):
    """Median RGB over the pebble's pixels: robust to specular highlights and
    shadows, which would drag a plain mean."""
    px = rgb[mask]
    if len(px) == 0:
        px = rgb.reshape(-1, 3)
    m = np.median(px, axis=0)
    return float(m[0]), float(m[1]), float(m[2])


def _principal_angle(mask: np.ndarray) -> float:
    """Angle (degrees) of the mask's principal axis, via PCA of coordinates."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return 0.0
    coords = np.stack([xs.astype(np.float64), ys.astype(np.float64)])
    cov = np.cov(coords)
    vals, vecs = np.linalg.eigh(cov)
    vx, vy = vecs[:, -1]
    return math.degrees(math.atan2(vy, vx))


def _dhash_bits(small: np.ndarray) -> str:
    return "".join("1" if small[y, x] < small[y, x + 1] else "0"
                   for y in range(8) for x in range(8))


def masked_dhash(rgb: np.ndarray, mask: np.ndarray) -> str:
    """64-bit dHash on the cropped pebble, first rotated to align its principal
    axis horizontally so two photos of the same pebble at different angles yield
    the same fingerprint. The background is replaced by the pebble's median
    luminance to avoid spurious gradients. The 180-degree ambiguity is resolved
    by keeping the smaller of the two fingerprints (canonical, hence identical
    from one photo to the next)."""
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1]
            + 0.114 * rgb[..., 2]).astype(np.float32)
    fill = float(np.median(gray[mask])) if mask.any() else float(gray.mean())
    gray = np.where(mask, gray, fill)

    y0, y1, x0, x1 = _bbox(mask)
    crop = gray[y0:y1 + 1, x0:x1 + 1]
    m = mask[y0:y1 + 1, x0:x1 + 1]

    ch, cw = crop.shape
    side = int(math.hypot(ch, cw)) + 2
    canvas = np.full((side, side), fill, np.float32)
    cm = np.zeros((side, side), np.uint8)
    oy, ox = (side - ch) // 2, (side - cw) // 2
    canvas[oy:oy + ch, ox:ox + cw] = crop
    cm[oy:oy + ch, ox:ox + cw] = m

    rot = cv2.getRotationMatrix2D((side / 2, side / 2), _principal_angle(m), 1.0)
    canvas = cv2.warpAffine(canvas, rot, (side, side),
                            flags=cv2.INTER_LINEAR, borderValue=fill)
    cm = cv2.warpAffine(cm, rot, (side, side), flags=cv2.INTER_NEAREST)

    y0, y1, x0, x1 = _bbox(cm > 0)
    aligned = canvas[y0:y1 + 1, x0:x1 + 1]
    small = cv2.resize(aligned, (9, 8), interpolation=cv2.INTER_AREA)
    return min(_dhash_bits(small), _dhash_bits(small[::-1, ::-1]))


def shape_features(mask: np.ndarray):
    """Elongation (rotation-invariant, via PCA of coordinates) and circularity
    (4*pi*area / perimeter^2 from the external contour)."""
    ys, xs = np.nonzero(mask)
    area = len(xs)
    if area < 10:
        return 1.0, 0.5
    coords = np.stack([xs.astype(np.float64), ys.astype(np.float64)])
    cov = np.cov(coords)
    eig = np.linalg.eigvalsh(cov)
    eig = np.clip(eig, 1e-6, None)
    elong = float(math.sqrt(eig[-1] / eig[0]))

    circ = 0.5
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        per = cv2.arcLength(c, True)
        if per > 0:
            circ = float(4 * math.pi * cv2.contourArea(c) / (per * per))
    return elong, max(0.0, min(1.0, circ))


def _gray4(n: int) -> int:
    return (n ^ (n >> 1)) & 0xF


def _bits_to_hex(bits: str) -> str:
    return "".join(format(int(bits[i:i + 4], 2), "x")
                   for i in range(0, len(bits), 4)).upper()


def describe(rgb_mean, bits, elong, circ):
    r, g, b = rgb_mean
    h, s, v = rgb_to_hsv(r, g, b)

    neutral = s < 0.14
    hue_b = int((h % 360) // 45) % 8
    sat_b = 0 if s < 0.14 else 1 if s < 0.40 else 2 if s < 0.65 else 3
    light_b = min(4, int(v * 5))
    elong_b = 0 if elong < 1.15 else 1 if elong < 1.4 else 2 if elong < 1.8 else 3
    round_b = 0 if circ < 0.55 else 1 if circ < 0.75 else 2 if circ < 0.9 else 3

    # name: 3 syllables (color+lightness / saturation+shape / texture)
    top4 = int(bits[0:4], 2)
    next4 = int(bits[4:8], 2)
    c1 = NEU_CONS[min(3, light_b)] if neutral else HUE_CONS[hue_b]
    syl1 = (c1 + VOW[light_b]).capitalize()
    syl2 = TEX_CONS[(sat_b * 4 + elong_b) % 16] + VOW[min(4, round_b + 1)]
    syl3 = TEX_CONS[top4] + VOW[next4 % 5]
    name = syl1 + syl2 + syl3

    # readable ID: Hue Sat Lightness Shape . fingerprint
    t_char = "G" if neutral else format(_gray4(hue_b), "x").upper()
    f_char = format(_gray4(elong_b * 4 + round_b) & 0xF, "x").upper()
    pid = f"{t_char}{sat_b}{light_b}{f_char}·{_bits_to_hex(bits)}"

    chips = [
        "gris / neutre" if neutral else FAMILIES[hue_b],
        LIGHT_WORDS[light_b],
        SAT_WORDS[sat_b],
        SHAPE_WORDS[elong_b],
        ROUND_WORDS[round_b],
    ]
    return name, pid, chips, (h, s, v)


def hamming(a: str, b: str) -> int:
    return sum(1 for x, y in zip(a, b) if x != y)


def similarity(a: dict, b: dict) -> int:
    """Resemblance as a percentage (0-100)."""
    dh = hamming(a["dhash"], b["dhash"]) / 64.0
    dc = min(1.0, delta_e(a["lab"], b["lab"]) / 60.0)
    de = min(1.0, abs(a["elong"] - b["elong"]) / 2.0)
    dr = abs(a["circ"] - b["circ"])
    ds = min(1.0, 0.6 * de + 0.4 * dr)
    dist = 0.45 * dh + 0.40 * dc + 0.15 * ds
    return round(100 * (1 - dist))


def analyze(rgb: np.ndarray, mask: np.ndarray) -> dict:
    core = erode_mask(mask)
    rgb_mean = median_color(rgb, core)
    bits = masked_dhash(rgb, core)
    elong, circ = shape_features(mask)   # shape follows the full silhouette
    name, pid, chips, hsv = describe(rgb_mean, bits, elong, circ)
    lab = rgb_to_lab(*rgb_mean)
    return {
        "id": pid,
        "name": name,
        "chips": chips,
        "dhash": bits,
        "lab": lab,
        "hsv": list(hsv),
        "rgb": [round(c) for c in rgb_mean],
        "elong": round(elong, 4),
        "circ": round(circ, 4),
    }
