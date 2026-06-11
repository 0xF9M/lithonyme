"""Pipeline test (GrabCut segmentation + features + db).
Checks the critical points:
  1. same pebble + different background => close signature
  2. same pebble + rotated photo       => close signature (dHash aligned by PCA)
  3. different pebble                   => more distant signature
  4. the DB accepts / returns signatures
"""
import os
import sys
import random
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(__file__))
_db_file = os.path.join(tempfile.gettempdir(), "test_lithonyme.db")
os.environ["DB_PATH"] = _db_file
if os.path.exists(_db_file):
    os.remove(_db_file)

from app import segment, features, db


def make_pebble(seed, base_rgb, w=520, h=520):
    """Deterministic image of a pebble (textured centered ellipse) on a
    transparent background."""
    rng = random.Random(seed)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx, cy = w // 2, h // 2
    rx, ry = int(w * 0.30), int(h * 0.22)
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry],
              fill=(*base_rgb, 255))
    arr = np.array(img)
    for _ in range(900):
        x = rng.randint(cx - rx, cx + rx); y = rng.randint(cy - ry, cy + ry)
        if (x - cx) ** 2 / rx**2 + (y - cy) ** 2 / ry**2 <= 1:
            shade = rng.randint(-40, 40)
            arr[y, x, :3] = np.clip(arr[y, x, :3].astype(int) + shade, 0, 255)
    img = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(0.6))
    return img


def composite(pebble_rgba, bg_rgb, w=520, h=520):
    bg = Image.new("RGB", (w, h), bg_rgb)
    # some noise on the background to mimic grass/skin
    ba = np.array(bg).astype(int)
    ba += np.random.randint(-18, 18, ba.shape)
    bg = Image.fromarray(np.clip(ba, 0, 255).astype("uint8"))
    px = (w - pebble_rgba.width) // 2
    py = (h - pebble_rgba.height) // 2
    bg.paste(pebble_rgba, (px, py), pebble_rgba)
    return bg


def sig_of(pil):
    rgb, mask = segment.cutout(pil)
    s = features.analyze(rgb, mask)
    cover = mask.mean()
    return s, cover


print("== Test 1: same pebble, three different backgrounds ==")
pebble = make_pebble(seed=7, base_rgb=(150, 95, 70))
backgrounds = {"hand (skin)": (210, 170, 150),
               "grass":       (70, 120, 55),
               "leaf":        (40, 90, 45)}
sigs = {}
for label, bg in backgrounds.items():
    pil = composite(pebble, bg)
    s, cover = sig_of(pil)
    sigs[label] = s
    print(f"  {label:14s} -> name={s['name']:<14s} id={s['id']}  (mask {cover*100:.0f}%)")

labels = list(sigs)
print("\n  Resemblance across backgrounds (should be high):")
for i in range(len(labels)):
    for j in range(i + 1, len(labels)):
        sim = features.similarity(sigs[labels[i]], sigs[labels[j]])
        print(f"    {labels[i]:14s} vs {labels[j]:14s} : {sim}%")

print("\n== Test 2: same pebble, rotated photo (35 degrees) ==")
rotated = pebble.rotate(35, resample=Image.BICUBIC, expand=True)
pil = composite(rotated, (70, 120, 55))
s_rot, _ = sig_of(pil)
sim_rot = features.similarity(sigs["grass"], s_rot)
print(f"  name={s_rot['name']}  id={s_rot['id']}")
print(f"  resemblance upright vs rotated: {sim_rot}%  (should be high)")

print("\n== Test 3: different pebble (elongated gray) ==")
other = make_pebble(seed=99, base_rgb=(120, 122, 125))
pil = composite(other, (70, 120, 55))
s_other, _ = sig_of(pil)
print(f"  name={s_other['name']}  id={s_other['id']}")
sim_cross = features.similarity(sigs['grass'], s_other)
print(f"  resemblance (brown vs gray): {sim_cross}%  (should be lower)")

print("\n== Test 4: database ==")
db.init()
for label, s in sigs.items():
    db.insert(s, b"\x89PNG\r\n\x1a\n")  # minimal fake thumb
print(f"  inserted: {db.count()}")
neigh = sorted(
    [(o["name"], features.similarity(s_other, o)) for o in db.all_signatures()],
    key=lambda x: -x[1])
print(f"  neighbors of {s_other['name']}: {neigh[:3]}")

assert sim_rot >= 85, f"rotation: resemblance too low ({sim_rot}%)"
assert sim_cross < sim_rot, "the different pebble should be more distant"
print("\nOK")
