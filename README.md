# Lithonyme

Gives every pebble a stable **name** and **fingerprint** from a single photo.
Two photos of the same pebble get a very close signature, regardless of the
background (hand, grass, leaf...) **and of the shooting angle**, because the
pebble is cut out and then realigned on its principal axis before any analysis.

**Lightweight** build: classic cutout with OpenCV (GrabCut), **no neural network,
no onnxruntime, no model to download**. Starts instantly and runs comfortably on
a small VPS (1 GB of RAM is enough).

FastAPI backend + SQLite serving a lightweight frontend (installable as a PWA on
your phone's home screen). One-command deployment.

## Quick start

    docker compose up -d --build

Then open http://localhost:8000

For each pebble: take or pick a photo, then either **tap on the pebble**
(recommended, it makes the cutout more reliable) or click "Analyze without
pointing". If the cutout is wrong, the "Re-cut" button lets you point again
without re-picking the photo.

## How it works

1. The photo is downscaled in the browser (<= 1280 px, EXIF orientation applied)
   before upload: fast upload, lighter server load.
2. Cutout via GrabCut (OpenCV), run on a 512 px copy (~4x faster) then the mask
   is scaled back up. Automatic mode (centered prior) or assisted (you tap on the
   pebble: that point seeds the foreground).
3. Signature computed only on the pebble's pixels, with the mask **eroded** by a
   few pixels to exclude the border halo contaminated by the background:
   - fingerprint: 64-bit dHash on the pattern, after rotating the pebble onto its
     principal axis (PCA) -> the same fingerprint regardless of shooting angle;
   - color: median Lab (robust to highlights) + HSV (labels), with L attenuated
     in the distance (lightness depends mostly on exposure);
   - shape: elongation (rotation-invariant) and roundness, derived from the mask.
4. Three-syllable name: color+lightness, saturation+shape, texture. Similar
   pebbles share the start of the name.
5. ID: TSCF.FINGERPRINT (Hue, Saturation, Lightness, Shape, then 16 hex).
6. Similarity: Hamming (texture) + deltaE color + shape distance, as a percentage.
   If a saved pebble is more than 90% similar, the interface warns you before
   saving a duplicate.

Heuristic similarity, not a certain identity.

## Why GrabCut and not a neural network

- Dependencies: OpenCV alone (vs onnxruntime + scipy + scikit-image).
- Docker image ~400-600 MB (vs ~2 GB), no model to download.
- RAM: a few tens of MB (vs a few hundred).
- The user tap makes up for the lack of a model. A good simplicity / robustness
  tradeoff for personal use.

## Storage

Designed for a VPS with little disk:

- cut-out thumbnails in **WebP with alpha** (~10-20 KB each, 5-10x more compact
  than PNG);
- `auto_vacuum=INCREMENTAL`: deleting a pebble actually frees the space;
- thumbnail size capped server-side (150 KB);
- Docker logs capped (5 MB x 2 files) in the compose file.

## Configuration

- DB_PATH        (default /data/lithonyme.db): SQLite file.
- MAX_SIDE       (default 1024): max long side for analysis (color, fingerprint).
- SEG_SIDE       (default 512):  max long side for GrabCut (speed).
- MAX_UPLOAD_MB  (default 15):   max upload size.
- API_TOKEN      (default empty): if set, analyze / save / delete require the
  `X-Api-Token` header. The frontend asks for the token once and remembers it.
  Essential if the instance is publicly exposed.

## VPS deployment with HTTPS

1. Domain (A record) -> VPS IP.
2. Edit the Caddyfile (your domain).
3. Remove the 8000:8000 port mapping from the app service if needed, then:

    docker compose --profile tls up -d --build

Caddy handles Let's Encrypt automatically. Remember to set API_TOKEN.

## Backup

Everything lives in data/lithonyme.db (thumbnails included). Copy this file to
archive your collection:

    cp data/lithonyme.db backups/lithonyme-$(date +%F).db

## API

- POST   /api/analyze            field file; seed_x, seed_y (0..1) optional
- POST   /api/pebbles            saves the signature returned by analyze
- GET    /api/pebbles?sort=sim   list (sim or date)
- GET    /api/pebbles/{pk}/thumb cut-out thumbnail (WebP, PNG for older ones)
- DELETE /api/pebbles/{pk}       deletes
- GET    /api/health             status + max_side + whether auth is enabled

With API_TOKEN set, analyze / pebbles (POST) / delete require `X-Api-Token`.

## Tests

    python test_pipeline.py

Checks that the same pebble yields a close signature across different backgrounds
(97-98%) and after rotating the photo (>= 85%), and that a different pebble stays
farther away.
