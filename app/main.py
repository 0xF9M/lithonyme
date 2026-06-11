"""Lithonyme API.

Endpoints:
  POST /api/analyze        (multipart 'file')  -> cut out + analyze, does NOT
                                                  save, returns signature + neighbors.
  POST /api/pebbles        (json signature)    -> saves, returns {pk}.
  GET  /api/pebbles?sort=  (sim|date)          -> list (no blobs).
  GET  /api/pebbles/{pk}/thumb                 -> cut-out thumbnail (WebP/PNG).
  DELETE /api/pebbles/{pk}                     -> deletes.
  GET  /api/health                             -> status + active segmenter.
The SPA is served at /.

If the API_TOKEN env var is set, analyze / save / delete require the
X-Api-Token header (the frontend asks for it once and remembers it).
"""
from __future__ import annotations
import base64
import io
import os

from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Form, Header
from fastapi.responses import Response, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from . import db, features, segment

app = FastAPI(title="Lithonyme", version="2.1")
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

API_TOKEN = os.environ.get("API_TOKEN", "")
MAX_UPLOAD = int(os.environ.get("MAX_UPLOAD_MB", "15")) * 1024 * 1024
MAX_THUMB = 150 * 1024            # a 256px WebP thumbnail is ~10-20 KB
Image.MAX_IMAGE_PIXELS = 64_000_000   # decompression-bomb guard

db.init()


def _require_token(token: Optional[str]):
    if API_TOKEN and token != API_TOKEN:
        raise HTTPException(401, "Token requis.")


class PebbleIn(BaseModel):
    """Signature returned by /api/analyze, reposted as-is by the client.
    Extra fields (rgb, neighbors...) are ignored."""
    model_config = {"extra": "ignore"}
    id: str = Field(min_length=1, max_length=40)
    name: str = Field(min_length=1, max_length=60)
    dhash: str = Field(pattern=r"^[01]{64}$")
    lab: list[float] = Field(min_length=3, max_length=3)
    hsv: list[float] = Field(min_length=3, max_length=3)
    elong: float
    circ: float
    chips: list[str] = Field(max_length=8)
    thumb_b64: str = Field(max_length=2 * MAX_THUMB)


def _neighbors_for(sig: dict, k: int = 3, exclude_pk: int | None = None):
    out = []
    for other in db.all_signatures():
        if exclude_pk is not None and other["pk"] == exclude_pk:
            continue
        s = features.similarity(sig, other)
        out.append({"pk": other["pk"], "name": other["name"],
                    "id": other["id"], "similarity": s})
    out.sort(key=lambda x: x["similarity"], reverse=True)
    return out[:k]


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...),
            seed_x: Optional[float] = Form(None),
            seed_y: Optional[float] = Form(None),
            x_api_token: Optional[str] = Header(None)):
    _require_token(x_api_token)
    raw = file.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, f"Image trop lourde (max {MAX_UPLOAD // 2**20} Mo).")
    try:
        pil = Image.open(io.BytesIO(raw))
        pil.load()
    except Exception:
        raise HTTPException(400, "Image illisible.")

    seed = (seed_x, seed_y) if (seed_x is not None and seed_y is not None) else None
    rgb, mask = segment.cutout(pil, seed)
    sig = features.analyze(rgb, mask)
    thumb = segment.thumbnail_webp(rgb, mask, size=256)
    sig["thumb_b64"] = base64.b64encode(thumb).decode("ascii")
    sig["mask_ratio"] = round(float(mask.mean()), 4)
    sig["neighbors"] = _neighbors_for(sig, k=3)
    return JSONResponse(sig)


@app.post("/api/pebbles")
def save(rec: PebbleIn, x_api_token: Optional[str] = Header(None)):
    _require_token(x_api_token)
    try:
        thumb = base64.b64decode(rec.thumb_b64, validate=True)
    except Exception:
        raise HTTPException(422, "Vignette invalide.")
    if not (0 < len(thumb) <= MAX_THUMB):
        raise HTTPException(422, "Vignette trop lourde.")
    if thumb[:4] not in (b"RIFF", b"\x89PNG"):
        raise HTTPException(422, "Vignette invalide.")
    pk = db.insert(rec.model_dump(), thumb)
    return {"pk": pk}


@app.get("/api/pebbles")
def list_pebbles(sort: str = "sim"):
    sigs = db.all_signatures()
    if sort == "date":
        sigs.sort(key=lambda r: r["created_at"], reverse=True)
    else:  # "sim": sorting by ID groups look-alikes together
        sigs.sort(key=lambda r: r["id"])
    return [{"pk": s["pk"], "id": s["id"], "name": s["name"],
             "chips": s["chips"], "created_at": s["created_at"],
             "thumb_url": f"/api/pebbles/{s['pk']}/thumb"} for s in sigs]


@app.get("/api/pebbles/{pk}/thumb")
def thumb(pk: int):
    data = db.get_thumb(pk)
    if data is None:
        raise HTTPException(404, "Introuvable.")
    # recent thumbnails are WebP, older ones PNG
    media = "image/webp" if data[:4] == b"RIFF" else "image/png"
    return Response(content=data, media_type=media,
                    headers={"Cache-Control": "public, max-age=31536000"})


@app.delete("/api/pebbles/{pk}")
def remove_pebble(pk: int, x_api_token: Optional[str] = Header(None)):
    _require_token(x_api_token)
    if not db.delete(pk):
        raise HTTPException(404, "Introuvable.")
    return {"deleted": pk}


@app.get("/api/health")
def health():
    return {"status": "ok", "count": db.count(), "segmenter": "grabcut",
            "max_side": segment.MAX_SIDE, "auth": bool(API_TOKEN)}


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/", StaticFiles(directory=STATIC_DIR), name="static")
