from fastapi import FastAPI, UploadFile, File, Form
import uvicorn
from pathlib import Path
import shutil
import uuid
import logging

from models import FindItModel
from utils import extract_frames, frame_to_base64, is_image_file, is_video_file

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="FindIt API")

logger.info("Initializing FindIt models (first run downloads ~2.6 GB)...")
model = FindItModel()

Path("temp").mkdir(exist_ok=True)


def _save_upload(upload: UploadFile, dest: Path) -> None:
    with open(dest, "wb") as f:
        shutil.copyfileobj(upload.file, f)


def _get_frames_from_media(
    media_path: str, frame_interval: float, request_dir: Path
) -> list[tuple[str, float]]:
    if is_image_file(media_path):
        return [(media_path, 0.0)]
    if is_video_file(media_path):
        frames_dir = str(request_dir / "frames")
        return extract_frames(media_path, interval_seconds=frame_interval, output_dir=frames_dir)
    logger.warning(f"Unknown media type: {media_path}")
    return []


def _media_filename(upload: UploadFile) -> str:
    original = upload.filename or "media.mp4"
    ext = Path(original).suffix.lower()
    if not ext:
        ext = ".mp4"
    return f"media{ext}"


@app.post("/search/visual")
async def search_visual(
    query_image: UploadFile = File(...),
    media: UploadFile = File(...),
    frame_interval: float = Form(2.0),
):
    request_id  = uuid.uuid4().hex[:8]
    request_dir = Path("temp") / request_id
    request_dir.mkdir(parents=True, exist_ok=True)

    try:
        query_path = request_dir / "query.jpg"
        media_path = request_dir / _media_filename(media)
        _save_upload(query_image, query_path)
        _save_upload(media, media_path)

        query_emb = model.get_image_embedding(str(query_path))
        frames    = _get_frames_from_media(str(media_path), frame_interval, request_dir)

        if not frames:
            return {"matches": [], "total_frames_analyzed": 0, "search_mode": "visual"}

        frame_paths      = [fp for fp, _ in frames]
        frame_embeddings = model.get_batch_image_embeddings(frame_paths)
        matches          = model.find_visual_matches(query_emb, frame_embeddings)

        results = []
        for similarity, idx in matches:
            frame_path, timestamp = frames[idx]
            results.append({
                "timestamp":  round(timestamp, 1),
                "similarity": round(similarity, 4),
                "thumbnail":  frame_to_base64(frame_path),
            })

        logger.info(f"Visual search: {len(results)} matches from {len(frames)} frames")
        return {
            "matches":               results,
            "total_frames_analyzed": len(frames),
            "search_mode":           "visual",
        }

    finally:
        shutil.rmtree(request_dir, ignore_errors=True)


@app.post("/search/text")
async def search_text(
    media: UploadFile = File(...),
    query_text: str = Form(...),
    frame_interval: float = Form(2.0),
):
    request_id  = uuid.uuid4().hex[:8]
    request_dir = Path("temp") / request_id
    request_dir.mkdir(parents=True, exist_ok=True)

    try:
        media_path = request_dir / _media_filename(media)
        _save_upload(media, media_path)

        frames = _get_frames_from_media(str(media_path), frame_interval, request_dir)

        if not frames:
            return {"matches": [], "total_frames_analyzed": 0, "search_mode": "text"}

        frame_paths = [fp for fp, _ in frames]
        matches     = model.text_search(frame_paths, query_text)

        results = []
        for confidence, idx in matches:
            frame_path, timestamp = frames[idx]
            results.append({
                "timestamp":  round(timestamp, 1),
                "similarity": round(confidence, 4),
                "thumbnail":  frame_to_base64(frame_path),
            })

        logger.info(f"Text search: {len(results)} matches from {len(frames)} frames")
        return {
            "matches":               results,
            "total_frames_analyzed": len(frames),
            "search_mode":           "text",
        }

    finally:
        shutil.rmtree(request_dir, ignore_errors=True)


@app.post("/search/ocr")
async def search_ocr(
    media: UploadFile = File(...),
    query_text: str = Form(...),
    frame_interval: float = Form(1.0),
):
    request_id  = uuid.uuid4().hex[:8]
    request_dir = Path("temp") / request_id
    request_dir.mkdir(parents=True, exist_ok=True)

    try:
        media_path = request_dir / _media_filename(media)
        _save_upload(media, media_path)

        frames = _get_frames_from_media(str(media_path), frame_interval, request_dir)

        if not frames:
            return {"matches": [], "total_frames_analyzed": 0, "search_mode": "ocr"}

        frame_paths = [fp for fp, _ in frames]
        ocr_matches = model.ocr_search(frame_paths, query_text)

        results = []
        for match in ocr_matches:
            idx = match["frame_idx"]
            frame_path, timestamp = frames[idx]
            results.append({
                "timestamp":         round(timestamp, 1),
                "similarity":        round(match["confidence"], 4),
                "detected_text":     match["detected_text"],
                "all_text_in_frame": match["all_text_in_frame"],
                "thumbnail":         frame_to_base64(frame_path),
            })

        logger.info(f"OCR search: {len(results)} matches from {len(frames)} frames")
        return {
            "matches":               results,
            "total_frames_analyzed": len(frames),
            "search_mode":           "ocr",
        }

    finally:
        shutil.rmtree(request_dir, ignore_errors=True)


@app.post("/extract/text")
async def extract_text(
    media: UploadFile = File(...),
    frame_interval: float = Form(1.0),
):
    request_id  = uuid.uuid4().hex[:8]
    request_dir = Path("temp") / request_id
    request_dir.mkdir(parents=True, exist_ok=True)

    try:
        media_path = request_dir / _media_filename(media)
        _save_upload(media, media_path)

        frames = _get_frames_from_media(str(media_path), frame_interval, request_dir)

        if not frames:
            return {"full_text": "", "lines": [], "frames_with_text": 0, "total_frames_analyzed": 0}

        frame_paths = [fp for fp, _ in frames]
        result      = model.extract_all_text(frame_paths)

        logger.info(
            f"Text extraction: {result['frames_with_text']} frames with text, "
            f"{len(result['lines'])} unique lines"
        )
        return {
            "full_text":             result["full_text"],
            "lines":                 result["lines"],
            "frames_with_text":      result["frames_with_text"],
            "total_frames_analyzed": len(frames),
        }

    finally:
        shutil.rmtree(request_dir, ignore_errors=True)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "models": {
            "clip":    "clip-vit-large-patch14",
            "owlv2":   "owlv2-base-patch16-ensemble",
            "easyocr": "english",
        },
        "device": model.device,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
