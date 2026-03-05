import ffmpeg
import numpy as np
from pathlib import Path
from typing import List, Tuple
import uuid
import base64

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".bmp", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv", ".wmv"}


def is_image_file(path: str) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def is_video_file(path: str) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def extract_frames(
    video_path: str,
    interval_seconds: float = 2.0,
    max_frames: int = 500,
    output_dir: str | None = None,
) -> List[Tuple[str, float]]:
    if output_dir is None:
        output_dir = str(Path("temp") / uuid.uuid4().hex[:8])
    temp_dir = Path(output_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    probe = ffmpeg.probe(video_path)
    video_stream = next(
        (s for s in probe["streams"] if s["codec_type"] == "video"), None
    )
    if video_stream is None:
        raise ValueError("No video stream found in file")

    duration   = float(video_stream["duration"])
    timestamps = np.arange(0, duration, interval_seconds)
    timestamps = timestamps[:max_frames]

    results: List[Tuple[str, float]] = []
    for i, ts in enumerate(timestamps):
        frame_path = temp_dir / f"frame_{i:04d}.jpg"
        try:
            (
                ffmpeg
                .input(video_path, ss=ts)
                .output(str(frame_path), vframes=1, format="image2", vcodec="mjpeg")
                .overwrite_output()
                .run(quiet=True)
            )
        except ffmpeg.Error:
            continue
        if frame_path.exists() and frame_path.stat().st_size > 0:
            results.append((str(frame_path), float(ts)))

    return results


def frame_to_base64(frame_path: str) -> str:
    with open(frame_path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/jpeg;base64,{data}"
