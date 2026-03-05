# FindIt - Development Guide

## Vision

FindIt is a local-first media search tool. You upload a photo or video, then search
through it using **text**, a **sample image**, or a **sample video clip**.

**Use cases:**
- "Was my dog seen in my neighbor's CCTV footage?" (upload CCTV video, search with dog photo)
- "Was this topic covered in the lecture?" (upload lecture video, search with text)
- "Does this video contain the text 'Free donuts'?" (OCR-based text detection in frames)
- "Find all frames with a red car" (text-based visual search)

---

## Search Modes

### 1. Visual Search (image-to-image / image-to-video)
Upload a reference photo, find visually similar moments in the uploaded media.
**How it works:** Both the query image and every extracted frame are converted to
512-dimensional vectors (embeddings) using CLIP. Similar images produce vectors that
are close together. We compute cosine similarity and only return frames above a
meaningful threshold -- if nothing matches, we say so.

### 2. Text-to-Visual Search
Type a description like "cat", "red bottle", "person running".
**How it works:** CLIP maps text AND images into the same vector space. So the text
"a cat sitting on a couch" and a photo of that scene produce nearby vectors. We
embed the text query and compare it against every frame.

### 3. OCR Text Detection
Search for specific text that appears *within* the video frames (signs, captions,
whiteboards, subtitles).
**How it works:** We run OCR (EasyOCR) on extracted frames to detect text content,
then do substring/fuzzy matching against the user's query.

---

## How Embeddings & Recognition Work

Think of it like coordinates on a map:
- A photo of a cat might map to point (0.12, -0.34, 0.56, ...) in 512-dimensional space
- A photo of a different cat maps to a nearby point (0.11, -0.33, 0.57, ...)
- A photo of an elephant maps to a far-away point (0.87, 0.22, -0.41, ...)
- The text "cat" also maps to a point near the cat photos

**Phone face recognition** works the same way but with a specialized face model
(not general-purpose like CLIP). It uses ~128 dimensions and is trained specifically
on faces, so it can distinguish between very similar faces. The phone stores your
face embedding and checks: "is the new face within distance X of the stored one?"

**Our approach with CLIP ViT-L/14:**
- CLIP is general-purpose (faces, objects, scenes, text)
- Less precise than specialized models but far more versatile
- We use ViT-L/14 (~1.7GB), not the smaller ViT-B/32 (~600MB), because the larger
  model has significantly better discrimination between matches and non-matches
- Raw cosine similarity scores from CLIP are in the 0.15-0.40 range (NOT 0-1)
- We use **adaptive thresholding** (mean + 1.5*stddev) to automatically determine
  what counts as a match: only frames that score statistically significantly higher
  than the average frame are returned
- We also use **prompt engineering** for text search: "tiger" becomes an average of
  embeddings for "tiger", "a photo of tiger", "a photo showing tiger"

**Key principle:** Only return results that actually match. If nothing stands out
statistically from the noise, return empty results.

---

## Architecture

```
                         ┌─────────────────────┐
                         │   Streamlit UI       │
                         │   (app.py)           │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │   FastAPI Backend    │
                         │   (backend.py)       │
                         └──────────┬───────────┘
                                    │
                    ┌───────────────┼───────────────┐
                    ▼               ▼               ▼
             ┌────────────┐ ┌────────────┐ ┌────────────┐
             │ Visual     │ │ Text-to-   │ │ OCR Text   │
             │ Search     │ │ Visual     │ │ Detection  │
             │            │ │ Search     │ │            │
             │ CLIP img   │ │ CLIP text  │ │ EasyOCR    │
             │ embeddings │ │ embeddings │ │ + matching │
             └────────────┘ └────────────┘ └────────────┘
                    │               │               │
                    ▼               ▼               ▼
             ┌─────────────────────────────────────────┐
             │  utils.py: Frame extraction (ffmpeg)    │
             └─────────────────────────────────────────┘
```

---

## Project Structure

```
FindIt/
├── app.py              # Streamlit UI
├── backend.py          # FastAPI endpoints
├── models.py           # CLIP embeddings (image + text) + similarity logic
├── ocr.py              # EasyOCR text detection in frames
├── utils.py            # Video frame extraction
├── requirements.txt    # Python dependencies
├── Dockerfile          # Container build
├── docker-compose.yml  # One-click deployment
├── .gitignore          # Standard ignores
├── GUIDE.md            # This file
└── temp/               # Temporary frames (auto-created, auto-cleaned)
```

---

## Requirements

### Hardware
- Any modern machine (8GB+ RAM recommended)
- Apple Silicon Macs use MPS (GPU) automatically
- NVIDIA GPU optional but speeds up embeddings
- ~3GB disk for models + temp files

### Software
- Python 3.12+ (installed via Homebrew)
- ffmpeg (installed via Homebrew)
- pip dependencies (see requirements.txt)

---

## Setup

```bash
# Already done:
# brew install python@3.12 ffmpeg
# python3.12 -m venv venv

source venv/bin/activate
pip install -r requirements.txt
```

---

## Running Locally

```bash
# Terminal 1: Backend API
source venv/bin/activate
uvicorn backend:app --reload --port 8000

# Terminal 2: Frontend UI
source venv/bin/activate
streamlit run app.py --server.port 8501
```

Open http://localhost:8501

---

## API Endpoints

### POST /search/visual
Image-to-image search.
```
Body (multipart/form-data):
  - query_image: jpg/png/jpeg/heic
  - video: mp4/mov/avi (the target media)
  - threshold: float (optional, default 0.65)
  - frame_interval: float (optional, default 2.0)

Response:
  {
    "matches": [
      {
        "timestamp": 42.0,
        "similarity": 0.78,
        "frame_path": "temp/abc123/frame_0021.jpg"
      }
    ],
    "total_frames_analyzed": 150,
    "search_mode": "visual"
  }
```

### POST /search/text
Text-to-visual search.
```
Body (JSON or form):
  - query_text: "red car" or "person holding umbrella"
  - video: mp4/mov/avi
  - threshold: float (optional, default 0.55)
  - frame_interval: float (optional, default 2.0)

Response: same structure as /search/visual with search_mode: "text"
```

### POST /search/ocr
Find text visible in video frames.
```
Body (JSON or form):
  - query_text: "Free donuts" (text to find in frames)
  - video: mp4/mov/avi
  - frame_interval: float (optional, default 1.0)

Response:
  {
    "matches": [
      {
        "timestamp": 15.0,
        "detected_text": "Free Donuts Today!",
        "confidence": 0.92,
        "frame_path": "temp/abc123/frame_0007.jpg"
      }
    ],
    "total_frames_analyzed": 60,
    "search_mode": "ocr"
  }
```

---

## Build Phases

### Phase 1: Core Visual Search (current)
- [x] Project setup, venv, dependencies
- [ ] Fix CLIP embedding extraction (transformers 5.x compatibility)
- [ ] Proper similarity thresholding (no matches = empty results)
- [ ] Return frame thumbnails as base64 so UI can display them
- [ ] Clean Streamlit UI with image upload + visual search

### Phase 2: Text-to-Visual Search
- [ ] Add CLIP text encoding to models.py
- [ ] POST /search/text endpoint
- [ ] UI: text input field + search button
- [ ] Test with descriptive queries ("cat", "person at desk", etc.)

### Phase 3: OCR Text Detection
- [ ] Add EasyOCR integration (ocr.py)
- [ ] POST /search/ocr endpoint
- [ ] UI: toggle between "describe what you see" vs "find text in video"
- [ ] Fuzzy matching for OCR results (handles imperfect OCR)

### Phase 4: Polish & Deploy
- [ ] Progress bar during search
- [ ] Video-to-video search (upload clip, find similar moments)
- [ ] Clickable timestamps that jump to that point in the video
- [ ] Docker deployment
- [ ] Better UI/UX

---

## Design Principles

1. **No false positives.** If nothing matches, say "no matches found." Never pad results.
2. **Local-first.** Everything runs on the user's machine. No cloud APIs needed.
3. **Explain confidence.** Show similarity scores so users understand why something matched.
4. **Fast feedback.** Show progress during long searches. Extract frames in parallel where possible.
