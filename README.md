# FindIt

**FindIt** is a local-first media search tool. Upload a video or image and search through it using natural language, find visible text, match visual content, or extract all text — all running entirely on your machine with no cloud, no API keys, and no data leaving your device.

---

## What It Does

| Mode | What you can do |
|---|---|
| **Describe what you see** | Type "tiger" or "person in yellow shirt" and FindIt finds the frames where that appears |
| **Find text in media** | Search for a specific word or phrase visible in the video/image |
| **Extract all text** | Dump every readable word from the entire video as one clean text block |
| **Image match** | Upload a reference image and find visually similar frames |

---

## How to Run

### Option 1 — Install & run (recommended)

```bash
git clone https://github.com/yashtamhane/FindIt
cd FindIt
pip install -e .
findit
```

Then open the URL printed in the terminal (default: `http://localhost:8501`) in your browser. That's it — one command starts everything.

> First run downloads ~2.6 GB of model weights (CLIP, OWLv2, EasyOCR). They are cached locally; subsequent starts take ~30–60 seconds.

### Option 2 — Docker (no Python setup required)

```bash
git clone https://github.com/yashtamhane/FindIt
cd FindIt
docker compose up --build
```

Open the URL printed in the terminal (default: `http://localhost:8501`). The `temp/` folder is volume-mounted so uploaded files persist.

---

## Under the Hood

FindIt uses three models, each specialised for one task:

### CLIP ViT-L/14 — Visual search
- Converts both the query image and video frames into 768-dimensional embeddings
- Finds frames whose embedding is closest to the query (cosine similarity)
- **Strength**: robust to lighting, angle, and scale changes
- **Weakness**: struggles with very abstract or text-heavy queries

### OWLv2 (google/owlv2-base-patch16-ensemble) — Text-to-object search
Zero-shot object detector. You type a description, it scans each frame for matching objects.

Two-stage pipeline:
1. **OWLv2** detects the base object (`"person"` from `"person in yellow shirt"`) and returns bounding boxes
2. **CLIP** verifies each cropped detection against the full description — confirming the attribute (`"yellow shirt"`) is actually present before calling it a match

- **Strength**: finds objects that weren't in the training data, understands compound descriptions
- **Weakness**: can struggle with very similar-looking objects or unusual angles

### EasyOCR — Text extraction and search
Reads visible text from frames. Uses:
- CLAHE contrast enhancement + sharpening on every frame
- Multi-rotation cascade (0°, 180°, 90°/270°) for upside-down or sideways text
- Cross-frame deduplication to merge the same text read from multiple frames
- Word healing and spell correction for common OCR character confusions

- **Strength**: handles real-world conditions — low contrast, skewed text, compressed video
- **Weakness**: stylised fonts, motion blur, and overlapping text reduce accuracy

---

## Accuracy Expectations

These are realistic estimates based on testing. Accuracy varies significantly with media quality.

### Visual search (CLIP)
| Condition | Expected accuracy |
|---|---|
| Clear, well-lit, single subject | ~90% |
| Crowded scenes, small objects | ~65–75% |
| Very abstract queries | ~50% |

### Object / text-to-image search (OWLv2 + CLIP)
| Condition | Expected accuracy |
|---|---|
| Common objects, clear framing | ~85% |
| Attribute queries ("red car", "woman in hat") | ~70–80% |
| Unusual objects or extreme angles | ~50–60% |

### Text extraction (EasyOCR)
| Condition | Expected accuracy |
|---|---|
| Clear printed text, still image | ~90–95% |
| Compressed video, moving camera | ~60–75% |
| Stylised / handwritten / small text | ~40–60% |
| Upside-down or sideways text | ~55–70% |

> **Note on OCR errors**: EasyOCR occasionally misreads characters in ways that produce valid English words (e.g. `choices` → `chop es`). This is a character-level limitation of the OCR engine and cannot be corrected by post-processing alone. Upgrading to PaddleOCR would improve this significantly and is planned for v2.

---

## Supported Formats

| Type | Formats |
|---|---|
| Video | `.mp4`, `.mov`, `.avi`, `.mkv`, `.webm` |
| Image | `.jpg`, `.jpeg`, `.png`, `.gif`, `.webp`, `.heic` |

**Size limits**: images up to 50 MB, videos up to 500 MB.

---

## Requirements

- Python 3.10+
- ffmpeg (for video frame extraction)
- ~4 GB disk space for model weights
- GPU optional but recommended for faster inference (MPS on Apple Silicon is supported)

---

## Roadmap

- [ ] PaddleOCR integration for better text extraction accuracy
- [ ] Batch processing (multiple files at once)
- [ ] Export results (timestamps, cropped frames)
- [ ] Better attribute understanding for object search
- [ ] Support for audio transcription (speech-to-text search)

---

## Version

**v1.0** — Initial release. Core search modes working. Accuracy improvements and new features planned.
