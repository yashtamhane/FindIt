import re
import torch
from transformers import CLIPProcessor, CLIPModel, CLIPTokenizerFast, pipeline
from PIL import Image
import cv2
import numpy as np
from difflib import SequenceMatcher
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

DEFAULT_CLIP_MODEL = "openai/clip-vit-large-patch14"
DEFAULT_OWL_MODEL  = "google/owlv2-base-patch16-ensemble"

_STOP_WORDS = {
    "a", "an", "the", "in", "on", "at", "with", "wearing", "holding",
    "near", "next", "to", "by", "of", "and", "or", "that", "is", "are",
    "has", "have", "very", "big", "small", "large", "tiny", "tall", "short",
}

_ATTRIBUTE_WORDS = {
    "red", "blue", "green", "yellow", "white", "black", "orange", "purple",
    "pink", "brown", "grey", "gray", "dark", "light", "bright", "striped",
    "spotted", "old", "young", "new",
}


class FindItModel:
    def __init__(
        self,
        clip_model: str = DEFAULT_CLIP_MODEL,
        owl_model: str = DEFAULT_OWL_MODEL,
    ):
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        logger.info(f"Loading CLIP ({clip_model}) on {self.device}...")
        self.clip = CLIPModel.from_pretrained(clip_model).to(self.device)
        self.clip_processor = CLIPProcessor.from_pretrained(clip_model)
        self.clip_tokenizer = CLIPTokenizerFast.from_pretrained(clip_model)
        self.clip.eval()
        self.embed_dim = self.clip.config.projection_dim

        logger.info(f"Loading OWLv2 ({owl_model})...")
        self.owl_detector = pipeline(
            "zero-shot-object-detection",
            model=owl_model,
            device=self.device,
        )

        import easyocr
        logger.info("Loading EasyOCR...")
        self.ocr_reader = easyocr.Reader(["en"], gpu=self.device != "cpu")

        try:
            from spellchecker import SpellChecker
            self.spell = SpellChecker()
        except ImportError:
            self.spell = None

        logger.info("All models ready.")

    # ═══════════════════════════════════════════════════════════════════
    # HELPERS
    # ═══════════════════════════════════════════════════════════════════

    @staticmethod
    def _extract_base_object(query: str) -> str:
        words = query.lower().strip().split()
        for word in words:
            if word not in _STOP_WORDS and word not in _ATTRIBUTE_WORDS:
                return word
        return words[-1] if words else query

    @staticmethod
    def _query_needs_verification(query: str) -> bool:
        words = query.strip().split()
        if len(words) <= 1:
            return False
        lower_words = [w.lower() for w in words]
        return (
            any(w in _ATTRIBUTE_WORDS for w in lower_words)
            or any(w in _STOP_WORDS for w in lower_words)
            or len(words) > 2
        )

    def _clip_text_image_similarity(
        self, images: list[Image.Image], texts: list[str]
    ) -> np.ndarray:
        inputs = self.clip_processor(
            text=texts, images=images, return_tensors="pt", padding=True
        ).to(self.device)
        with torch.no_grad():
            outputs = self.clip(**inputs)
            logits = outputs.logits_per_image / 100.0
        return logits.cpu().numpy()

    def _clip_verify_crops(
        self,
        crops: list[Image.Image],
        full_query: str,
        base_object: str,
    ) -> list[float]:
        if not crops:
            return []
        texts = [full_query, base_object]
        batch_size = 16
        all_scores = []
        for start in range(0, len(crops), batch_size):
            batch = crops[start:start + batch_size]
            sim_matrix = self._clip_text_image_similarity(batch, texts)
            for row in sim_matrix:
                all_scores.append(float(row[0] - row[1]))
        return all_scores

    # ═══════════════════════════════════════════════════════════════════
    # TEXT SEARCH — OWLv2 + CLIP two-stage pipeline
    # ═══════════════════════════════════════════════════════════════════

    def text_search(
        self,
        image_paths: List[str],
        query_text: str,
        confidence_threshold: float = 0.15,
        top_k: int = 20,
    ) -> List[Tuple[float, int]]:
        query_clean = query_text.strip()
        base_object = self._extract_base_object(query_clean)
        needs_verification = self._query_needs_verification(query_clean)

        logger.info(
            f"[text] '{query_clean}' | base='{base_object}' "
            f"verify={needs_verification} | {len(image_paths)} frames"
        )

        owl_labels_to_try = [query_clean]
        if needs_verification and base_object.lower() != query_clean.lower():
            owl_labels_to_try.append(base_object)

        loaded_frames: list[tuple[int, Image.Image]] = []
        for i, path in enumerate(image_paths):
            try:
                image = Image.open(path).convert("RGB")
                loaded_frames.append((i, image))
            except Exception as e:
                logger.warning(f"Failed to open frame {i}: {e}")

        frame_detections: list[tuple[int, list[dict], Image.Image]] = []
        owl_label_used = owl_labels_to_try[0]

        for owl_label in owl_labels_to_try:
            frame_detections = []
            for i, image in loaded_frames:
                try:
                    detections = self.owl_detector(
                        image,
                        candidate_labels=[owl_label],
                        threshold=confidence_threshold,
                    )
                    if detections:
                        frame_detections.append((i, detections, image))
                except Exception as e:
                    logger.warning(f"OWLv2 failed on frame {i}: {e}")
            if frame_detections:
                owl_label_used = owl_label
                break
            logger.info(f"[text] No '{owl_label}' detections, trying fallback...")

        if not frame_detections:
            logger.info(f"[text] No detections for: {owl_labels_to_try}")
            return []

        logger.info(f"[text] Stage 1: {len(frame_detections)} frames with '{owl_label_used}'")

        if not needs_verification:
            matches = []
            for frame_idx, detections, _ in frame_detections:
                best_score = max(d["score"] for d in detections)
                matches.append((best_score, frame_idx))
            matches.sort(key=lambda x: x[0], reverse=True)
            return matches[:top_k]

        logger.info(f"[text] Stage 2: CLIP verification on crops...")

        all_crops: list[Image.Image] = []
        crop_metadata: list[tuple[int, float]] = []
        MIN_CROP_SIZE = 20

        for frame_idx, detections, image in frame_detections:
            w, h = image.size
            for det in detections:
                box = det["box"]
                x1 = max(0, int(box["xmin"]))
                y1 = max(0, int(box["ymin"]))
                x2 = min(w, int(box["xmax"]))
                y2 = min(h, int(box["ymax"]))
                crop_w, crop_h = x2 - x1, y2 - y1
                if crop_w < MIN_CROP_SIZE or crop_h < MIN_CROP_SIZE:
                    continue
                pad_x = int(crop_w * 0.1)
                pad_y = int(crop_h * 0.1)
                crop = image.crop((
                    max(0, x1 - pad_x), max(0, y1 - pad_y),
                    min(w, x2 + pad_x), min(h, y2 + pad_y),
                ))
                all_crops.append(crop)
                crop_metadata.append((frame_idx, det["score"]))

        if not all_crops:
            logger.info("[text] No valid crops to verify")
            return []

        logger.info(f"[text] Verifying {len(all_crops)} crops...")
        attribute_scores = self._clip_verify_crops(all_crops, query_clean, base_object)

        frame_best: dict[int, float] = {}
        for (frame_idx, owl_score), attr_score in zip(crop_metadata, attribute_scores):
            if attr_score > 0.0:
                combined = owl_score + attr_score
                if frame_idx not in frame_best or combined > frame_best[frame_idx]:
                    frame_best[frame_idx] = combined

        matches = [(score, idx) for idx, score in frame_best.items()]
        matches.sort(key=lambda x: x[0], reverse=True)

        logger.info(
            f"[text] {len(matches)}/{len(frame_detections)} frames passed CLIP verification"
        )
        return matches[:top_k]

    # ═══════════════════════════════════════════════════════════════════
    # OCR PREPROCESSING
    # ═══════════════════════════════════════════════════════════════════

    @staticmethod
    def _detect_skew_angle(img: np.ndarray) -> float:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        h, w = gray.shape[:2]
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel_w = max(w // 15, 20)
        kernel_h = max(3, min(h // 150, 7))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, kernel_h))
        dilated = cv2.dilate(binary, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0
        min_blob_area = (w * h) * 0.001
        angles = []
        for contour in contours:
            if cv2.contourArea(contour) < min_blob_area:
                continue
            rect = cv2.minAreaRect(contour)
            rect_w, rect_h = rect[1]
            angle = rect[2]
            # minAreaRect returns angle in [-90, 0); normalize based on rect orientation
            if rect_w < rect_h:
                angle = angle + 90
            if abs(angle) > 45:
                angle = angle - 90 if angle > 0 else angle + 90
            if abs(angle) < 30:
                angles.append(angle)
        return float(np.median(angles)) if angles else 0.0

    @staticmethod
    def _rotate_image(img: np.ndarray, angle: float) -> np.ndarray:
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        rot_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        cos_a = abs(rot_matrix[0, 0])
        sin_a = abs(rot_matrix[0, 1])
        new_w = int(h * sin_a + w * cos_a)
        new_h = int(h * cos_a + w * sin_a)
        rot_matrix[0, 2] += (new_w - w) / 2
        rot_matrix[1, 2] += (new_h - h) / 2
        return cv2.warpAffine(img, rot_matrix, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def _deskew_image(img: np.ndarray) -> np.ndarray:
        angle = FindItModel._detect_skew_angle(img)
        if abs(angle) < 0.2:
            return img
        logger.info(f"[ocr] Skew detected: {angle:.1f}°, correcting...")
        return FindItModel._rotate_image(img, angle)

    @staticmethod
    def _enhance_for_ocr(img: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
        return cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)

    @staticmethod
    def _load_image_cv2(image_path: str) -> np.ndarray:
        img = cv2.imread(image_path)
        if img is not None:
            return img
        try:
            pil_img = Image.open(image_path).convert("RGB")
            img = np.array(pil_img)
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        except Exception:
            raise ValueError(f"Could not read image: {image_path}")

    @staticmethod
    def _group_into_lines(ocr_results: list) -> list[list[tuple]]:
        if not ocr_results:
            return []
        items = []
        for bbox, text, confidence in ocr_results:
            ys = [pt[1] for pt in bbox]
            xs = [pt[0] for pt in bbox]
            center_y = sum(ys) / len(ys)
            left_x = min(xs)
            height = max(ys) - min(ys)
            items.append((center_y, left_x, height, (bbox, text, confidence)))
        if not items:
            return []
        items.sort(key=lambda x: x[0])
        heights = [it[2] for it in items]
        median_height = float(np.median(heights)) if heights else 20
        threshold = max(median_height * 0.35, 5)
        lines: list[list] = [[items[0]]]
        for item in items[1:]:
            line_mean_y = np.mean([it[0] for it in lines[-1]])
            if abs(item[0] - line_mean_y) < threshold:
                lines[-1].append(item)
            else:
                lines.append([item])
        result_lines = []
        for line in lines:
            line.sort(key=lambda x: x[1])
            result_lines.append([(bbox, text, conf) for _, _, _, (bbox, text, conf) in line])
        return result_lines

    @staticmethod
    def _sort_by_reading_order(ocr_results: list) -> list:
        lines = FindItModel._group_into_lines(ocr_results)
        flat = []
        for line in lines:
            flat.extend(line)
        return flat

    OCR_CONFIDENCE_THRESHOLD = 0.3
    OCR_EXTRACT_THRESHOLD    = 0.2

    @staticmethod
    def _filter_ocr(raw_results: list, threshold: float) -> list[tuple]:
        return [
            (bbox, text.strip(), conf)
            for bbox, text, conf in raw_results
            if conf >= threshold and len(text.strip()) > 0
        ]

    @staticmethod
    def _avg_confidence(results: list[tuple]) -> float:
        if not results:
            return 0.0
        return sum(conf for _, _, conf in results) / len(results)

    def _run_ocr_double_pass(self, image_path: str) -> list[tuple]:
        raw_img = self._load_image_cv2(image_path)
        raw_results = self.ocr_reader.readtext(raw_img)
        raw_filtered = self._filter_ocr(raw_results, self.OCR_CONFIDENCE_THRESHOLD)
        try:
            preprocessed = self._deskew_image(raw_img)
            preprocessed = self._enhance_for_ocr(preprocessed)
            pre_results = self.ocr_reader.readtext(preprocessed)
            pre_filtered = self._filter_ocr(pre_results, self.OCR_CONFIDENCE_THRESHOLD)
        except Exception as e:
            logger.warning(f"Preprocessing failed: {e}")
            return raw_filtered
        raw_conf = self._avg_confidence(raw_filtered)
        pre_conf = self._avg_confidence(pre_filtered)
        if pre_conf >= raw_conf and len(pre_filtered) >= len(raw_filtered) * 0.7:
            return pre_filtered
        return raw_filtered

    def _run_ocr(self, image_path: str) -> list[tuple]:
        filtered = self._run_ocr_double_pass(image_path)
        return self._sort_by_reading_order(filtered)

    def _run_ocr_lines(self, image_path: str) -> list[list[tuple]]:
        filtered = self._run_ocr_double_pass(image_path)
        return self._group_into_lines(filtered)

    # ═══════════════════════════════════════════════════════════════════
    # OCR SEARCH
    # ═══════════════════════════════════════════════════════════════════

    FUZZY_MATCH_THRESHOLD = 0.75

    @staticmethod
    def _fuzzy_contains(query: str, text: str, threshold: float) -> float:
        query_lower = query.lower()
        text_lower  = text.lower()
        if query_lower in text_lower:
            return 1.0
        if len(query_lower) <= 2:
            ratio = SequenceMatcher(None, query_lower, text_lower).ratio()
            return ratio if ratio >= threshold else 0.0
        q_len = len(query_lower)
        best_ratio = 0.0
        for start in range(max(1, len(text_lower) - q_len + 1)):
            window = text_lower[start:start + q_len]
            ratio  = SequenceMatcher(None, query_lower, window).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
        return best_ratio if best_ratio >= threshold else 0.0

    def ocr_search(
        self,
        image_paths: List[str],
        query_text: str,
        top_k: int = 20,
    ) -> List[dict]:
        query_lower = query_text.lower().strip()
        matches: list[dict] = []

        for i, path in enumerate(image_paths):
            try:
                lines = self._run_ocr_lines(path)
            except Exception as e:
                logger.warning(f"OCR failed on frame {i}: {e}")
                continue

            if not lines:
                continue

            all_detected = [text for line in lines for _, text, _ in line]
            matching_texts = []
            best_confidence = 0.0
            found = False

            for line in lines:
                for _, text, confidence in line:
                    sim = self._fuzzy_contains(query_lower, text, self.FUZZY_MATCH_THRESHOLD)
                    if sim > 0:
                        label = text if sim == 1.0 else f"{text} (~{sim:.0%})"
                        matching_texts.append(label)
                        best_confidence = max(best_confidence, confidence * sim)
                        found = True

            if not found and len(query_lower.split()) > 1:
                for line in lines:
                    line_text = " ".join(text for _, text, _ in line)
                    line_conf = np.mean([conf for _, _, conf in line])
                    sim = self._fuzzy_contains(query_lower, line_text, self.FUZZY_MATCH_THRESHOLD)
                    if sim > 0:
                        label = line_text if sim == 1.0 else f"{line_text} (~{sim:.0%})"
                        matching_texts.append(label)
                        best_confidence = max(best_confidence, float(line_conf * sim))
                        found = True

            if matching_texts:
                matches.append({
                    "frame_idx": i,
                    "detected_text": "; ".join(matching_texts),
                    "confidence": best_confidence,
                    "all_text_in_frame": "; ".join(all_detected),
                })

        matches.sort(key=lambda x: x["confidence"], reverse=True)
        logger.info(f"[ocr] '{query_text}': {len(matches)}/{len(image_paths)} frames matched")
        return matches[:top_k]

    # ═══════════════════════════════════════════════════════════════════
    # TEXT EXTRACTION — rotation-aware, cross-frame dedup, word healing
    # ═══════════════════════════════════════════════════════════════════

    def _ocr_single(self, img: np.ndarray, threshold: float) -> list[tuple]:
        try:
            raw = self.ocr_reader.readtext(
                img,
                width_ths=0.8,
                paragraph=False,
                contrast_ths=0.1,
                adjust_contrast=0.5,
            )
        except Exception:
            try:
                raw = self.ocr_reader.readtext(img)
            except Exception:
                return []
        return self._filter_ocr(raw, threshold)

    def _ocr_rotated(self, img: np.ndarray, angle: int, threshold: float) -> list[tuple]:
        if angle == 90:
            rot = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        elif angle == 180:
            rot = cv2.rotate(img, cv2.ROTATE_180)
        elif angle == 270:
            rot = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            rot = img
        return self._ocr_single(rot, threshold)

    def _run_ocr_for_extraction(self, image_path: str) -> list[list[tuple]]:
        thr = self.OCR_EXTRACT_THRESHOLD
        raw_img = self._load_image_cv2(image_path)

        def avg_conf(rs: list) -> float:
            return sum(c for _, _, c in rs) / len(rs) if rs else 0.0

        r_raw = self._ocr_single(raw_img, thr)
        r_enh: list = []
        try:
            pre   = self._enhance_for_ocr(raw_img)
            r_enh = self._ocr_single(pre, thr)
        except Exception as e:
            logger.warning(f"[ocr] Enhancement failed: {e}")

        if len(r_enh) > len(r_raw) or (
            len(r_enh) == len(r_raw) and avg_conf(r_enh) >= avg_conf(r_raw)
        ):
            results = r_enh
        else:
            results = r_raw

        if results:
            return self._group_into_lines(results)

        results = self._ocr_rotated(raw_img, 180, thr)
        if not results:
            try:
                pre     = self._enhance_for_ocr(raw_img)
                results = self._ocr_single(cv2.rotate(pre, cv2.ROTATE_180), thr)
            except Exception:
                pass
        if results:
            return self._group_into_lines(results)

        r90  = self._ocr_rotated(raw_img, 90,  thr)
        r270 = self._ocr_rotated(raw_img, 270, thr)
        results = r90 if len(r90) >= len(r270) else r270
        if results:
            return self._group_into_lines(results)

        try:
            raw     = self.ocr_reader.readtext(raw_img)
            results = self._filter_ocr(raw, 0.1)
            if results:
                return self._group_into_lines(results)
        except Exception as e:
            logger.warning(f"[ocr] Last-resort pass failed: {e}")

        return []

    @staticmethod
    def _is_noise(text: str) -> bool:
        t = text.strip()
        if len(t) <= 1:
            return True
        if sum(1 for c in t if c.isalpha()) < 2:
            return True
        if any(ord(c) > 127 for c in t):
            return True
        words = t.split()
        for word in words:
            if re.search(r'\d', word) and re.search(r'[a-zA-Z]', word):
                return True
        if any(re.fullmatch(r'\d', w) for w in words):
            return True
        if len(words) == 1 and t.isupper() and len(t) <= 8 and re.search(r'(.)\1', t):
            return True
        return False

    @staticmethod
    def _same_line(norm_a: str, norm_b: str) -> bool:
        if not norm_a or not norm_b:
            return False
        shorter, longer = (norm_a, norm_b) if len(norm_a) <= len(norm_b) else (norm_b, norm_a)
        if shorter in longer:
            return True
        return SequenceMatcher(None, norm_a, norm_b).ratio() >= 0.72

    @staticmethod
    def _word_subset(text_a: str, text_b: str) -> bool:
        def word_set(t: str) -> set[str]:
            return {re.sub(r'[^a-z]', '', w) for w in t.lower().split() if len(w) > 1}
        ws_a = word_set(text_a)
        ws_b = word_set(text_b)
        if not ws_a or not ws_b:
            return False
        shorter_ws = ws_a if len(ws_a) <= len(ws_b) else ws_b
        longer_ws  = ws_b if len(ws_a) <= len(ws_b) else ws_a
        return len(shorter_ws) >= 2 and shorter_ws.issubset(longer_ws)

    @staticmethod
    def _merge_across_frames(
        frame_line_groups: list[list[tuple[str, float]]]
    ) -> list[str]:
        canonical: list[tuple[str, float]] = []
        for frame_lines in frame_line_groups:
            for text, conf in frame_lines:
                if FindItModel._is_noise(text):
                    continue
                norm = re.sub(r'\s+', '', text.lower())
                best_idx = -1
                for i, (c_text, _) in enumerate(canonical):
                    c_norm = re.sub(r'\s+', '', c_text.lower())
                    if (FindItModel._same_line(norm, c_norm)
                            or FindItModel._word_subset(text, c_text)):
                        best_idx = i
                        break
                if best_idx >= 0:
                    c_text, c_conf = canonical[best_idx]
                    if len(text) > len(c_text) or (len(text) == len(c_text) and conf > c_conf):
                        canonical[best_idx] = (text, conf)
                else:
                    canonical.append((text, conf))
        return [text for text, _ in canonical]

    def _heal_and_correct(self, line: str) -> str:
        line = re.sub(r'[^\x00-\x7F]+', ' ', line)
        line = re.sub(r'\s+', ' ', line).strip()
        if not line:
            return ''

        def fix_char_subs(word: str) -> str:
            if not re.search(r'[A-Za-z]', word):
                return word
            w = re.sub(r'(?<=[A-Za-z])0(?=[A-Za-z])', 'o', word)
            w = re.sub(r'^0(?=[A-Za-z]{2})', 'o', w)
            w = w.replace('|', 'I')
            return w

        words = line.split()
        if not words:
            return line

        words = [fix_char_subs(w) for w in words]

        if self.spell:
            healed = []
            i = 0
            while i < len(words):
                w       = words[i]
                w_alpha = re.sub(r'[^a-z]', '', w.lower())
                if (i + 1 < len(words)
                        and w_alpha
                        and len(w_alpha) <= 6
                        and not self.spell.known([w_alpha])):
                    merged  = w + words[i + 1]
                    m_alpha = re.sub(r'[^a-z]', '', merged.lower())
                    if m_alpha and self.spell.known([m_alpha]):
                        healed.append(merged)
                        i += 2
                        continue
                healed.append(w)
                i += 1
            words = healed

        if self.spell:
            corrected = []
            for word in words:
                w_alpha = re.sub(r'[^a-z]', '', word.lower())
                if (not w_alpha
                        or len(w_alpha) <= 2
                        or self.spell.known([w_alpha])
                        or re.search(r'\d', word)):
                    corrected.append(word)
                    continue
                fix = self.spell.correction(w_alpha)
                if fix and fix != w_alpha and len(fix) >= len(w_alpha) - 1:
                    if word[0].isupper():
                        fix = fix.capitalize()
                    corrected.append(fix)
                else:
                    corrected.append(word)
            words = corrected

        return ' '.join(words)

    def extract_all_text(self, image_paths: List[str]) -> dict:
        frame_line_groups: list[list[tuple[str, float]]] = []
        frames_with_text = 0

        for i, path in enumerate(image_paths):
            try:
                lines = self._run_ocr_for_extraction(path)
            except Exception as e:
                logger.warning(f"OCR failed on frame {i}: {e}")
                continue

            if not lines:
                continue

            frame_lines: list[tuple[str, float]] = []
            for line in lines:
                text = " ".join(t for _, t, _ in line).strip()
                conf = float(np.mean([c for _, _, c in line])) if line else 0.0
                if text:
                    frame_lines.append((text, conf))

            if frame_lines:
                frames_with_text += 1
                frame_line_groups.append(frame_lines)

        unique_lines = self._merge_across_frames(frame_line_groups)
        corrected    = [self._heal_and_correct(ln) for ln in unique_lines]
        corrected    = [ln for ln in corrected if ln.strip()]
        full_text    = "\n".join(corrected)

        logger.info(f"[extract] {len(corrected)} lines from {frames_with_text} frames")
        return {
            "full_text": full_text,
            "lines": corrected,
            "frames_with_text": frames_with_text,
        }

    # ═══════════════════════════════════════════════════════════════════
    # IMAGE SEARCH — CLIP visual similarity
    # ═══════════════════════════════════════════════════════════════════

    def _get_image_embedding_tensor(self, images: list[Image.Image]) -> torch.Tensor:
        inputs = self.clip_processor(
            images=images, return_tensors="pt", padding=True
        ).to(self.device)
        with torch.no_grad():
            vision_outputs = self.clip.vision_model(
                **{k: v for k, v in inputs.items() if k.startswith("pixel")}
            )
            image_embeds = self.clip.visual_projection(vision_outputs.pooler_output)
            image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
        return image_embeds

    def _embed_images_batched(
        self, images: list[Image.Image], batch_size: int = 16
    ) -> list[np.ndarray]:
        all_embeddings: list[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            batch  = images[start:start + batch_size]
            embeds = self._get_image_embedding_tensor(batch)
            all_embeddings.extend(embeds.cpu().numpy())
        return all_embeddings

    def get_image_embedding(self, image_path: str) -> np.ndarray:
        image  = Image.open(image_path).convert("RGB")
        embeds = self._get_image_embedding_tensor([image])
        return embeds[0].cpu().numpy()

    def get_batch_image_embeddings(self, image_paths: List[str]) -> List[np.ndarray]:
        images     = []
        valid_mask = []
        for path in image_paths:
            try:
                img = Image.open(path).convert("RGB")
                images.append(img)
                valid_mask.append(True)
            except Exception:
                valid_mask.append(False)

        if not images:
            return [np.zeros(self.embed_dim) for _ in image_paths]

        all_valid_embeddings = self._embed_images_batched(images)
        result    = []
        valid_idx = 0
        for is_valid in valid_mask:
            if is_valid:
                result.append(all_valid_embeddings[valid_idx])
                valid_idx += 1
            else:
                result.append(np.zeros(self.embed_dim))
        return result

    def find_visual_matches(
        self,
        query_embedding: np.ndarray,
        frame_embeddings: List[np.ndarray],
        top_k: int = 20,
    ) -> List[Tuple[float, int]]:
        VISUAL_FLOOR = 0.55
        scores_with_idx = []
        for i, frame_emb in enumerate(frame_embeddings):
            if np.linalg.norm(frame_emb) == 0:
                continue
            sim = float(np.dot(query_embedding, frame_emb))
            scores_with_idx.append((sim, i))

        if not scores_with_idx:
            return []

        scores_with_idx.sort(reverse=True)
        best_score  = scores_with_idx[0][0]
        all_scores  = np.array([s for s, _ in scores_with_idx])
        mean_score  = float(np.mean(all_scores))
        std_score   = float(np.std(all_scores))
        z_threshold = mean_score + 1.5 * std_score if std_score > 0.001 else VISUAL_FLOOR
        effective_floor = max(VISUAL_FLOOR, z_threshold)

        logger.info(
            f"[visual] scores: {scores_with_idx[-1][0]:.4f}–{best_score:.4f} "
            f"floor={effective_floor:.4f}"
        )

        if best_score < effective_floor:
            return []

        above_floor = [(s, i) for s, i in scores_with_idx if s >= effective_floor]
        if len(above_floor) <= 1:
            return above_floor[:top_k]

        sorted_scores = [s for s, _ in above_floor]
        max_gap = 0.0
        gap_idx = 0
        for j in range(len(sorted_scores) - 1):
            gap = sorted_scores[j] - sorted_scores[j + 1]
            if gap > max_gap:
                max_gap = gap
                gap_idx = j

        score_range = sorted_scores[0] - sorted_scores[-1]
        if score_range > 0.01 and max_gap > score_range * 0.15:
            gap_threshold = sorted_scores[gap_idx + 1] + max_gap * 0.5
            matches = [(s, i) for s, i in above_floor if s >= gap_threshold]
        else:
            matches = above_floor

        return matches[:top_k]
