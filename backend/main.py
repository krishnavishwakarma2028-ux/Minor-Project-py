import base64
import os
import re
import shutil
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pytesseract
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

try:
    from rapidocr_onnxruntime import RapidOCR
except Exception:  # pragma: no cover - optional runtime fallback
    RapidOCR = None

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT / "frontend"
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 25_000_000
ISO_CARD_ASPECT = 85.60 / 53.98  # ~1.586 (ISO/IEC 7810 ID-1)

SUPPORTED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
}
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

CLASS_NAMES = [
    "Aadhaar card",
    "Credit card",
    "ATM / debit card",
    "Bank card (network mark only)",
]

AADHAAR_SUBSTRINGS = (
    ("AADHAAR", "AADHAAR"),
    ("AADHAR", "AADHAR"),
    ("UIDAI", "UIDAI"),
    ("UNIQUEIDENTIFICATION", "UNIQUE IDENTIFICATION"),
    ("MERAAADHAAR", "MERA AADHAAR"),
    ("MERIPEHCHAN", "MERI PEHCHAN"),
)
CREDIT_SUBSTRINGS = (
    ("CREDIT", "CREDIT"),
)
DEBIT_SUBSTRINGS = (
    ("DEBIT", "DEBIT"),
)
NETWORK_SUBSTRINGS = (
    ("VISA", "VISA"),
    ("MASTERCARD", "MASTERCARD"),
    ("RUPAY", "RUPAY"),
    ("MAESTRO", "MAESTRO"),
    ("AMERICANEXPRESS", "AMEX"),
    ("AMEX", "AMEX"),
    ("DISCOVER", "DISCOVER"),
    ("DINERS", "DINERS"),
)
OTHER_GOV_ID_COMPACT = (
    "INCOMETAX",
    "PERMANENTACCOUNT",
    "ELECTIONCOMMISSION",
    "DRIVINGLICENCE",
    "DRIVINGLICENSE",
    "PASSPORT",
)

_ocr_lock = threading.Lock()
_rapid_ocr_instance = None
_tesseract_configured = False
_tesseract_available: Optional[bool] = None
_tesseract_lang = "eng"


def _configure_tesseract() -> bool:
    """Locate Tesseract on PATH or common Windows install paths and cache status."""
    global _tesseract_configured, _tesseract_available, _tesseract_lang
    if _tesseract_configured:
        return bool(_tesseract_available)

    with _ocr_lock:
        if _tesseract_configured:
            return bool(_tesseract_available)

        candidates = [
            shutil.which("tesseract"),
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
        ]
        found_cmd = next((p for p in candidates if p and Path(p).is_file()), None)
        if found_cmd:
            pytesseract.pytesseract.tesseract_cmd = found_cmd
            try:
                langs = set(pytesseract.get_languages(config=""))
                _tesseract_lang = "eng+hin" if "hin" in langs else "eng"
                _tesseract_available = True
            except Exception:
                _tesseract_available = False
        else:
            _tesseract_available = False

        _tesseract_configured = True
        return bool(_tesseract_available)


def _get_rapid_ocr():
    """Lazy-initialize RapidOCR (ONNX) when Tesseract is unavailable."""
    global _rapid_ocr_instance
    if RapidOCR is None:
        return None
    if _rapid_ocr_instance is None:
        with _ocr_lock:
            if _rapid_ocr_instance is None:
                _rapid_ocr_instance = RapidOCR()
    return _rapid_ocr_instance


def get_active_ocr_engine() -> str:
    if _configure_tesseract():
        return f"tesseract ({_tesseract_lang})"
    if RapidOCR is not None:
        return "rapidocr-onnx"
    return "unavailable"


app = FastAPI(
    title="Cardwise — Card Detector",
    description="Detects card-shaped documents, flattens perspective, visualizes edge/texture activations, and estimates card type privately.",
    version="2.0.0",
)
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/")
def home():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(500, "Frontend index.html is missing.")
    return FileResponse(index_path)


@app.get("/api/health")
def health():
    engine = get_active_ocr_engine()
    return {
        "status": "ok" if engine != "unavailable" else "degraded",
        "ocr_engine": engine,
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        "supported_formats": ["JPG", "PNG", "WEBP", "BMP"],
        "classes": CLASS_NAMES,
    }


def _encode_png(image: np.ndarray, max_width: int = 560) -> Optional[str]:
    """Resize preserving aspect ratio for crisp UI previews and base64-encode as PNG."""
    if image is None or image.size == 0:
        return None
    h, w = image.shape[:2]
    if w > max_width:
        scale = max_width / w
        image = cv2.resize(image, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        return None
    return "data:image/png;base64," + base64.b64encode(buf).decode("ascii")


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 vertices as [top-left, top-right, bottom-right, bottom-left]."""
    pts = pts.reshape(4, 2).astype("float32")
    # Sort by x-coordinate first to avoid sum/diff degeneracy on 45-degree rotations
    x_sorted = pts[np.argsort(pts[:, 0]), :]
    left = x_sorted[:2, :]
    right = x_sorted[2:, :]
    left = left[np.argsort(left[:, 1]), :]
    tl, bl = left[0], left[1]
    # Bottom-right has larger Euclidean distance from top-left among right points
    dists = np.linalg.norm(right - tl, axis=1)
    tr, br = (right[0], right[1]) if dists[0] < dists[1] else (right[1], right[0])
    return np.array([tl, tr, br, bl], dtype="float32")


def _warp_quad(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    ordered = _order_points(points)
    w = int(round(max(np.linalg.norm(ordered[1] - ordered[0]), np.linalg.norm(ordered[2] - ordered[3]))))
    h = int(round(max(np.linalg.norm(ordered[3] - ordered[0]), np.linalg.norm(ordered[2] - ordered[1]))))
    w, h = max(w, 240), max(h, 150)
    if w < h:
        w, h = h, w
        ordered = ordered[[1, 2, 3, 0]]
    target = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(ordered, target)
    return cv2.warpPerspective(image, matrix, (w, h), flags=cv2.INTER_CUBIC)


def _score_quad_candidate(area: float, img_area: float, quad: np.ndarray, bonus: float = 1.0) -> Optional[float]:
    area_ratio = area / img_area
    if area_ratio < 0.03 or area_ratio > 0.985:
        return None
    ordered = _order_points(quad)
    w = max(np.linalg.norm(ordered[1] - ordered[0]), np.linalg.norm(ordered[2] - ordered[3]))
    h = max(np.linalg.norm(ordered[3] - ordered[0]), np.linalg.norm(ordered[2] - ordered[1]))
    short_side = min(w, h)
    long_side = max(w, h)
    if short_side < 24:
        return None
    aspect = long_side / short_side
    if aspect < 1.08 or aspect > 2.45:
        return None
    ar_closeness = float(np.exp(-abs(aspect - ISO_CARD_ASPECT) / 0.50))
    return float((area_ratio ** 0.60) * ar_closeness * bonus)


def find_card(image: np.ndarray, crop_mode: str = "auto"):
    """Locate the clearest card-like quadrilateral and flatten its perspective.

    Supports multi-pass Canny + CLAHE contrast + rounded-corner minAreaRect
    recovery, as well as explicit full-frame mode for pre-cropped images.
    """
    height, width = image.shape[:2]
    scale = min(1.0, 1200 / max(height, width))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges_primary = cv2.Canny(blurred, 35, 110)
    edges_dilated = cv2.dilate(edges_primary, np.ones((3, 3), np.uint8), iterations=2)

    if crop_mode == "full":
        warped = image.copy()
        if warped.shape[1] < warped.shape[0]:
            warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
        sh, sw = small.shape[:2]
        contour_preview = small.copy()
        cv2.rectangle(contour_preview, (4, 4), (sw - 5, sh - 5), (120, 240, 90), 3)
        debug = {
            "edges": cv2.cvtColor(edges_dilated, cv2.COLOR_GRAY2BGR),
            "contour": contour_preview,
            "detection_mode": "full_frame",
        }
        return warped, debug

    # Secondary CLAHE + morphology pass for low-contrast lighting and glossy cards
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    edges_clahe = cv2.Canny(cv2.GaussianBlur(clahe, (5, 5), 0), 25, 90)
    edges_clahe = cv2.morphologyEx(edges_clahe, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)

    # Tertiary Otsu threshold pass for bright/dark solid cards on contrasting desks
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_inv = cv2.bitwise_not(otsu)

    img_area = float(small.shape[0] * small.shape[1])
    candidates = []

    edge_maps = [
        (edges_dilated, 1.06),
        (edges_clahe, 1.0),
        (otsu, 0.94),
        (otsu_inv, 0.94),
    ]

    for binary_map, source_weight in edge_maps:
        contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < img_area * 0.03:
                continue

            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            perimeter = cv2.arcLength(hull, True)

            # 1) Try 4-point polygon approximation across several tolerances
            matched_poly = False
            for eps in (0.018, 0.025, 0.035, 0.048):
                polygon = cv2.approxPolyDP(hull, eps * perimeter, True)
                if len(polygon) == 4 and cv2.isContourConvex(polygon):
                    quad = polygon.reshape(4, 2).astype("float32")
                    score = _score_quad_candidate(hull_area, img_area, quad, bonus=1.08 * source_weight)
                    if score is not None:
                        candidates.append((score, quad, "contour", binary_map))
                        matched_poly = True
                        break

            # 2) Rounded-corner fallback via minimum-area bounding rectangle
            if not matched_poly:
                rect = cv2.minAreaRect(hull)
                rw, rh = rect[1]
                rect_area = rw * rh
                if rect_area > 0 and (hull_area / rect_area) >= 0.82:
                    box = cv2.boxPoints(rect).astype("float32")
                    score = _score_quad_candidate(rect_area, img_area, box, bonus=0.96 * source_weight)
                    if score is not None:
                        candidates.append((score, box, "min_area_rect", binary_map))

    if not candidates:
        debug_fail = {
            "edges": cv2.cvtColor(edges_dilated, cv2.COLOR_GRAY2BGR),
            "contour": None,
            "detection_mode": "none",
        }
        return None, debug_fail

    _, points_small, mode, chosen_map = max(candidates, key=lambda item: item[0])
    points = points_small / scale
    warped = _warp_quad(image, points)

    contour_preview = small.copy()
    ordered_small = _order_points(points_small).astype(int)
    cv2.polylines(contour_preview, [ordered_small], True, (120, 240, 90), 3)
    for pt in ordered_small:
        cv2.circle(contour_preview, tuple(pt), 5, (40, 185, 95), -1)

    vis_edges = edges_dilated if chosen_map is otsu or chosen_map is otsu_inv else chosen_map
    debug = {
        "edges": cv2.cvtColor(vis_edges, cv2.COLOR_GRAY2BGR),
        "contour": contour_preview,
        "detection_mode": mode,
    }
    return warped, debug


def feature_activation_map(card: np.ndarray):
    """Fixed-filter convolutional feature visualization (Sobel + Laplacian + ReLU)
    plus numpy sharpness and edge-density signals.
    """
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)

    activation = np.sqrt(sobel_x ** 2 + sobel_y ** 2) + np.abs(laplacian)
    activation = np.clip(activation, 0, None)
    sharpness = float(laplacian.var())

    norm = activation - activation.min()
    denom = float(norm.max()) or 1.0
    norm = (norm / denom * 255).astype(np.uint8)
    heat = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(card, 0.55, heat, 0.45, 0)
    edge_density = float(np.mean(norm > 40))
    return overlay, {"sharpness": sharpness, "edge_density": edge_density}


def _prepare_for_ocr(card: np.ndarray) -> tuple[np.ndarray, float]:
    """Upscale small card crops slightly so printed keywords are crisp for OCR."""
    h, w = card.shape[:2]
    scale = 1.0
    if w < 640:
        scale = 640 / w
        card = cv2.resize(card, (640, max(1, int(round(h * scale)))), interpolation=cv2.INTER_CUBIC)
    return card, scale


def extract_ocr_items(card: np.ndarray) -> tuple[list[dict], str]:
    """Run OCR transiently in memory and return [{'text', 'box': (x,y,w,h), 'conf'}]
    mapped back to `card` pixel coordinates.
    """
    ocr_img, scale = _prepare_for_ocr(card)
    items: list[dict] = []

    if _configure_tesseract():
        try:
            rgb = cv2.cvtColor(ocr_img, cv2.COLOR_BGR2RGB)
            data = pytesseract.image_to_data(rgb, lang=_tesseract_lang, output_type=pytesseract.Output.DICT)
            n = len(data.get("text", []))
            for i in range(n):
                txt = (data["text"][i] or "").strip()
                if not txt:
                    continue
                try:
                    conf = float(data["conf"][i])
                except (ValueError, TypeError):
                    conf = 0.0
                if conf < 15:
                    continue
                x = int(round(data["left"][i] / scale))
                y = int(round(data["top"][i] / scale))
                w = max(1, int(round(data["width"][i] / scale)))
                h = max(1, int(round(data["height"][i] / scale)))
                items.append({"text": txt, "box": (x, y, w, h), "conf": conf / 100.0})
            return items, f"tesseract ({_tesseract_lang})"
        except Exception:
            pass

    rapid = _get_rapid_ocr()
    if rapid is not None:
        try:
            result, _ = rapid(ocr_img)
            if result:
                for entry in result:
                    box_pts, txt, score = entry[0], str(entry[1]).strip(), float(entry[2])
                    if not txt or score < 0.25:
                        continue
                    pts = np.array(box_pts, dtype=np.float32) / scale
                    x0, y0 = int(np.floor(pts[:, 0].min())), int(np.floor(pts[:, 1].min()))
                    x1, y1 = int(np.ceil(pts[:, 0].max())), int(np.ceil(pts[:, 1].max()))
                    items.append({
                        "text": txt,
                        "box": (x0, y0, max(1, x1 - x0), max(1, y1 - y0)),
                        "conf": score,
                    })
            return items, "rapidocr-onnx"
        except Exception:
            pass

    return [], "unavailable"


def mask_sensitive_digits(card: np.ndarray, ocr_items: list[dict]) -> tuple[np.ndarray, int]:
    """Blur OCR regions containing 4+ digits (card numbers, Aadhaar blocks, expiry/CVV)
    on preview images so sensitive numbers aren't exposed visually.
    """
    masked = card.copy()
    h, w = masked.shape[:2]
    count = 0
    for item in ocr_items:
        digit_count = sum(ch.isdigit() for ch in item["text"])
        if digit_count < 4:
            continue
        bx, by, bw, bh = item["box"]
        pad_x, pad_y = max(4, int(bw * 0.04)), max(3, int(bh * 0.12))
        x0 = max(0, bx - pad_x)
        y0 = max(0, by - pad_y)
        x1 = min(w, bx + bw + pad_x)
        y1 = min(h, by + bh + pad_y)
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        roi = masked[y0:y1, x0:x1]
        k_w = max(15, ((x1 - x0) // 3) | 1)
        k_h = max(15, ((y1 - y0) // 2) | 1)
        blurred_roi = cv2.GaussianBlur(roi, (k_w, k_h), 0)
        # Pixelate + blur so digits cannot be deconvolved
        tiny = cv2.resize(blurred_roi, (max(2, (x1 - x0) // 10), max(2, (y1 - y0) // 6)), interpolation=cv2.INTER_LINEAR)
        pixelated = cv2.resize(tiny, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
        masked[y0:y1, x0:x1] = pixelated
        cv2.rectangle(masked, (x0, y0), (x1 - 1, y1 - 1), (150, 210, 125), 1)
        count += 1
    return masked, count


def _normalize_ocr_tokens(raw_text: str) -> tuple[str, str, set[str]]:
    upper = raw_text.upper()
    raw_words = re.findall(r"[A-Z0-9]+", upper)
    words = set(re.findall(r"[A-Z]+", upper))
    digit_fix = str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B"})
    normalized_chunks = []
    for token in raw_words:
        alpha_count = sum(c.isalpha() for c in token)
        if alpha_count >= 3 and alpha_count >= len(token) - 1:
            fixed = token.translate(digit_fix)
            words.add(fixed)
            normalized_chunks.append(fixed)
        else:
            normalized_chunks.append(token)
    compact_alpha = re.sub(r"[^A-Z]", "", " ".join(normalized_chunks))
    return upper, compact_alpha, words


def _match_substrings(compact_alpha: str, pairs: tuple[tuple[str, str], ...]) -> list[str]:
    found: list[str] = []
    for needle, label in pairs:
        if needle in compact_alpha and label not in found:
            found.append(label)
    return found


def _score_ocr_items(ocr_items: list[dict], engine_name: str):
    if engine_name == "unavailable":
        return (
            None,
            "No OCR engine is available. Install Tesseract OCR or rapidocr-onnxruntime to classify card type.",
            None,
            [],
            0.0,
        )

    joined_text = " ".join(item["text"] for item in ocr_items)
    upper_text, compact_alpha, words = _normalize_ocr_tokens(joined_text)
    has_aadhaar_script = ("आधार" in joined_text) or ("मेरा" in joined_text)

    # Check non-target government IDs so "GOVERNMENT OF INDIA" on PAN/Voter/DL doesn't trigger Aadhaar
    has_other_gov_id = any(marker in compact_alpha for marker in OTHER_GOV_ID_COMPACT)

    aadhaar_cues = _match_substrings(compact_alpha, AADHAAR_SUBSTRINGS)
    if has_aadhaar_script:
        aadhaar_cues.append("आधार (Devanagari)")

    # Structural 12-digit (4-4-4) Aadhaar check (never stored/returned); excludes 16-digit bank numbers
    has_12_digit_aadhaar_layout = bool(re.search(r"(?<!\d)\d{4}\s*\d{4}\s*\d{4}(?!\d)", upper_text))
    has_goi = ("GOVERNMENTOFINDIA" in compact_alpha) or ("GOVTOFINDIA" in compact_alpha)

    aadhaar_score = float(len(aadhaar_cues)) * 1.4
    if has_aadhaar_script:
        aadhaar_score += 1.0
    if not has_other_gov_id and has_goi and (aadhaar_score > 0 or has_12_digit_aadhaar_layout):
        aadhaar_score += 0.8
        if "GOVERNMENT OF INDIA" not in aadhaar_cues:
            aadhaar_cues.append("GOVERNMENT OF INDIA")

    credit_cues = _match_substrings(compact_alpha, CREDIT_SUBSTRINGS)
    debit_cues = _match_substrings(compact_alpha, DEBIT_SUBSTRINGS)
    # Keep 3-letter "ATM" word-bounded (or ATMCARD) so names like "MAHATMA" never match
    if ("ATM" in words or "ATMCARD" in compact_alpha) and "ATM" not in debit_cues:
        debit_cues.append("ATM")

    network_cues = _match_substrings(compact_alpha, NETWORK_SUBSTRINGS)

    credit_score = float(len(credit_cues)) * 1.5
    debit_score = float(len(debit_cues)) * 1.4
    network_only_score = 0.0

    if network_cues:
        if credit_score > 0 or debit_score > 0:
            # Network logo corroborates the explicit credit/debit card rather than competing against it
            if credit_score > 0:
                credit_score += 0.55
            if debit_score > 0:
                debit_score += 0.55
            network_only_score = 0.25
        else:
            network_only_score = 1.25 + 0.35 * (len(network_cues) - 1)

    raw = np.array([aadhaar_score, credit_score, debit_score, network_only_score], dtype=np.float32)

    if raw.max() <= 0:
        if has_other_gov_id:
            return (
                None,
                "This looks like another government ID (such as a PAN card, voter ID, or licence). "
                "Cardwise specializes in Aadhaar, ATM/debit, and credit cards.",
                None,
                [],
                0.0,
            )
        return (
            None,
            "Card outline found, but printed type keywords weren't clear enough to tell Aadhaar, ATM/debit, or credit apart. "
            "Try brighter, glare-free lighting or rotate the card.",
            None,
            [],
            0.0,
        )

    temperature = 1.55
    exp = np.exp((raw - raw.max()) * temperature)
    probs = exp / exp.sum()
    class_probabilities = {name: round(float(p) * 100, 1) for name, p in zip(CLASS_NAMES, probs)}
    top_idx = int(np.argmax(probs))
    card_type = CLASS_NAMES[top_idx]
    top_prob = float(probs[top_idx])

    cues_by_class = {
        "Aadhaar card": aadhaar_cues,
        "Credit card": credit_cues + network_cues,
        "ATM / debit card": debit_cues + network_cues,
        "Bank card (network mark only)": network_cues,
    }
    matched_cues = cues_by_class.get(card_type, [])

    if card_type == "Bank card (network mark only)":
        marks = ", ".join(matched_cues) if matched_cues else "network mark"
        message = f"Detected payment network ({marks}), but the card doesn't visibly state CREDIT or DEBIT on this side."
    elif card_type == "Aadhaar card":
        cues_label = ", ".join(matched_cues[:3])
        message = f"Identified from visible Aadhaar cues ({cues_label}). Personal details and numbers are never stored or returned."
    else:
        cues_label = ", ".join(matched_cues[:3])
        message = f"Identified from visible printed cues ({cues_label}). Card numbers and personal text are never stored or returned."

    return card_type, message, (top_prob, class_probabilities), matched_cues, float(raw.max())


def classify_with_orientation(card: np.ndarray):
    """Run OCR on upright card, and automatically test a 180° flip if upside-down."""
    items_0, engine = extract_ocr_items(card)
    card_type, message, prob_info, cues, score_0 = _score_ocr_items(items_0, engine)

    if card_type is not None or engine == "unavailable":
        return card, items_0, engine, card_type, message, prob_info, cues, 0

    flipped = cv2.rotate(card, cv2.ROTATE_180)
    items_180, engine_180 = extract_ocr_items(flipped)
    type_180, msg_180, prob_180, cues_180, score_180 = _score_ocr_items(items_180, engine_180)
    if type_180 is not None and score_180 > score_0:
        return flipped, items_180, engine_180, type_180, msg_180, prob_180, cues_180, 180

    return card, items_0, engine, card_type, message, prob_info, cues, 0


def _build_diagnostics(stats: dict, detected: bool, identified: bool) -> tuple[dict, list[str]]:
    sharpness = stats["sharpness"]
    brightness = stats["mean_brightness"]
    contrast = stats["brightness_std"]
    aspect = stats["aspect_ratio"]

    sharp_label = "Sharp" if sharpness >= 120 else ("Moderate" if sharpness >= 55 else "Blurry")
    light_label = "Balanced" if 75 <= brightness <= 205 else ("Too dark" if brightness < 75 else "Overexposed")
    contrast_label = "Good" if contrast >= 32 else "Low contrast"
    aspect_label = "ID-1 match" if 1.38 <= aspect <= 1.78 else "Non-standard"

    statuses = {
        "sharpness": sharp_label,
        "brightness": light_label,
        "contrast": contrast_label,
        "aspect_ratio": aspect_label,
    }

    hints: list[str] = []
    if not detected:
        hints.append("Place the entire card on a plain contrasting surface so all 4 edges are visible.")
        hints.append("If your image is already tightly cropped to the card edges, enable 'Card fills whole image'.")
    if sharpness < 55:
        hints.append("Image looks soft or motion-blurred — hold steady or tap your camera screen to focus.")
    if brightness < 75:
        hints.append("Lighting is dim — move closer to bright, even light without harsh flash glare.")
    elif brightness > 205:
        hints.append("Highlights look washed out — tilt the card slightly to avoid overhead lamp reflection.")
    if contrast < 32 and not identified:
        hints.append("Low surface contrast — try a darker background for light cards or a lighter surface for dark cards.")

    return statuses, hints


def _process_detection(data: bytes, crop_mode: str, redact_digits: bool, rotation: int) -> dict:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Could not decode that image. Please try another JPG, PNG, WEBP, or BMP photo.")

    h0, w0 = image.shape[:2]
    if h0 < 40 or w0 < 40:
        raise HTTPException(400, "Image dimensions are too small (minimum 40×40 pixels).")

    if h0 * w0 > MAX_PIXELS:
        shrink = (MAX_PIXELS / float(h0 * w0)) ** 0.5
        image = cv2.resize(image, (max(40, int(w0 * shrink)), max(40, int(h0 * shrink))), interpolation=cv2.INTER_AREA)

    if rotation in {90, 180, 270}:
        rot_map = {
            90: cv2.ROTATE_90_CLOCKWISE,
            180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE,
        }
        image = cv2.rotate(image, rot_map[rotation])

    card, debug = find_card(image, crop_mode=crop_mode)
    ocr_engine = get_active_ocr_engine()

    # Smart auto-fallback for tightly pre-cropped card screenshots
    if card is None and crop_mode == "auto":
        ih, iw = image.shape[:2]
        frame_aspect = max(iw, ih) / max(1.0, min(iw, ih))
        if 1.18 <= frame_aspect <= 2.05:
            candidate_frame = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE) if iw < ih else image.copy()
            cand_upright, cand_items, cand_engine, cand_type, cand_msg, cand_probs, cand_cues, cand_rot = classify_with_orientation(candidate_frame)
            if cand_type is not None:
                card = cand_upright
                _, fallback_debug = find_card(image, crop_mode="full")
                fallback_debug["detection_mode"] = "full_frame_auto"
                debug = fallback_debug
                ocr_items, ocr_engine, card_type, message, prob_info, matched_cues, auto_rot = (
                    cand_items,
                    cand_engine,
                    cand_type,
                    cand_msg,
                    cand_probs,
                    cand_cues,
                    cand_rot,
                )
            else:
                card = None

    if card is None:
        gray_full = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray_full, cv2.CV_32F, ksize=3).var())
        ih, iw = image.shape[:2]
        fail_stats = {
            "mean_brightness": round(float(np.mean(gray_full)), 2),
            "brightness_std": round(float(np.std(gray_full)), 2),
            "edge_density": 0.0,
            "sharpness": round(lap_var, 1),
            "aspect_ratio": round(max(iw, ih) / max(1, min(iw, ih)), 2),
        }
        statuses, hints = _build_diagnostics(fail_stats, detected=False, identified=False)
        fail_visuals = {"edges": _encode_png(debug["edges"])} if debug and debug.get("edges") is not None else None
        return {
            "detected": False,
            "status": "unclear",
            "message": "I couldn't isolate one clear 4-corner card outline. Place the whole card on a plain background or enable 'Card fills whole image'.",
            "card_type": None,
            "confidence": None,
            "raw_top_probability": None,
            "quality_factor": None,
            "class_probabilities": None,
            "matched_cues": [],
            "detection_mode": "none",
            "ocr_engine": ocr_engine,
            "orientation_corrected": 0,
            "digits_masked": 0,
            "stats": fail_stats,
            "stat_statuses": statuses,
            "hints": hints,
            "visuals": fail_visuals,
        }

    # Run OCR & orientation recovery if not already computed in full_frame_auto branch
    if debug.get("detection_mode") != "full_frame_auto":
        card, ocr_items, ocr_engine, card_type, message, prob_info, matched_cues, auto_rot = classify_with_orientation(card)

    display_card = card
    digits_masked = 0
    if redact_digits and ocr_items:
        display_card, digits_masked = mask_sensitive_digits(card, ocr_items)

    _, texture_stats = feature_activation_map(card)
    heatmap_display, _ = feature_activation_map(display_card)

    h, w = card.shape[:2]
    gray_card = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    stats = {
        "mean_brightness": round(float(np.mean(gray_card)), 2),
        "brightness_std": round(float(np.std(gray_card)), 2),
        "edge_density": round(texture_stats["edge_density"], 3),
        "sharpness": round(texture_stats["sharpness"], 1),
        "aspect_ratio": round(w / h, 2),
    }
    statuses, hints = _build_diagnostics(stats, detected=True, identified=card_type is not None)

    visuals = {
        "contour": _encode_png(debug["contour"]),
        "edges": _encode_png(debug["edges"]),
        "warped": _encode_png(display_card),
        "activation_heatmap": _encode_png(heatmap_display),
    }

    if card_type is None:
        return {
            "detected": True,
            "status": "unclear",
            "message": message,
            "card_type": None,
            "confidence": None,
            "raw_top_probability": None,
            "quality_factor": None,
            "class_probabilities": None,
            "matched_cues": [],
            "detection_mode": debug.get("detection_mode", "contour"),
            "ocr_engine": ocr_engine,
            "orientation_corrected": auto_rot,
            "digits_masked": digits_masked,
            "stats": stats,
            "stat_statuses": statuses,
            "hints": hints,
            "visuals": visuals,
        }

    top_prob, class_probabilities = prob_info
    quality_scale = float(np.clip(texture_stats["sharpness"] / 150.0, 0.5, 1.0))
    raw_pct = round(top_prob * 100, 1)
    confidence = round(top_prob * 100 * quality_scale, 1)

    return {
        "detected": True,
        "status": "identified",
        "message": message,
        "card_type": card_type,
        "confidence": confidence,
        "raw_top_probability": raw_pct,
        "quality_factor": round(quality_scale * 100, 1),
        "class_probabilities": class_probabilities,
        "matched_cues": matched_cues,
        "detection_mode": debug.get("detection_mode", "contour"),
        "ocr_engine": ocr_engine,
        "orientation_corrected": auto_rot,
        "digits_masked": digits_masked,
        "stats": stats,
        "stat_statuses": statuses,
        "hints": hints,
        "visuals": visuals,
    }


@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    crop_mode: str = Form("auto"),
    redact_digits: bool = Form(True),
    rotation: int = Form(0),
):
    content_type = (file.content_type or "").lower().strip()
    ext = Path(file.filename or "").suffix.lower()
    if content_type not in SUPPORTED_CONTENT_TYPES and ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(415, "Please upload a JPG, PNG, WEBP, or BMP image.")

    if crop_mode not in {"auto", "full"}:
        raise HTTPException(400, "crop_mode must be 'auto' or 'full'.")

    if rotation not in {0, 90, 180, 270}:
        raise HTTPException(400, "rotation must be 0, 90, 180, or 270.")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(400, "Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image is too large. Maximum size is 12 MB.")

    return await run_in_threadpool(_process_detection, data, crop_mode, redact_digits, rotation)


def _generate_specimen_png(kind: str) -> bytes:
    """Create a synthetic angled card photo on a contrasting desk background for 1-click demos."""
    kind = kind.lower()
    if kind not in {"aadhaar", "credit", "debit"}:
        raise HTTPException(404, "Unknown sample card type. Choose 'aadhaar', 'credit', or 'debit'.")

    card_w, card_h = 680, 428  # ~1.589 aspect ratio
    font = cv2.FONT_HERSHEY_SIMPLEX

    if kind == "aadhaar":
        bg_desk = np.full((640, 960, 3), (44, 52, 48), dtype=np.uint8)
        card = np.full((card_h, card_w, 3), (246, 248, 245), dtype=np.uint8)
        # Saffron & green header bands
        cv2.rectangle(card, (0, 0), (card_w, 46), (52, 138, 242), -1)
        cv2.rectangle(card, (0, 46), (card_w, 60), (72, 162, 62), -1)
        cv2.rectangle(card, (0, card_h - 18), (card_w, card_h), (48, 60, 195), -1)
        # Portrait placeholder box
        cv2.rectangle(card, (38, 92), (168, 255), (215, 222, 216), -1)
        cv2.rectangle(card, (38, 92), (168, 255), (170, 180, 172), 2)
        cv2.circle(card, (103, 150), 26, (150, 162, 154), -1)
        cv2.ellipse(card, (103, 232), (44, 34), 0, 180, 360, (150, 162, 154), -1)
        cv2.putText(card, "GOVERNMENT OF INDIA", (200, 112), font, 0.82, (30, 38, 35), 2, cv2.LINE_AA)
        cv2.putText(card, "UIDAI   AADHAAR", (200, 158), font, 1.05, (22, 30, 28), 3, cv2.LINE_AA)
        cv2.putText(card, "SPECIMEN DEMO HOLDER", (200, 206), font, 0.68, (70, 80, 76), 2, cv2.LINE_AA)
        cv2.putText(card, "DOB: 01/01/2000", (200, 244), font, 0.62, (85, 95, 90), 2, cv2.LINE_AA)
        cv2.putText(card, "0000 1111 2222", (175, 342), font, 1.32, (20, 25, 25), 3, cv2.LINE_AA)
        cv2.putText(card, "MERA AADHAAR MERI PEHCHAN", (152, 392), font, 0.68, (60, 72, 68), 2, cv2.LINE_AA)
    elif kind == "credit":
        bg_desk = np.full((640, 960, 3), (232, 236, 230), dtype=np.uint8)
        card = np.zeros((card_h, card_w, 3), dtype=np.uint8)
        for y in range(card_h):
            t = y / card_h
            card[y, :] = (
                int(48 * (1 - t) + 24 * t),
                int(58 * (1 - t) + 32 * t),
                int(32 * (1 - t) + 18 * t),
            )
        # EMV chip
        cv2.rectangle(card, (54, 138), (138, 204), (118, 198, 226), -1)
        cv2.rectangle(card, (54, 138), (138, 204), (82, 152, 182), 2)
        cv2.line(card, (96, 138), (96, 204), (82, 152, 182), 2)
        cv2.line(card, (54, 171), (138, 171), (82, 152, 182), 2)
        cv2.putText(card, "CARDWISE DEMO BANK", (54, 72), font, 0.78, (212, 232, 218), 2, cv2.LINE_AA)
        cv2.putText(card, "CREDIT", (492, 74), font, 1.05, (145, 238, 118), 3, cv2.LINE_AA)
        cv2.putText(card, "4000 1234 5678 9010", (54, 278), font, 1.25, (242, 247, 244), 3, cv2.LINE_AA)
        cv2.putText(card, "VALID THRU 12/29", (54, 332), font, 0.62, (186, 204, 194), 2, cv2.LINE_AA)
        cv2.putText(card, "SPECIMEN CARDHOLDER", (54, 382), font, 0.72, (222, 234, 226), 2, cv2.LINE_AA)
        cv2.putText(card, "VISA", (515, 386), font, 1.35, (245, 250, 248), 3, cv2.LINE_AA)
    else:  # debit
        bg_desk = np.full((640, 960, 3), (235, 232, 226), dtype=np.uint8)
        card = np.zeros((card_h, card_w, 3), dtype=np.uint8)
        for x in range(card_w):
            t = x / card_w
            card[:, x] = (
                int(76 * (1 - t) + 42 * t),
                int(64 * (1 - t) + 88 * t),
                int(28 * (1 - t) + 46 * t),
            )
        cv2.rectangle(card, (54, 142), (136, 206), (126, 206, 232), -1)
        cv2.rectangle(card, (54, 142), (136, 206), (88, 160, 188), 2)
        cv2.putText(card, "NATIONAL DEMO BANK", (54, 72), font, 0.78, (232, 242, 236), 2, cv2.LINE_AA)
        cv2.putText(card, "ATM   DEBIT", (425, 74), font, 0.98, (158, 242, 132), 3, cv2.LINE_AA)
        cv2.putText(card, "6070 1122 3344 5566", (54, 278), font, 1.24, (245, 248, 245), 3, cv2.LINE_AA)
        cv2.putText(card, "SPECIMEN ACCOUNT", (54, 378), font, 0.72, (220, 235, 228), 2, cv2.LINE_AA)
        cv2.putText(card, "RUPAY", (485, 384), font, 1.22, (245, 250, 248), 3, cv2.LINE_AA)

    # Border frame on card and mild perspective warp onto desk scene
    cv2.rectangle(card, (2, 2), (card_w - 3, card_h - 3), (195, 205, 198), 3)
    src = np.array([[0, 0], [card_w - 1, 0], [card_w - 1, card_h - 1], [0, card_h - 1]], dtype="float32")
    dst = np.array([[156, 118], [818, 92], [802, 524], [134, 502]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped_card = cv2.warpPerspective(card, matrix, (960, 640), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((card_h, card_w), 255, dtype=np.uint8), matrix, (960, 640))

    scene = np.where(mask[..., None] > 127, warped_card, bg_desk)
    ok, buf = cv2.imencode(".png", scene)
    if not ok:
        raise HTTPException(500, "Could not render sample card.")
    return buf.tobytes()


@app.get("/api/sample/{kind}")
async def sample_card(kind: str):
    png_bytes = await run_in_threadpool(_generate_specimen_png, kind)
    return Response(content=png_bytes, media_type="image/png")
