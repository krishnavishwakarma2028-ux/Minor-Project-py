import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.main import _generate_specimen_png, _score_ocr_items, app

client = TestClient(app)


def test_home_and_static_assets():
    res_home = client.get("/")
    assert res_home.status_code == 200
    assert "Cardwise" in res_home.text

    res_css = client.get("/static/style.css")
    assert res_css.status_code == 200
    assert "--green" in res_css.text

    res_js = client.get("/static/app.js")
    assert res_js.status_code == 200
    assert "runDetection" in res_js.text


def test_health_endpoint():
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["ocr_engine"] != "unavailable"
    assert len(body["classes"]) == 4


def test_sample_endpoints():
    for kind in ("aadhaar", "credit", "debit"):
        res = client.get(f"/api/sample/{kind}")
        assert res.status_code == 200
        assert res.headers["content-type"] == "image/png"
        assert len(res.content) > 1000

    res_404 = client.get("/api/sample/passport")
    assert res_404.status_code == 404


def test_detect_end_to_end_samples():
    expected = {
        "aadhaar": "Aadhaar card",
        "credit": "Credit card",
        "debit": "ATM / debit card",
    }
    for kind, expected_label in expected.items():
        png = _generate_specimen_png(kind)
        res = client.post(
            "/api/detect",
            files={"file": (f"{kind}.png", png, "image/png")},
            data={"crop_mode": "auto", "redact_digits": "true", "rotation": "0"},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["detected"] is True
        assert data["status"] == "identified"
        assert data["card_type"] == expected_label
        assert data["digits_masked"] >= 1
        assert set(data["visuals"].keys()) == {"contour", "edges", "warped", "activation_heatmap"}
        assert abs(sum(data["class_probabilities"].values()) - 100.0) <= 0.5


def test_redact_digits_toggle_off():
    png = _generate_specimen_png("credit")
    res = client.post(
        "/api/detect",
        files={"file": ("credit.png", png, "image/png")},
        data={"crop_mode": "auto", "redact_digits": "false", "rotation": "0"},
    )
    assert res.status_code == 200
    assert res.json()["digits_masked"] == 0


def test_rotation_90_and_180_handling():
    png = _generate_specimen_png("debit")
    res = client.post(
        "/api/detect",
        files={"file": ("debit.png", png, "image/png")},
        data={"crop_mode": "auto", "redact_digits": "true", "rotation": "180"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "identified"
    assert body["card_type"] == "ATM / debit card"


def test_keyword_false_positive_guards():
    # 1. PAN card with "GOVERNMENT OF INDIA" must NOT falsely trigger Aadhaar
    pan_ocr = [
        {"text": "INCOME TAX DEPARTMENT", "box": (10, 10, 100, 20), "conf": 0.95},
        {"text": "GOVERNMENT OF INDIA", "box": (10, 40, 100, 20), "conf": 0.95},
        {"text": "PERMANENT ACCOUNT NUMBER", "box": (10, 70, 120, 20), "conf": 0.95},
    ]
    card_type, msg, _, _, _ = _score_ocr_items(pan_ocr, "rapidocr-onnx")
    assert card_type is None
    assert "another government ID" in msg

    # 2. "MAHATMA" must NOT trigger 3-letter "ATM"
    name_ocr = [{"text": "MAHATMA GANDHI", "box": (10, 10, 100, 20), "conf": 0.95}]
    card_type_2, _, _, _, _ = _score_ocr_items(name_ocr, "rapidocr-onnx")
    assert card_type_2 is None

    # 3. "AMERICAN EXPRESS" + "CREDIT" must classify as Credit card, not network-only
    amex_ocr = [
        {"text": "AMERICAN EXPRESS", "box": (10, 10, 140, 20), "conf": 0.95},
        {"text": "CREDIT", "box": (10, 40, 80, 20), "conf": 0.95},
    ]
    card_type_3, _, _, cues_3, _ = _score_ocr_items(amex_ocr, "rapidocr-onnx")
    assert card_type_3 == "Credit card"
    assert "CREDIT" in cues_3 and "AMEX" in cues_3

    # 4. ATM-only card reports ATM cue accurately instead of hardcoded DEBIT
    atm_ocr = [{"text": "ATM CARD", "box": (10, 10, 90, 20), "conf": 0.95}]
    card_type_4, msg_4, _, cues_4, _ = _score_ocr_items(atm_ocr, "rapidocr-onnx")
    assert card_type_4 == "ATM / debit card"
    assert cues_4 == ["ATM"]
    assert "ATM" in msg_4 and "DEBIT" not in msg_4


def test_blank_scene_and_validation_errors():
    # Solid gray image -> no card contour
    blank = np.full((300, 450, 3), 128, dtype=np.uint8)
    _, buf = cv2.imencode(".png", blank)
    res_blank = client.post(
        "/api/detect",
        files={"file": ("blank.png", buf.tobytes(), "image/png")},
    )
    assert res_blank.status_code == 200
    body = res_blank.json()
    assert body["detected"] is False
    assert body["status"] == "unclear"
    assert len(body["hints"]) >= 1

    # Unsupported file type -> 415
    res_415 = client.post(
        "/api/detect",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert res_415.status_code == 415

    # Corrupt image bytes -> 400
    res_400 = client.post(
        "/api/detect",
        files={"file": ("broken.jpg", b"not-a-jpeg", "image/jpeg")},
    )
    assert res_400.status_code == 400

    # Too small dimensions -> 400
    tiny = np.zeros((20, 20, 3), dtype=np.uint8)
    _, tiny_buf = cv2.imencode(".png", tiny)
    res_tiny = client.post(
        "/api/detect",
        files={"file": ("tiny.png", tiny_buf.tobytes(), "image/png")},
    )
    assert res_tiny.status_code == 400
