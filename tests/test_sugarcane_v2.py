import base64
import io
from pathlib import Path
import sys
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.main import Base64ImageRequest, get_db, health, list_predictions, model_benchmark, predict_disease_base64


def _make_leaf_png(rgb: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (224, 224), color=rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_sugarcane_v2_api_inference_and_logging():
    assert health()["status"] == "ok"

    bench = model_benchmark()
    assert bench["selected_model"] == "DenseNet201"

    png_bytes = _make_leaf_png((34, 139, 34))
    b64 = base64.b64encode(png_bytes).decode("ascii")

    db_gen = get_db()
    db = next(db_gen)
    try:
        body = predict_disease_base64(
            Base64ImageRequest(filename="healthy_leaf.png", image_base64=b64),
            db=db,
        )
        assert body["predicted_class"] == "Healthy"
        assert abs(sum(body["probabilities"].values()) - 1.0) < 0.02

        logs = list_predictions(limit=5, db=db)
        assert len(logs) >= 1
    finally:
        db_gen.close()
