"""Flask 后端：加载 best_model.pth，提供 /predict /health /model-info 接口。

前端预测由真实模型推理得到，不写死结果。
"""
import io
import json
import sys
from pathlib import Path

from flask import Flask, request, jsonify, render_template
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from predict import load_model, predict_image  # noqa: E402
from model import CLASS_NAMES, CLASS_NAMES_CN  # noqa: E402

app = Flask(__name__, template_folder=str(ROOT / "frontend"), static_folder=str(ROOT / "frontend"), static_url_path="/static")
MODEL, CFG = load_model(ROOT)
ALLOWED = {"jpg", "jpeg", "png", "webp"}
MAX_SIZE = 10 * 1024 * 1024


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": MODEL is not None})


@app.route("/model-info")
def model_info():
    return jsonify({
        "model_name": CFG["model_name"],
        "classes": CLASS_NAMES,
        "classes_cn": CLASS_NAMES_CN,
        "input_size": CFG["img_size"],
        "best_epoch": json.loads((ROOT / "models" / "model_config.json").read_text(encoding="utf-8"))["best_epoch"],
    })


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "未选择文件"}), 400
    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error": "空文件"}), 400
    ext = f.filename.rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED:
        return jsonify({"error": "不支持的格式"}), 400
    data = f.read()
    if len(data) > MAX_SIZE:
        return jsonify({"error": "文件超过 10MB"}), 413
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        return jsonify({"error": "图片损坏或格式不合法"}), 400
    result = predict_image(MODEL, CFG, image)
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
