"""
app.py – Flask REST API for Fake News Detection
Endpoints:
  POST /api/predict    → classification + confidence + explanation
  GET  /api/health     → liveness check
  GET  /api/model-info → metadata about the loaded model
"""

import os, time, logging
import torch
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

from utils.explainability import FakeNewsExplainer, get_linguistic_flags

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# ── Model loading ─────────────────────────────────────────────────────────────
MODEL_DIR   = os.environ.get("MODEL_DIR", "./model/saved_model")
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FALLBACK    = os.environ.get("USE_PRETRAINED_FALLBACK", "true").lower() == "true"

tokenizer: DistilBertTokenizer | None               = None
model:     DistilBertForSequenceClassification | None = None
explainer: FakeNewsExplainer | None                 = None
MODEL_LOADED_AT: float = 0.0
MODEL_SOURCE: str = "unknown"

def load_model():
    global tokenizer, model, explainer, MODEL_LOADED_AT, MODEL_SOURCE
    start = time.time()

    if os.path.isdir(MODEL_DIR):
        logger.info(f"Loading fine-tuned model from {MODEL_DIR}")
        tokenizer = DistilBertTokenizer.from_pretrained(MODEL_DIR)
        model     = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
        MODEL_SOURCE = "fine-tuned"
    elif FALLBACK:
        logger.warning("Fine-tuned model not found – loading base DistilBERT (demo mode)")
        tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
        model     = DistilBertForSequenceClassification.from_pretrained(
            "distilbert-base-uncased", num_labels=2)
        MODEL_SOURCE = "pretrained-base (demo)"
    else:
        raise FileNotFoundError(f"No model at {MODEL_DIR} and fallback disabled.")

    model.to(DEVICE)
    model.eval()
    explainer = FakeNewsExplainer(model, tokenizer, DEVICE)
    MODEL_LOADED_AT = time.time()
    logger.info(f"Model ready in {MODEL_LOADED_AT - start:.2f}s  [{MODEL_SOURCE}]")


# ── Prediction helper ─────────────────────────────────────────────────────────
def predict(text: str) -> dict:
    enc = tokenizer(
        text, truncation=True, padding=True,
        max_length=512, return_tensors="pt"
    )
    with torch.no_grad():
        out  = model(input_ids=enc["input_ids"].to(DEVICE),
                     attention_mask=enc["attention_mask"].to(DEVICE))
    probs = torch.softmax(out.logits, dim=-1)[0].cpu().numpy()
    label = int(np.argmax(probs))
    return {
        "label":       "FAKE" if label == 1 else "REAL",
        "confidence":  float(probs[label]),
        "prob_fake":   float(probs[1]),
        "prob_real":   float(probs[0]),
    }


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status":   "ok",
        "model":    MODEL_SOURCE,
        "device":   str(DEVICE),
        "uptime_s": round(time.time() - MODEL_LOADED_AT, 1) if MODEL_LOADED_AT else 0,
    })


@app.route("/api/model-info", methods=["GET"])
def model_info():
    return jsonify({
        "architecture": "DistilBERT-base-uncased (66M params)",
        "datasets":     ["LIAR", "ISOT", "Kaggle Fake & Real News"],
        "max_tokens":   512,
        "classes":      ["REAL (0)", "FAKE (1)"],
        "source":       MODEL_SOURCE,
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or "").strip()

    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400
    if len(text) < 10:
        return jsonify({"error": "Text too short (min 10 chars)"}), 400
    if len(text) > 10_000:
        return jsonify({"error": "Text too long (max 10 000 chars)"}), 400

    t0 = time.time()
    try:
        result   = predict(text)
        explain  = explainer.explain(text) if body.get("explain", True) else {}
        ling_flags = get_linguistic_flags(text)

        return jsonify({
            **result,
            "explanation":          explain,
            "linguistic_red_flags": ling_flags,
            "inference_ms":         round((time.time() - t0) * 1000, 1),
            "model_source":         MODEL_SOURCE,
        })
    except Exception as e:
        logger.exception("Prediction error")
        return jsonify({"error": str(e)}), 500


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    load_model()
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
