"""Flask API for the TweetEval sentiment classifier (IT414 Final Project).

Pipeline per request:  raw text -> preprocess() -> TF-IDF transform -> Linear SVM -> label
"""
import os
import numpy as np
import joblib
from flask import Flask, jsonify, render_template, request

from text_preprocessing import preprocess  # same code used during training

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL = joblib.load(os.path.join(BASE_DIR, "model", "best_model.joblib"))
VECTORIZER = joblib.load(os.path.join(BASE_DIR, "model", "tfidf_vectorizer.joblib"))
META = joblib.load(os.path.join(BASE_DIR, "model", "metadata.joblib"))
LABELS = {int(k): v for k, v in META["labels"].items()}

MAX_CHARS = 1000

app = Flask(__name__)


def error(message, status):
    return jsonify({"success": False, "error": message}), status


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


@app.route("/")
def index():
    return render_template("index.html", model_name=META["best_model"])


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": META["best_model"]})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "text" not in data:
        return error("Request body must be JSON with a 'text' field.", 400)

    text = data["text"]
    if not isinstance(text, str):
        return error("'text' must be a string.", 400)
    text = text.strip()
    if not text:
        return error("Please enter some text.", 422)
    if len(text) > MAX_CHARS:
        return error(f"Text is too long (max {MAX_CHARS} characters).", 422)

    try:
        cleaned = preprocess(text)
        if not cleaned:
            return error("No meaningful words found in the text after cleaning "
                         "(only symbols, links, mentions or stopwords).", 422)
        features = VECTORIZER.transform([cleaned])
        scores = MODEL.decision_function(features)[0]
        pred_id = int(MODEL.classes_[int(np.argmax(scores))])
        probs = softmax(scores)
    except Exception as exc:  # unexpected failure inside the model pipeline
        app.logger.exception("Prediction failed")
        return error(f"Prediction failed: {exc}", 500)

    return jsonify({
        "success": True,
        "input": text,
        "preprocessed": cleaned,
        "prediction": LABELS[pred_id],
        "scores": {LABELS[int(c)]: round(float(p), 4) for c, p in zip(MODEL.classes_, probs)},
        "model": META["best_model"],
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
