"""Inference server for the Millennial Budget Assistant transaction classifier.

SageMaker runs this container with `docker run <image> serve`, copies model.tar.gz from S3 into
/opt/ml/model, and sends traffic to port 8080:
    GET  /ping         health check (must answer 200 within 2 s once the model is loaded)
    POST /invocations  predictions

Same idea as the Flask movie-review app in Python Machine Learning ch. 9: load the saved
vectorizer and classifier once at startup, clean the input exactly as in training, predict, and
return a structured response.
"""
import json
import os
import re
import sys
import time

import joblib
import numpy as np
from flask import Flask, Response, request

MODEL_DIR = os.environ.get("MODEL_DIR", "/opt/ml/model")
THRESHOLD = float(os.environ.get("THRESHOLD", "0.8"))      # below this, ask the user ("needs review")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "local")    # set by the deploy step (git commit)
MAX_BATCH = 100                                             # reject oversized requests

app = Flask(__name__)


def clean_text(s):
    """Identical to the Week 4/5 training notebooks. The model expects this exact cleaning."""
    s = str(s).lower()
    s = re.sub(r"\d+", " ", s)
    s = re.sub(r"[^\w\s&]", " ", s)
    s = s.replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


def log(event, **fields):
    """One JSON line per event on stdout. SageMaker ships stdout to CloudWatch Logs.
    The raw transaction text is never logged, only the outcome."""
    print(json.dumps({"event": event, **fields}), flush=True)


# Load once, at startup (loading per request is the slow-response bug from the Week 6 lecture).
vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))
model = joblib.load(os.path.join(MODEL_DIR, "logreg_final.joblib"))
feature_names = np.array(vectorizer.get_feature_names_out())
is_word_feature = np.char.startswith(feature_names.astype(str), "word__")
log("model_loaded", model_dir=MODEL_DIR, features=int(len(feature_names)),
    classes=list(map(str, model.classes_)), threshold=THRESHOLD, model_version=MODEL_VERSION)


def predict(texts):
    cleaned = [clean_text(t) for t in texts]
    X = vectorizer.transform(cleaned)
    proba = model.predict_proba(X)
    results = []
    for i, text in enumerate(texts):
        ci = int(proba[i].argmax())
        conf = float(proba[i, ci])
        row = X.getrow(i)
        contrib = row.data * model.coef_[ci][row.indices]
        # Show users whole-word reasons only (Week 5 finding: character pieces like 'rbu' mean
        # little to a person). Character features still count toward the prediction.
        words = [(feature_names[j].split("__", 1)[1], float(c))
                 for j, c in zip(row.indices, contrib) if is_word_feature[j] and c > 0]
        words.sort(key=lambda w: -w[1])
        results.append({
            "input": text,
            "category": str(model.classes_[ci]),
            "confidence": round(conf, 4),
            "needs_review": conf < THRESHOLD,
            "top_words": [{"word": w, "weight": round(c, 3)} for w, c in words[:3]],
        })
    return results


@app.get("/ping")
def ping():
    try:
        predict(["starbucks"])          # proves the whole inference path works, not just the process
        return Response(status=200)
    except Exception as exc:            # a non-200 tells SageMaker to replace this container
        log("ping_failed", error=str(exc))
        return Response(status=503)


@app.post("/invocations")
def invocations():
    start = time.perf_counter()
    if request.content_type and request.content_type.startswith("text/plain"):
        texts = [line for line in request.get_data(as_text=True).splitlines() if line.strip()]
    else:
        body = request.get_json(silent=True) or {}
        texts = body.get("instances") or ([body["text"]] if "text" in body else [])
    if not texts or not all(isinstance(t, str) and t.strip() for t in texts):
        return Response(json.dumps({"error": 'Send {"text": "..."} or {"instances": ["...", ...]} '
                                             "with non-empty strings."}),
                        status=400, mimetype="application/json")
    if len(texts) > MAX_BATCH:
        return Response(json.dumps({"error": f"At most {MAX_BATCH} descriptions per request."}),
                        status=400, mimetype="application/json")

    results = predict(texts)
    ms = round((time.perf_counter() - start) * 1000, 2)
    for r in results:
        log("prediction", category=r["category"], confidence=r["confidence"],
            review=int(r["needs_review"]), model_version=MODEL_VERSION)
    log("request", n=len(texts), latency_ms=ms, model_version=MODEL_VERSION)
    return Response(json.dumps({"model_version": MODEL_VERSION, "threshold": THRESHOLD,
                                "predictions": results}),
                    status=200, mimetype="application/json")


if __name__ == "__main__":                      # local run without Docker: python app/serve.py
    app.run(host="0.0.0.0", port=8080)
