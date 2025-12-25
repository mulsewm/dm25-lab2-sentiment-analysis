# FastAPI Demonstration

"""
Minimal FastAPI to serve the trained CNN sentiment model.
Prereqs:
  pip install fastapi uvicorn tensorflow
Files expected in the same directory:
  - cnn_sentiment_model/      (saved Keras model)
  - tokenizer.json            (saved tokenizer from the notebook)
"""

import re
import json
import uvicorn
import numpy as np
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel
from tensorflow import keras
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Paths
MODEL_PATH = Path("./cnn_sentiment_model")
TOKENIZER_PATH = Path("./tokenizer.json")
MAX_SEQ_LEN = 50  # must match the notebook setting

# Load model
loaded_cnn = keras.models.load_model(MODEL_PATH)

# Load tokenizer
if not TOKENIZER_PATH.exists():
    raise FileNotFoundError(
        "tokenizer.json not found..."
    )
with open(TOKENIZER_PATH, "r") as f:
    tokenizer = tokenizer_from_json(json.load(f))


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\\S+|www\\S+", "", text)
    text = re.sub(r"@[A-Za-z0-9_]+", "", text)
    text = re.sub(r"#[A-Za-z0-9_]+", "", text)
    text = re.sub(r"[^a-z\\s]", " ", text)
    text = re.sub(r"\\s+", " ", text).strip()
    return text


def preprocess_for_api(text: str):
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    pad = pad_sequences(seq, maxlen=MAX_SEQ_LEN, padding="post", truncating="post")
    return pad


app = FastAPI(title="Sentiment API (CNN)")


class PredictRequest(BaseModel):
    text: str


@app.post("/predict")
def predict(req: PredictRequest):
    pad = preprocess_for_api(req.text)
    prob = float(loaded_cnn.predict(pad)[0][0])
    label = "positive" if prob >= 0.5 else "negative"
    return {"label": label, "probability_positive": prob}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)

