"""
English_model.py - English sentiment inference (Positive / Negative).

English_model_weights.pkl contains the FITTED TF-IDF vectorizer and the trained classifier.
The same preprocess_english() used during training is applied here.
The IMDB data has only two classes, so this model never outputs Neutral.
"""

import pickle
from pathlib import Path

import Preprocessing_pipeline as pp

MODEL_PATH = Path(__file__).resolve().parent / "English_model_weights.pkl"
_model = None


def load_model():
    global _model
    if _model is None:
        with open(MODEL_PATH, "rb") as f:
            _model = pickle.load(f)
    return _model


def predict_english_sentiment(text):
    """Return 'Positive' or 'Negative'. Returns None if nothing is left after cleaning."""
    cleaned = pp.preprocess_english(text)
    if not cleaned:
        return None
    return str(load_model()["pipeline"].predict([cleaned])[0])


if __name__ == "__main__":
    print(predict_english_sentiment("It's a really good movie"))
