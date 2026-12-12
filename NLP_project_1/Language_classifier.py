"""
Language_classifier.py - detects whether a text is Arabic or English.

Language_classifier_weights.pkl contains the FITTED character TF-IDF vectorizer and the classifier.
The same preprocess_language() used during training is applied here.
"""

import pickle
from pathlib import Path

import Preprocessing_pipeline as pp

MODEL_PATH = Path(__file__).resolve().parent / "Language_classifier_weights.pkl"
_model = None


def load_model():
    global _model
    if _model is None:
        with open(MODEL_PATH, "rb") as f:
            _model = pickle.load(f)
    return _model


def detect_language(text):
    """Return 'Arabic' or 'English'. Returns None if the text has no Arabic or English letters."""
    cleaned = pp.preprocess_language(text)
    if not cleaned:
        return None
    return str(load_model()["pipeline"].predict([cleaned])[0])


if __name__ == "__main__":
    print(detect_language("Hello"), detect_language("مرحبا"))
