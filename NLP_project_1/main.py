"""
main.py - the complete prediction pipeline.

    text -> language classifier -> (Arabic sentiment model | English sentiment model)

Usage
    python main.py                      interactive: type a text, press Enter (empty line to quit)
    python main.py --text "I loved it"  analyze one text and exit

The result contains exactly three fields: User Text, Language, Sentiment Classification.
The User Text is the ORIGINAL input (never the cleaned text).
"""

import argparse
import sys

from Language_classifier import detect_language
from Arabic_model import predict_arabic_sentiment
from English_model import predict_english_sentiment

EMPTY_MESSAGE = "Please enter some text."
UNSUPPORTED_MESSAGE = "The text has no Arabic or English letters, so the language cannot be detected."


def analyze_text(user_text):
    """
    Returns a dict. On success: {"user_text", "language", "sentiment"}.
    On empty / invalid input: {"error": "<message>"}  (no sentiment is invented).
    """
    if not isinstance(user_text, str):
        return {"error": "Invalid input: the text must be a string."}
    if not user_text.strip():
        return {"error": EMPTY_MESSAGE}

    language = detect_language(user_text)
    if language is None:
        return {"error": UNSUPPORTED_MESSAGE}

    if language == "Arabic":
        sentiment = predict_arabic_sentiment(user_text)
    else:
        sentiment = predict_english_sentiment(user_text)
    if sentiment is None:
        return {"error": UNSUPPORTED_MESSAGE}
    return {"user_text": user_text, "language": language, "sentiment": sentiment}


def format_result(result):
    if "error" in result:
        return result["error"]
    return (f"User Text: {result['user_text']}\n"
            f"Language: {result['language']}\n"
            f"Sentiment Classification: {result['sentiment']}")


def _configure_console():
    # Make Arabic text printable on Windows consoles
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass


def main():
    _configure_console()
    parser = argparse.ArgumentParser(description="Multilingual sentiment analysis (Arabic / English)")
    parser.add_argument("--text", help="analyze this text and exit")
    args = parser.parse_args()
    if args.text is not None:
        print(format_result(analyze_text(args.text)))
        return
    print("Multilingual Sentiment Analysis. Type a text (Arabic or English). Empty line to quit.")
    while True:
        try:
            text = input("\n> ")
        except EOFError:
            break
        if not text.strip():
            break
        print(format_result(analyze_text(text)))


if __name__ == "__main__":
    main()
