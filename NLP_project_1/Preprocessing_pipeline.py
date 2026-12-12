"""
Preprocessing_pipeline.py

Text cleaning functions shared by the training notebooks and the prediction code.
Every public preprocessing function takes one input value and returns one cleaned string.
Missing or invalid values (None, NaN, pandas NA/NaT, bytes, lists, ...) are safely converted to an empty string "".
"""

import math
import numbers
import re
import unicodedata

# ---------------------------------------------------------------
# Patterns and tables used by the functions below
# ---------------------------------------------------------------

URL_PATTERN = r"https?://\S+|www\.\S+"

# A tag starts with "<" followed by a letter or "/" + letter, e.g. <i>, </i>, <br />
HTML_TAG_PATTERN = r"</?[a-zA-Z][^>]*>"

# Arabic diacritics (fatha, damma, kasra, shadda, sukun, ...) and the small superscript alef
ARABIC_DIACRITICS = "[\u064B-\u0652\u0670]"

# Tatweel is the stretching character used to elongate words: ـ
TATWEEL = "\u0640"

# Unicode blocks that contain most emojis and symbols, plus keycap emoji sequences (e.g. 1️⃣)
EMOJI_RANGES = "\U0001F000-\U0001FAFF\u2300-\u23FF\u2600-\u27BF\u2B00-\u2BFF"
KEYCAP_EMOJI_PATTERN = r"[0-9#*]\ufe0f?\u20e3"

# Translation tables: each character on the left is replaced by the one on the right
ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
ALEF_VARIANTS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا"})
APOSTROPHES = str.maketrans({"´": "'", "`": "'", "’": "'", "‘": "'"})

# English contractions. Order matters: the special cases must come first.
CONTRACTIONS = [
    (r"\bwon't\b", "will not"),
    (r"\bcan't\b", "can not"),
    (r"\bshan't\b", "shall not"),
    (r"\bain't\b", "is not"),
    (r"(?<=\w)n't\b", " not"),
    (r"(?<=\w)'re\b", " are"),
    (r"(?<=\w)'ve\b", " have"),
    (r"(?<=\w)'ll\b", " will"),
    (r"(?<=\w)'m\b", " am"),
    (r"(?<=\w)'d\b", " would"),
    # "'s" is ambiguous: "it's" = "it is" but "john's car" is a possessive.
    # Expand it only after words where it almost always means "is"; drop it elsewhere.
    (r"\blet's\b", "let us"),
    (r"\b(it|he|she|that|there|here|what|who|where|how|when|why)'s\b", r"\1 is"),
    (r"(?<=\w)'s\b", ""),
]


# ---------------------------------------------------------------
# Small helper functions
# ---------------------------------------------------------------

def ensure_text(text):
    # Convert missing values (None, float/NumPy NaN, pandas NA/NaT) to "".
    # Return plain strings as-is, convert numbers to str, and treat other types as invalid ("").
    if text is None:
        return ""
    if isinstance(text, str):
        return text
    try:
        if math.isnan(text):
            return ""
    except TypeError:
        pass
    if type(text).__name__ in ("NAType", "NaTType"):
        return ""
    # Numbers (e.g. a pandas column that was read as int) are turned into text.
    # Anything else (bytes, lists, dicts, other objects) is not valid text -> "".
    if isinstance(text, numbers.Number):
        return str(text)
    return ""


def remove_urls(text):
    return re.sub(URL_PATTERN, " ", text)


def remove_html_tags(text):
    return re.sub(HTML_TAG_PATTERN, " ", text)


def remove_emojis(text):
    # Remove keycap emojis first, then emoji/symbol blocks and joiner/variation characters.
    # Replace with a space so attached words (e.g. amazing😍movie) stay separate.
    text = re.sub(KEYCAP_EMOJI_PATTERN, " ", text)
    return re.sub("[" + EMOJI_RANGES + "\u200d\ufe0e\ufe0f\u20e3]", " ", text)


def normalize_accents(text):
    # Decompose accented characters into base letter + combining mark (NFD),
    # then drop combining marks (category "Mn") so café -> cafe, naïve -> naive.
    text = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def collapse_spaces(text):
    # many spaces/tabs/newlines -> one space, and trim the ends
    return re.sub(r"\s+", " ", text).strip()


def collapse_repeated_letters(text):
    # A letter repeated 3 or more times becomes 2 repetitions.
    # [^\W\d_] means "a letter" (not a digit, not "_"), so numbers like 1000 are safe.
    return re.sub(r"([^\W\d_])\1{2,}", r"\1\1", text)


# ---------------------------------------------------------------
# Arabic
# ---------------------------------------------------------------

def light_clean_arabic(text):
    # Used for the conflicting-label check and as the first step of the Arabic pipelines.
    text = ensure_text(text)
    text = text.lower()                       # only affects Latin letters
    text = re.sub(ARABIC_DIACRITICS, "", text)
    text = text.replace(TATWEEL, "")
    return collapse_spaces(text)


def keep_letters_and_digits(text):
    # 1) replace everything that is not a letter, digit, or space with a space
    text = re.sub(r"[^\w\s]", " ", text)
    # 2) "_" counts as a word character in regex, so remove it separately
    return text.replace("_", " ")


def preprocess_arabic(text):
    text = light_clean_arabic(text)
    text = remove_html_tags(text)             # remove tags before URLs so <a href="http...">text</a> keeps text
    text = remove_urls(text)
    text = remove_emojis(text)
    text = text.translate(ARABIC_INDIC_DIGITS)
    text = text.translate(ALEF_VARIANTS)
    text = collapse_repeated_letters(text)
    text = keep_letters_and_digits(text)
    return collapse_spaces(text)


# ---------------------------------------------------------------
# English
# ---------------------------------------------------------------

def expand_contractions(text):
    for pattern, replacement in CONTRACTIONS:
        text = re.sub(pattern, replacement, text)
    return text


def preprocess_english(text):
    text = ensure_text(text)
    text = text.lower()
    text = remove_html_tags(text)             # remove tags before URLs so <a href="http...">text</a> keeps text
    text = remove_urls(text)
    text = remove_emojis(text)
    text = normalize_accents(text)            # must happen BEFORE character filtering
    text = text.translate(APOSTROPHES)        # make all apostrophes the same character
    text = expand_contractions(text)          # must happen BEFORE punctuation is removed
    text = collapse_repeated_letters(text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)  # keep only letters, digits, spaces
    return collapse_spaces(text)


# ---------------------------------------------------------------
# Language detection
# ---------------------------------------------------------------

def preprocess_language(text):
    text = light_clean_arabic(text)
    text = remove_html_tags(text)
    text = remove_urls(text)
    text = remove_emojis(text)
    # keep only English letters and Arabic letters (plus spaces)
    text = re.sub("[^a-z\u0621-\u064A\u0671-\u06D3\\s]", " ", text)
    return collapse_spaces(text)
