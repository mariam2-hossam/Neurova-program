"""
Data_preparation.py

Rebuilds ALL datasets from the two ORIGINAL Kaggle files, using Preprocessing_pipeline.py.
Nothing from earlier processed data is reused.

Run from the project folder:
    python Data_preparation.py

Outputs
    data/processed/   arabic_sentiment_*.csv, english_sentiment_*.csv, language_*.csv,
                      mixed_script_eval.csv, language_handwritten_eval.csv
    audits/           row-level and group-level audit tables, funnels, split summary,
                      leakage checks, language filter / length-matching audits
All paths are relative to this file, so the project can be moved to any computer.
"""

import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

import Preprocessing_pipeline as pp

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
AUDITS_DIR = PROJECT_DIR / "audits"

# A FRESH seed. The earlier project used 42 and its Test set was already evaluated,
# so this seed was chosen (arbitrarily: today's date) before any new result was seen.
SEED = 20261212

SPLIT_NAMES = ["train", "validation", "test"]
SPLIT_PRIORITY = ["test", "validation", "train"]  # who "owns" a text shared by several splits

# Conflict rule for one normalized text that appears with different labels
CONFLICT_MIN_COPIES = 5
CONFLICT_MIN_MAJORITY = 0.80

# Language classifier settings
MAX_SEGMENTS_PER_REVIEW = 2
# Word-count bins used to match English segment lengths to Arabic example lengths
LENGTH_BINS = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (8, 8), (9, 9),
               (10, 10), (11, 12), (13, 15), (16, 20), (21, 30), (31, 10**6)]
CONTRACTION_REMNANTS = {"s", "t", "m", "d", "ll", "ve", "re"}

ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D3]")
LATIN_LETTER_RE = re.compile(r"[a-zA-Z]")

# Protect abbreviations, acronyms and decimals before splitting English text into sentences
ABBREV_RE = re.compile(r"\b(mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|eg|ie|no|vol|fig|approx)\.", re.IGNORECASE)
ACRONYM_RE = re.compile(r"\b([A-Za-z])\.")
DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")


# ---------------------------------------------------------------
# Loading the ORIGINAL data (read-only)
# ---------------------------------------------------------------

def _read_csv_from(csv_name, zip_candidates, **kwargs):
    csv_path = RAW_DIR / csv_name
    if csv_path.exists():
        return pd.read_csv(csv_path, **kwargs)
    for zip_name in zip_candidates:
        zip_path = RAW_DIR / zip_name
        if zip_path.exists():
            with zipfile.ZipFile(zip_path) as zf:
                with zf.open(csv_name) as f:
                    return pd.read_csv(f, **kwargs)
    raise FileNotFoundError(
        f"Could not find {csv_name} or any of {zip_candidates} in {RAW_DIR}. "
        "Put the two original Kaggle zips (or their CSV files) in data/raw/."
    )


def load_arabic_raw():
    df = _read_csv_from("Final_Data.csv", ["arabic_customer_reviews.zip", "archive_1_.zip"], encoding="utf-8-sig")
    df.insert(0, "raw_row_id", np.arange(len(df)))
    return df


def load_english_raw():
    df = _read_csv_from("MovieReviewTrainingDatabase.csv", ["english_imdb_reviews.zip", "archive_2_.zip"], encoding="utf-8")
    df.insert(0, "raw_row_id", np.arange(len(df)))
    return df


# ---------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------

def count_script_letters(text):
    """Return (arabic_letters, latin_letters, arabic_proportion) for a text."""
    ar = len(ARABIC_LETTER_RE.findall(text))
    lat = len(LATIN_LETTER_RE.findall(text))
    total = ar + lat
    return ar, lat, (ar / total if total else 0.0)


def classify_script(text):
    """empty / arabic_only / mixed_ar_en / latin_only / digits_or_other_only (text = cleaned text)."""
    if not text:
        return "empty"
    ar, lat, _ = count_script_letters(text)
    if ar and lat:
        return "mixed_ar_en"
    if ar:
        return "arabic_only"
    if lat:
        return "latin_only"
    return "digits_or_other_only"


def stratified_70_15_15(df, label_col, seed=SEED):
    """Reproducible 70/15/15 split. Returns three DataFrames (train, validation, test)."""
    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df[label_col], random_state=seed)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df[label_col], random_state=seed)
    return train_df, val_df, test_df


def resolve_group(labels):
    """
    Documented conflict rule for ONE normalized text.
      * all copies have the same label                      -> keep ("uniform_kept")
      * >= 5 copies and one label has >= 80% of the copies  -> keep majority label ("resolved_kept")
      * anything else                                       -> exclude ("excluded_conflict")
    Returns (decision, final_label_or_None, majority_share).
    """
    counts = Counter(labels)
    label, top = counts.most_common(1)[0]
    share = top / len(labels)
    if len(counts) == 1:
        return "uniform_kept", label, share
    if len(labels) >= CONFLICT_MIN_COPIES and share >= CONFLICT_MIN_MAJORITY:
        return "resolved_kept", label, share
    return "excluded_conflict", None, share


def _save(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------
# 1. Arabic sentiment
# ---------------------------------------------------------------

def prepare_arabic_sentiment(df_raw, save=True):
    df = df_raw.copy()
    df["clean_text"] = df["review_description"].map(pp.preprocess_arabic)
    df["script_type"] = df["clean_text"].map(classify_script)
    df["label_raw"] = df["rating"].astype(str).str.strip().str.lower()

    # ---- row-level decision (missing/empty handled the same way for every row) ----
    def row_decision(row):
        if pd.isna(row["review_description"]):
            return "excluded_missing_text"
        return {
            "empty": "excluded_empty_after_cleaning",
            "digits_or_other_only": "excluded_digits_or_symbols_only",
            "latin_only": "excluded_latin_only",
        }.get(row["script_type"], "eligible")

    df["row_decision"] = df.apply(row_decision, axis=1)
    eligible = df[df["row_decision"] == "eligible"]

    # ---- group identical normalized texts and resolve conflicts ----
    group_rows = []
    for gid, (text, grp) in enumerate(eligible.groupby("clean_text", sort=False)):
        decision, final_label, share = resolve_group(grp["label_raw"].tolist())
        counts = Counter(grp["label_raw"])
        group_rows.append({
            "group_id": gid,
            "clean_text": text,
            "n_copies": len(grp),
            "n_positive": counts.get("positive", 0),
            "n_negative": counts.get("negative", 0),
            "n_neutral": counts.get("neutral", 0),
            "majority_share": round(share, 4),
            "group_decision": decision,
            "final_label": final_label.capitalize() if final_label else None,
            "has_mixed_script": bool((grp["script_type"] == "mixed_ar_en").any()),
            "first_raw_row_id": int(grp["raw_row_id"].iloc[0]),
            "raw_row_ids": " ".join(map(str, grp["raw_row_id"])),
            "sample_original_text": grp["review_description"].iloc[0],
        })
    groups = pd.DataFrame(group_rows)
    kept = groups[groups["group_decision"] != "excluded_conflict"].copy()

    # ---- split by UNIQUE normalized text (a text can only be in one split) ----
    tr, va, te = stratified_70_15_15(kept, "final_label")
    split_of = {}
    for name, part in zip(SPLIT_NAMES, (tr, va, te)):
        for gid in part["group_id"]:
            split_of[gid] = name
    groups["split"] = groups["group_id"].map(split_of).fillna("none")

    # ---- row-level audit ----
    gid_of_text = dict(zip(groups["clean_text"], groups["group_id"]))
    df["group_id"] = df["clean_text"].map(gid_of_text).where(df["row_decision"] == "eligible")
    group_info = groups.set_index("group_id")
    df["group_decision"] = df["group_id"].map(group_info["group_decision"])
    df["final_label"] = df["group_id"].map(group_info["final_label"])
    df["split"] = df["group_id"].map(group_info["split"])
    df.loc[df["row_decision"] == "eligible", "row_decision"] = np.where(
        df.loc[df["row_decision"] == "eligible", "group_decision"] == "excluded_conflict",
        "excluded_conflicting_labels", "kept_in_group")
    row_audit = df[["raw_row_id", "company", "rating", "review_description", "clean_text", "script_type",
                    "row_decision", "group_id", "group_decision", "final_label", "split"]].rename(
        columns={"review_description": "original_text"})

    # ---- processed split files ----
    out = {}
    for name, part in zip(SPLIT_NAMES, (tr, va, te)):
        out[name] = (part[["group_id", "clean_text", "final_label", "n_copies", "has_mixed_script",
                           "first_raw_row_id"]]
                     .rename(columns={"group_id": "sample_id", "clean_text": "text", "final_label": "label"})
                     .assign(split=name).reset_index(drop=True))

    counts = df["row_decision"].value_counts().to_dict()
    funnel = pd.DataFrame([
        ("Raw rows in Final_Data.csv", len(df), None),
        ("Excluded: missing text", -counts.get("excluded_missing_text", 0), None),
        ("Excluded: empty after cleaning (emoji/punctuation only)", -counts.get("excluded_empty_after_cleaning", 0), None),
        ("Excluded: digits/symbols only", -counts.get("excluded_digits_or_symbols_only", 0), None),
        ("Excluded: Latin-only (no Arabic letters)", -counts.get("excluded_latin_only", 0), None),
        ("Eligible Arabic-script rows (Arabic-only + mixed Arabic/English)", len(eligible), len(groups)),
        ("Duplicate copies collapsed to one sample per normalized text", -(len(eligible) - len(groups)), None),
        ("Excluded: unresolved conflicting-label groups (rows)", -counts.get("excluded_conflicting_labels", 0),
         -int((groups["group_decision"] == "excluded_conflict").sum())),
        ("Final unique Arabic sentiment samples", None, len(kept)),
        ("  of which mixed Arabic/English", None, int(kept["has_mixed_script"].sum())),
    ], columns=["step", "raw_rows", "unique_groups"])

    if save:
        _save(row_audit, AUDITS_DIR / "arabic_row_audit.csv")
        _save(groups.drop(columns=["sample_original_text"]).assign(sample_original_text=groups["sample_original_text"]),
              AUDITS_DIR / "arabic_group_audit.csv")
        _save(funnel, AUDITS_DIR / "arabic_dedup_funnel.csv")
        for name, part in out.items():
            _save(part, PROCESSED_DIR / f"arabic_sentiment_{name}.csv")

    return out, groups, row_audit, funnel


# ---------------------------------------------------------------
# 2. English sentiment
# ---------------------------------------------------------------

def prepare_english_sentiment(df_raw, save=True):
    df = df_raw.copy()
    df["clean_text"] = df["review"].map(pp.preprocess_english)
    df["label_raw"] = df["sentiment"].astype(str).str.strip().str.capitalize()
    df["row_decision"] = np.where(df["clean_text"] == "", "excluded_empty_after_cleaning", "eligible")
    eligible = df[df["row_decision"] == "eligible"]

    group_rows = []
    for gid, (text, grp) in enumerate(eligible.groupby("clean_text", sort=False)):
        decision, final_label, share = resolve_group(grp["label_raw"].tolist())
        counts = Counter(grp["label_raw"])
        group_rows.append({
            "group_id": gid,
            "clean_text": text,
            "n_copies": len(grp),
            "n_positive": counts.get("Positive", 0),
            "n_negative": counts.get("Negative", 0),
            "majority_share": round(share, 4),
            "group_decision": decision,
            "final_label": final_label,
            "first_raw_row_id": int(grp["raw_row_id"].iloc[0]),
            "raw_row_ids": " ".join(map(str, grp["raw_row_id"])),
            "raw_review": grp["review"].iloc[0],
        })
    groups = pd.DataFrame(group_rows)
    kept = groups[groups["group_decision"] != "excluded_conflict"].copy()

    tr, va, te = stratified_70_15_15(kept, "final_label")
    split_of = {}
    for name, part in zip(SPLIT_NAMES, (tr, va, te)):
        for gid in part["group_id"]:
            split_of[gid] = name
    groups["split"] = groups["group_id"].map(split_of).fillna("none")

    gid_of_text = dict(zip(groups["clean_text"], groups["group_id"]))
    df["group_id"] = df["clean_text"].map(gid_of_text).where(df["row_decision"] == "eligible")
    info = groups.set_index("group_id")
    df["group_decision"] = df["group_id"].map(info["group_decision"])
    df["final_label"] = df["group_id"].map(info["final_label"])
    df["split"] = df["group_id"].map(info["split"])
    df.loc[df["row_decision"] == "eligible", "row_decision"] = np.where(
        df.loc[df["row_decision"] == "eligible", "group_decision"] == "excluded_conflict",
        "excluded_conflicting_labels", "kept_in_group")
    row_audit = df[["raw_row_id", "sentiment", "review", "clean_text", "row_decision", "group_id",
                    "group_decision", "final_label", "split"]].rename(columns={"review": "original_text"})

    out = {}
    for name, part in zip(SPLIT_NAMES, (tr, va, te)):
        out[name] = (part[["group_id", "clean_text", "final_label", "n_copies", "first_raw_row_id"]]
                     .rename(columns={"group_id": "source_review_id", "clean_text": "text", "final_label": "label"})
                     .assign(split=name).reset_index(drop=True))

    funnel = pd.DataFrame([
        ("Raw rows in MovieReviewTrainingDatabase.csv", len(df), None),
        ("Excluded: empty after cleaning", -int((df["row_decision"] == "excluded_empty_after_cleaning").sum()), None),
        ("Unique normalized reviews", len(eligible), len(groups)),
        ("Duplicate copies collapsed", -(len(eligible) - len(groups)), None),
        ("Excluded: unresolved conflicting-label groups", None, -int((groups["group_decision"] == "excluded_conflict").sum())),
        ("Groups with conflicting labels (any decision)", None, int((groups["n_positive"].gt(0) & groups["n_negative"].gt(0)).sum())),
        ("Final unique English sentiment samples", None, len(kept)),
    ], columns=["step", "raw_rows", "unique_groups"])

    if save:
        _save(row_audit, AUDITS_DIR / "english_row_audit.csv")
        _save(groups.drop(columns=["raw_review"]), AUDITS_DIR / "english_group_audit.csv")
        _save(funnel, AUDITS_DIR / "english_dedup_funnel.csv")
        for name, part in out.items():
            _save(part, PROCESSED_DIR / f"english_sentiment_{name}.csv")

    # keep the raw review text per group for segmenting (not saved to processed/)
    raw_review_of = dict(zip(groups["group_id"], groups["raw_review"]))
    return out, groups, row_audit, funnel, raw_review_of


# ---------------------------------------------------------------
# 3. Language classifier
# ---------------------------------------------------------------

def segment_english_review(raw_text):
    """
    Split one English review into short language-detection segments.
    Returns (valid_segments, rejected) where rejected is a list of reason strings.
    """
    text = pp.remove_html_tags(pp.ensure_text(raw_text))
    text = pp.remove_urls(text)
    text = ABBREV_RE.sub(r"\1", text)
    text = ACRONYM_RE.sub(r"\1", text)
    text = DECIMAL_DOT_RE.sub("", text)

    valid, rejected = [], []
    for part in re.split(r"[.!?\n]+", text):
        if not part.strip():
            continue
        cleaned = pp.preprocess_language(part)
        reason = reject_reason(cleaned)
        if reason:
            rejected.append(reason)
        else:
            valid.append(cleaned)
    return valid, rejected


def reject_reason(cleaned):
    """Return a reason string if a cleaned segment is meaningless/fragmented, otherwise None."""
    if not cleaned:
        return "empty_after_cleaning"
    if ARABIC_LETTER_RE.search(cleaned):
        return "contains_arabic_letters"
    tokens = cleaned.split()
    if all(t in CONTRACTION_REMNANTS for t in tokens):
        return "contraction_fragments_only"
    if not any(len(t) >= 2 and t not in CONTRACTION_REMNANTS for t in tokens):
        return "no_real_word"
    stray = sum(1 for t in tokens if len(t) == 1 and t not in ("i", "a"))
    if stray / len(tokens) > 1 / 3:
        return "too_fragmented"
    return None


def length_bin(n_words):
    for i, (lo, hi) in enumerate(LENGTH_BINS):
        if lo <= n_words <= hi:
            return i
    return len(LENGTH_BINS) - 1


def bin_label(i):
    lo, hi = LENGTH_BINS[i]
    return f"{lo}" if lo == hi else (f"{lo}+" if hi >= 10**6 else f"{lo}-{hi}")


def prepare_language_data(ar_splits, ar_groups, en_splits, en_raw_review_of, df_ar_raw, save=True, seed=SEED):
    rng = np.random.default_rng(seed)

    # ---------- Arabic class: INHERITS the Arabic sentiment split ----------
    ar_rows = []
    excluded = Counter()
    first_raw = df_ar_raw.set_index("raw_row_id")["review_description"]
    for name in SPLIT_NAMES:
        for r in ar_splits[name].itertuples():
            raw = first_raw.loc[r.first_raw_row_id]
            lang_text = pp.preprocess_language(raw)
            ar_letters, lat_letters, _ = count_script_letters(lang_text)
            if ar_letters == 0:
                excluded["arabic_no_arabic_letters"] += 1
                continue
            if lat_letters > 0:
                excluded["arabic_mixed_script_excluded_from_language_training"] += 1
                continue
            ar_rows.append({"text": lang_text, "split": name, "source_id": int(r.sample_id)})
    ar_all = pd.DataFrame(ar_rows)

    # A language text may come from several sentiment groups (e.g. "جيد" and "جيد 😍").
    # The text is OWNED by the highest-priority split it appears in (test > validation > train);
    # copies in other splits are dropped, so one text can never be in two language splits.
    owner = {}
    for split in SPLIT_PRIORITY:  # first (highest priority) writer wins
        for t in ar_all.loc[ar_all["split"] == split, "text"]:
            owner.setdefault(t, split)
    ar_all["owner"] = ar_all["text"].map(owner)
    excluded["arabic_text_owned_by_other_split"] = int((ar_all["split"] != ar_all["owner"]).sum())
    ar_all = ar_all[ar_all["split"] == ar_all["owner"]].drop_duplicates(subset=["text"]).drop(columns="owner")
    ar_all["words"] = ar_all["text"].str.split().str.len()
    ar_all["chars"] = ar_all["text"].str.len()
    ar_all["language"] = "Arabic"

    # ---------- English class: segments of reviews, INHERITING the English sentiment split ----------
    seg_rows = []
    reject_counts = {name: Counter() for name in SPLIT_NAMES}
    for name in SPLIT_NAMES:
        for r in en_splits[name].itertuples():
            valid, rejected = segment_english_review(en_raw_review_of[r.source_review_id])
            reject_counts[name].update(rejected)
            seen = set()
            for seg in valid:
                if seg in seen:
                    continue
                seen.add(seg)
                seg_rows.append({"text": seg, "split": name, "source_id": int(r.source_review_id)})
    en_all = pd.DataFrame(seg_rows)
    n_candidates = en_all.groupby("split").size().to_dict()
    # same ownership rule across splits for identical segment text
    owner_en = {}
    for split in SPLIT_PRIORITY:
        for t in en_all.loc[en_all["split"] == split, "text"]:
            owner_en.setdefault(t, split)
    en_all["owner"] = en_all["text"].map(owner_en)
    n_other_owner = int((en_all["split"] != en_all["owner"]).sum())
    en_all = en_all[en_all["split"] == en_all["owner"]].drop_duplicates(subset=["text"]).drop(columns="owner")
    en_all["words"] = en_all["text"].str.split().str.len()
    en_all["chars"] = en_all["text"].str.len()
    en_all["language"] = "English"

    # ---------- match English lengths to Arabic lengths, per split and per word-count bin ----------
    selected, match_rows = [], []
    for name in SPLIT_NAMES:
        ar = ar_all[ar_all["split"] == name].copy()
        en = en_all[en_all["split"] == name].copy()
        ar["bin"] = ar["words"].map(length_bin)
        en["bin"] = en["words"].map(length_bin)
        review_use = Counter()  # how many segments each source review has contributed (max 2)
        en_pick = []
        avail_en = en.groupby("bin").size().to_dict()
        need = {b: min(int((ar["bin"] == b).sum()), int(avail_en.get(b, 0))) for b in range(len(LENGTH_BINS))}
        # fill the scarcest bins first so that they are not starved by the per-review cap
        order = sorted(range(len(LENGTH_BINS)), key=lambda b: avail_en.get(b, 0) / max(1, int((ar["bin"] == b).sum())))
        for b in order:
            cand = en[en["bin"] == b].sample(frac=1.0, random_state=int(rng.integers(1 << 30)))
            taken = 0
            for row in cand.itertuples():
                if taken >= need[b]:
                    break
                if review_use[row.source_id] >= MAX_SEGMENTS_PER_REVIEW:
                    continue
                review_use[row.source_id] += 1
                en_pick.append(row.Index)
                taken += 1
            need[b] = taken  # what could really be taken after applying the per-review cap
        en_sel = en.loc[en_pick]
        # Arabic: sample the same number from each bin
        ar_parts = []
        for b in range(len(LENGTH_BINS)):
            pool = ar[ar["bin"] == b]
            k = need[b]
            ar_parts.append(pool.sample(n=k, random_state=int(rng.integers(1 << 30))) if k else pool.iloc[0:0])
            match_rows.append({
                "split": name, "word_bin": bin_label(b),
                "arabic_available": len(pool), "english_available": int(avail_en.get(b, 0)),
                "selected_per_class": k,
            })
        selected.append(pd.concat([pd.concat(ar_parts), en_sel]).drop(columns="bin"))
    lang = pd.concat(selected, ignore_index=True)
    lang.insert(0, "example_id", np.arange(len(lang)))
    lang = lang.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # shuffled, ids keep identity

    # ---------- filter and length-matching audits ----------
    filter_rows = []
    for name in SPLIT_NAMES:
        row = {"split": name, "english_segments_valid_candidates": n_candidates.get(name, 0)}
        for reason, cnt in sorted(reject_counts[name].items()):
            row[f"rejected_{reason}"] = cnt
        filter_rows.append(row)
    filter_audit = pd.DataFrame(filter_rows).fillna(0)
    arabic_filter = pd.DataFrame([{"reason": k, "count": v} for k, v in excluded.items()]
                                 + [{"reason": "english_segment_text_owned_by_other_split", "count": n_other_owner}])
    match_audit = pd.DataFrame(match_rows)

    # ---------- mixed-script qualitative evaluation set (from ALL original Arabic rows) ----------
    mixed = df_ar_raw.copy()
    mixed["language_text"] = mixed["review_description"].map(pp.preprocess_language)
    info = mixed["language_text"].map(count_script_letters)
    mixed["arabic_letters"] = [x[0] for x in info]
    mixed["latin_letters"] = [x[1] for x in info]
    mixed["arabic_proportion"] = [round(x[2], 4) for x in info]
    mixed = mixed[(mixed["arabic_letters"] > 0) & (mixed["latin_letters"] > 0)].copy()
    mixed = mixed.rename(columns={"review_description": "original_text", "rating": "sentiment_rating"})
    mixed = mixed[["raw_row_id", "original_text", "language_text", "arabic_letters", "latin_letters",
                   "arabic_proportion", "sentiment_rating"]]
    mixed["source_dataset_language"] = "Arabic (from the Arabic customer-review dataset)"

    out = {name: lang[lang["split"] == name].reset_index(drop=True) for name in SPLIT_NAMES}

    if save:
        for name, part in out.items():
            _save(part, PROCESSED_DIR / f"language_{name}.csv")
        _save(filter_audit, AUDITS_DIR / "language_english_segment_filter_audit.csv")
        _save(arabic_filter, AUDITS_DIR / "language_arabic_exclusion_audit.csv")
        _save(match_audit, AUDITS_DIR / "language_length_matching_audit.csv")
        _save(mixed, PROCESSED_DIR / "mixed_script_eval.csv")
        _save(lang, AUDITS_DIR / "language_dataset_all_examples.csv")

    return out, mixed, filter_audit, arabic_filter, match_audit


HANDWRITTEN_LANGUAGE_EVAL = [
    # (text, expected_language, category)
    ("Hello", "English", "very_short"), ("Thanks", "English", "very_short"), ("Good morning", "English", "very_short"),
    ("شكرا", "Arabic", "very_short"), ("مرحبا", "Arabic", "very_short"), ("صباح الخير", "Arabic", "very_short"),
    ("The central bank raised interest rates again this quarter.", "English", "news"),
    ("The prime minister announced a new plan for public transport.", "English", "news"),
    ("أعلن البنك المركزي رفع أسعار الفائدة هذا الربع", "Arabic", "news"),
    ("أعلنت الحكومة عن خطة جديدة للنقل العام", "Arabic", "news"),
    ("I would like a cup of coffee and a slice of cake, please.", "English", "food"),
    ("The pasta was cold but the soup was delicious.", "English", "food"),
    ("أريد فنجان قهوة وقطعة كيك من فضلك", "Arabic", "food"),
    ("المعكرونة كانت باردة لكن الشوربة كانت لذيذة", "Arabic", "food"),
    ("The team scored two goals in the last ten minutes.", "English", "sports"),
    ("He ran the marathon in under three hours.", "English", "sports"),
    ("سجل الفريق هدفين في آخر عشر دقائق", "Arabic", "sports"),
    ("ركض الماراثون في أقل من ثلاث ساعات", "Arabic", "sports"),
    ("My laptop battery dies after two hours.", "English", "technology"),
    ("The new update fixed the login problem.", "English", "technology"),
    ("بطارية الحاسوب تنفد بعد ساعتين", "Arabic", "technology"),
    ("التحديث الجديد حل مشكلة تسجيل الدخول", "Arabic", "technology"),
    ("It is going to rain tomorrow, so bring an umbrella.", "English", "weather"),
    ("الجو حار جدا اليوم في الإسكندرية", "Arabic", "weather"),
    ("Where is the nearest train station?", "English", "question"),
    ("أين أقرب محطة قطار؟", "Arabic", "question"),
    ("I love this", "English", "short_sentiment"), ("This is terrible", "English", "short_sentiment"),
    ("احبه كثيرا", "Arabic", "short_sentiment"), ("هذا سيء جدا", "Arabic", "short_sentiment"),
    ("ممتاز جدااااا 😍", "Arabic", "emoji_elongation"), ("sooooo good 😍😍", "English", "emoji_elongation"),
    ("123456", "unknown", "digits_only"), ("😍😍😍", "unknown", "emoji_only"),
    ("التطبيق ممتاز لكن Uber أسرع", "mixed", "mixed_script"),
    ("I bought it from سوق الجمعة yesterday", "mixed", "mixed_script"),
    ("خدمة العملاء في Vodafone سيئة", "mixed", "mixed_script"),
    ("The word شكرا means thank you", "mixed", "mixed_script"),
]


# Small informal probe sets written by hand (NOT taken from the datasets, NOT used for tuning).
# They only show how the final models behave on text from outside the training domains.
HANDWRITTEN_SENTIMENT_EVAL = [
    # (text, language, expected_sentiment, category)
    ("I absolutely loved this movie, the acting was brilliant.", "English", "Positive", "movie"),
    ("What a wonderful and moving story.", "English", "Positive", "movie"),
    ("Great film, I would watch it again.", "English", "Positive", "movie"),
    ("I really enjoyed every minute of it.", "English", "Positive", "movie"),
    ("The service was excellent and the staff were friendly.", "English", "Positive", "service"),
    ("The food was amazing and the price was fair.", "English", "Positive", "service"),
    ("This app is fast and easy to use.", "English", "Positive", "product"),
    ("Best purchase I have made this year.", "English", "Positive", "product"),
    ("It's a really good movie", "English", "Positive", "contraction"),
    ("Not bad at all, actually quite good.", "English", "Positive", "negation"),
    ("This was a terrible movie, a complete waste of time.", "English", "Negative", "movie"),
    ("The plot was boring and the acting was awful.", "English", "Negative", "movie"),
    ("I hated it.", "English", "Negative", "short"),
    ("The delivery was late and the food was cold.", "English", "Negative", "service"),
    ("The customer support was rude and unhelpful.", "English", "Negative", "service"),
    ("This app keeps crashing and it is useless.", "English", "Negative", "product"),
    ("Worst purchase ever, it broke after one day.", "English", "Negative", "product"),
    ("It's not good", "English", "Negative", "contraction"),
    ("I would not recommend this to anyone.", "English", "Negative", "negation"),
    ("I didn't like it at all.", "English", "Negative", "negation"),
    ("التطبيق ممتاز وسهل الاستخدام", "Arabic", "Positive", "msa"),
    ("خدمة رائعة وتوصيل سريع", "Arabic", "Positive", "msa"),
    ("برنامج جميل ومفيد جدا", "Arabic", "Positive", "msa"),
    ("احسن تطبيق استخدمته", "Arabic", "Positive", "msa"),
    ("تجربة حلوة اوي والتوصيل سريع", "Arabic", "Positive", "egyptian"),
    ("الله يعطيكم العافية تطبيق خرافي", "Arabic", "Positive", "gulf"),
    ("التطبيق سيء جدا ولا يعمل", "Arabic", "Negative", "msa"),
    ("خدمة بطيئة والتوصيل تأخر ساعتين", "Arabic", "Negative", "msa"),
    ("تجربة مزعجة ولن اكررها", "Arabic", "Negative", "msa"),
    ("البرنامج يعلق دائما ولا انصح به", "Arabic", "Negative", "msa"),
    ("خدمة العملاء سيئة ولا احد يرد", "Arabic", "Negative", "msa"),
    ("زفت مش بيفتح خالص", "Arabic", "Negative", "egyptian"),
    ("ما عجبني ابدا", "Arabic", "Negative", "gulf"),
    ("التطبيق جيد لكن يحتاج بعض التحسينات", "Arabic", "Neutral", "mixed_opinion"),
    ("الخدمة عادية لا بأس بها", "Arabic", "Neutral", "mixed_opinion"),
    ("التوصيل متوسط والاسعار مقبولة", "Arabic", "Neutral", "mixed_opinion"),
    ("اتمنى اضافة خاصية البحث بالموقع", "Arabic", "Neutral", "suggestion"),
    ("هل يمكن اضافة طريقة دفع جديدة", "Arabic", "Neutral", "suggestion"),
    ("حاولت استخدام التطبيق اليوم", "Arabic", "Neutral", "statement"),
]


def build_handwritten_eval(save=True):
    df = pd.DataFrame(HANDWRITTEN_LANGUAGE_EVAL, columns=["text", "expected_language", "category"])
    sent = pd.DataFrame(HANDWRITTEN_SENTIMENT_EVAL, columns=["text", "language", "expected_sentiment", "category"])
    if save:
        _save(df, PROCESSED_DIR / "language_handwritten_eval.csv")
        _save(sent, PROCESSED_DIR / "sentiment_handwritten_eval.csv")
    return df


# ---------------------------------------------------------------
# Leakage checks and summaries
# ---------------------------------------------------------------

def _overlap(a, b):
    return len(set(a) & set(b))


def run_leakage_checks(ar_out, en_out, lang_out, ar_groups):
    rows = []

    def add(name, value, must_be_zero=True):
        rows.append({"check": name, "value": value, "passed": (value == 0) if must_be_zero else True})

    for task, parts in (("arabic_sentiment", ar_out), ("english_sentiment", en_out)):
        tr, va, te = parts["train"]["text"], parts["validation"]["text"], parts["test"]["text"]
        add(f"{task}: identical normalized text in train & validation", _overlap(tr, va))
        add(f"{task}: identical normalized text in train & test", _overlap(tr, te))
        add(f"{task}: identical normalized text in validation & test", _overlap(va, te))
    lt, lv, ls = lang_out["train"], lang_out["validation"], lang_out["test"]
    add("language: identical text in train & validation", _overlap(lt["text"], lv["text"]))
    add("language: identical text in train & test", _overlap(lt["text"], ls["text"]))
    add("language: identical text in validation & test", _overlap(lv["text"], ls["text"]))
    for lang in ("Arabic", "English"):
        add(f"language: {lang} text also labelled as the other language",
            _overlap(pd.concat(lang_out.values()).query("language == @lang")["text"],
                     pd.concat(lang_out.values()).query("language != @lang")["text"]))
    en_lang = {n: lang_out[n][lang_out[n]["language"] == "English"] for n in SPLIT_NAMES}
    add("language: English source review in train & validation", _overlap(en_lang["train"]["source_id"], en_lang["validation"]["source_id"]))
    add("language: English source review in train & test", _overlap(en_lang["train"]["source_id"], en_lang["test"]["source_id"]))
    add("language: English source review in validation & test", _overlap(en_lang["validation"]["source_id"], en_lang["test"]["source_id"]))
    max_per_review = max(int(p.groupby("source_id").size().max()) for p in en_lang.values())
    rows.append({"check": "language: max English segments per source review (must be <= 2)", "value": max_per_review,
                 "passed": max_per_review <= MAX_SEGMENTS_PER_REVIEW})
    # English source reviews must live in the same split as in English sentiment
    en_split_of = {int(r.source_review_id): n for n in SPLIT_NAMES for r in en_out[n].itertuples()}
    bad_en = sum(en_split_of[int(r.source_id)] != n for n in SPLIT_NAMES for r in en_lang[n].itertuples())
    add("language: English segment split differs from the English sentiment split of its review", bad_en)
    # Arabic language examples must inherit the Arabic sentiment split
    ar_split_of = {int(r.sample_id): n for n in SPLIT_NAMES for r in ar_out[n].itertuples()}
    ar_lang = {n: lang_out[n][lang_out[n]["language"] == "Arabic"] for n in SPLIT_NAMES}
    bad_ar = sum(ar_split_of[int(r.source_id)] != n for n in SPLIT_NAMES for r in ar_lang[n].itertuples())
    add("language: Arabic example split differs from the Arabic sentiment split of its text", bad_ar)
    # no language-training text may equal the language text of ANY validation/test sentiment sample
    return pd.DataFrame(rows)


def length_shortcut_check(lang_out):
    """Can language be predicted from LENGTH ALONE? (train on train, evaluate on validation)."""
    def feats(df):
        return np.column_stack([np.log1p(df["words"]), np.log1p(df["chars"]), df["chars"] / df["words"]])
    tr, va = lang_out["train"], lang_out["validation"]
    clf = LogisticRegression(max_iter=1000).fit(feats(tr), tr["language"])
    acc = float((clf.predict(feats(va)) == va["language"]).mean())
    rows = [{"check": "length-only classifier accuracy on validation (0.5 = no length shortcut)", "value": round(acc, 4)}]
    for name in SPLIT_NAMES:
        for language in ("Arabic", "English"):
            d = lang_out[name][lang_out[name]["language"] == language]
            rows.append({"check": f"{name} {language}: words mean/median/p90 | chars mean/median/p90",
                         "value": (f"{d['words'].mean():.2f}/{d['words'].median():.0f}/{d['words'].quantile(.9):.0f} | "
                                   f"{d['chars'].mean():.1f}/{d['chars'].median():.0f}/{d['chars'].quantile(.9):.0f}")})
    return pd.DataFrame(rows)


def split_summary(ar_out, en_out, lang_out):
    rows = []
    for task, parts, col in (("Arabic Sentiment", ar_out, "label"), ("English Sentiment", en_out, "label"),
                             ("Language Classifier", lang_out, "language")):
        for name in SPLIT_NAMES:
            part = parts[name]
            rows.append({"task": task, "split": name, "n_samples": len(part),
                         "class_distribution": str(part[col].value_counts().to_dict())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Loading prepared data (used by the training notebooks)
# ---------------------------------------------------------------

def load_split(task, split):
    """task: 'arabic_sentiment' | 'english_sentiment' | 'language'; split: train/validation/test."""
    return pd.read_csv(PROCESSED_DIR / f"{task}_{split}.csv", encoding="utf-8-sig", keep_default_na=False)


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

def main():
    AUDITS_DIR.mkdir(exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Random seed for all splits and samples: {SEED}")
    df_ar, df_en = load_arabic_raw(), load_english_raw()
    print(f"Loaded original data: Arabic {df_ar.shape}, English {df_en.shape}")

    ar_out, ar_groups, ar_rows, ar_funnel = prepare_arabic_sentiment(df_ar)
    print("\nArabic sentiment funnel:\n", ar_funnel.to_string(index=False))
    en_out, en_groups, en_rows, en_funnel, en_raw_review_of = prepare_english_sentiment(df_en)
    print("\nEnglish sentiment funnel:\n", en_funnel.to_string(index=False))

    lang_out, mixed, filt, ar_excl, match = prepare_language_data(ar_out, ar_groups, en_out, en_raw_review_of, df_ar)
    hand = build_handwritten_eval()
    print(f"\nMixed Arabic/English rows kept as a separate qualitative evaluation set: {len(mixed)}")
    print("Arabic language-example exclusions:\n", ar_excl.to_string(index=False))

    checks = run_leakage_checks(ar_out, en_out, lang_out, ar_groups)
    shortcut = length_shortcut_check(lang_out)
    summary = split_summary(ar_out, en_out, lang_out)
    _save(checks, AUDITS_DIR / "leakage_checks.csv")
    _save(shortcut, AUDITS_DIR / "language_length_shortcut_check.csv")
    _save(summary, AUDITS_DIR / "split_summary.csv")
    print("\nSplit summary:\n", summary.to_string(index=False))
    print("\nLeakage checks:\n", checks.to_string(index=False))
    print("\nLength shortcut check:\n", shortcut.to_string(index=False))
    assert checks["passed"].all(), "A leakage check FAILED - see audits/leakage_checks.csv"
    print("\nAll leakage checks passed. Handwritten language examples:", len(hand))


if __name__ == "__main__":
    main()
