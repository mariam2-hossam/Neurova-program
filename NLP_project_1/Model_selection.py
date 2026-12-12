"""
Model_selection.py

Helpers used by the three training notebooks:
  * building TF-IDF vectorizers from a small config dict
  * metrics (accuracy, macro-F1, per-class precision/recall/F1, confusion matrix)
  * the paired-bootstrap comparison and the documented selection rule
  * saving / loading the final model files

Selection is ALWAYS done on Train -> Validation. The Test set is used only once,
at the very end of each notebook, after the final configuration has been frozen.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion, Pipeline

from Data_preparation import SEED

PROJECT_DIR = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_DIR / "reports"

# ---------------------------------------------------------------
# Paired-bootstrap rule (documented once, used everywhere)
# ---------------------------------------------------------------
N_BOOTSTRAP = 2000       # bootstrap resamples of the VALIDATION rows
CI_LEVEL = 95            # percentile confidence interval
BOOTSTRAP_METRIC = "macro_f1"


# ---------------------------------------------------------------
# Vectorizers
# ---------------------------------------------------------------

def make_vectorizer(spec):
    """
    spec examples
      {"kind": "word", "ngram": (1, 2), "token_pattern": r"(?u)\\b\\w+\\b", "sublinear": True, "min_df": 3}
      {"kind": "char", "ngram": (3, 5), "sublinear": True}
      {"kind": "union", "parts": [spec1, spec2]}
    """
    if spec["kind"] == "union":
        return FeatureUnion([(f"part{i}", make_vectorizer(p)) for i, p in enumerate(spec["parts"])])
    params = {"ngram_range": tuple(spec["ngram"]), "sublinear_tf": spec.get("sublinear", False),
              "min_df": spec.get("min_df", 1)}
    if spec["kind"] == "char":
        params["analyzer"] = "char_wb"
    else:
        params["token_pattern"] = spec.get("token_pattern", r"(?u)\b\w+\b")
    return TfidfVectorizer(**params)


# ---------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------

def evaluate(y_true, y_pred, labels):
    """Accuracy, macro-F1 and per-class precision / recall / F1 / support."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    result = {"accuracy": float(accuracy_score(y_true, y_pred)), "macro_f1": float(np.mean(f)),
              "macro_precision": float(np.mean(p)), "macro_recall": float(np.mean(r))}
    for i, lab in enumerate(labels):
        result[f"precision_{lab}"] = float(p[i])
        result[f"recall_{lab}"] = float(r[i])
        result[f"f1_{lab}"] = float(f[i])
        result[f"support_{lab}"] = int(s[i])
    return result


def confusion_table(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=[f"true_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])


def _macro_f1_codes(y_true_codes, y_pred_codes, n_classes):
    f1s = []
    for c in range(n_classes):
        tp = np.sum((y_true_codes == c) & (y_pred_codes == c))
        fp = np.sum((y_true_codes != c) & (y_pred_codes == c))
        fn = np.sum((y_true_codes == c) & (y_pred_codes != c))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def paired_bootstrap(y_true, pred_a, pred_b, labels, n_boot=N_BOOTSTRAP, seed=SEED):
    """
    Paired bootstrap of the difference in macro-F1 (A minus B) on the SAME validation rows.
    Each resample draws validation rows with replacement and scores both models on it.
    Returns dict: mean_diff, ci_low, ci_high, p_a_better (share of resamples with diff > 0).
    """
    code = {lab: i for i, lab in enumerate(labels)}
    yt = np.array([code[v] for v in y_true])
    pa = np.array([code[v] for v in pred_a])
    pb = np.array([code[v] for v in pred_b])
    rng = np.random.default_rng(seed)
    n = len(yt)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = _macro_f1_codes(yt[idx], pa[idx], len(labels)) - _macro_f1_codes(yt[idx], pb[idx], len(labels))
    lo, hi = np.percentile(diffs, [(100 - CI_LEVEL) / 2, 100 - (100 - CI_LEVEL) / 2])
    return {"observed_diff": _macro_f1_codes(yt, pa, len(labels)) - _macro_f1_codes(yt, pb, len(labels)),
            "mean_diff": float(diffs.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p_a_better": float((diffs > 0).mean())}


def select_with_bootstrap(results, predictions, y_true, labels, complexity, what):
    """
    THE DECISION RULE (applies to every comparison in this project)
      1. Rank candidates by validation macro-F1 (ties -> accuracy). The top one is `best`.
      2. Paired bootstrap (2000 resamples of validation rows, 95% percentile interval) of
         macro-F1(best) - macro-F1(candidate).
      3. If the interval excludes 0 (lower bound > 0): the candidate is clearly worse -> discard.
      4. If the interval includes 0: the candidate is NOT distinguishable from best on this
         validation set. Among `best` and all indistinguishable candidates choose the SIMPLEST
         (smallest `complexity` value, e.g. fewest features).
    This is only evidence on the validation sample. It is not proof of significance on new data.
    results: DataFrame with columns id, macro_f1, accuracy. predictions: dict id -> predicted labels.
    complexity: dict id -> number (lower = simpler).
    Returns (chosen_id, bootstrap_table)
    """
    ranked = results.sort_values(["macro_f1", "accuracy"], ascending=False).reset_index(drop=True)
    best_id = ranked.loc[0, "id"]
    rows = []
    indistinguishable = [best_id]
    for cid in ranked["id"][1:]:
        bs = paired_bootstrap(y_true, predictions[best_id], predictions[cid], labels)
        verdict = "clearly worse (CI excludes 0)" if bs["ci_low"] > 0 else "indistinguishable from best (CI includes 0)"
        if bs["ci_low"] <= 0:
            indistinguishable.append(cid)
        rows.append({"comparison": what, "best": best_id, "candidate": cid, **{k: round(v, 4) for k, v in bs.items()},
                     "verdict": verdict})
    chosen = min(indistinguishable, key=lambda c: (complexity[c], c != best_id))
    table = pd.DataFrame(rows)
    if len(table):
        table["chosen"] = chosen
    return chosen, table


# ---------------------------------------------------------------
# Training-set-only oversampling (used only as an experiment for the Arabic Neutral class)
# ---------------------------------------------------------------

def oversample_to_ratio(texts, labels, minority_label, target_count, seed=SEED):
    """Duplicate random minority rows (TRAINING data only) until the class has `target_count` rows."""
    texts, labels = np.asarray(texts, dtype=object), np.asarray(labels, dtype=object)
    idx_min = np.where(labels == minority_label)[0]
    extra = max(0, target_count - len(idx_min))
    rng = np.random.default_rng(seed)
    add = rng.choice(idx_min, size=extra, replace=True)
    keep = np.concatenate([np.arange(len(labels)), add])
    return texts[keep], labels[keep]


# ---------------------------------------------------------------
# Saving / loading the final model files
# ---------------------------------------------------------------

def save_model(path, pipeline, labels, preprocessing_name, description, extra=None):
    """Pickle the FITTED pipeline (vectorizer + classifier) together with the information needed to use it."""
    payload = {"pipeline": pipeline, "labels": list(labels), "preprocessing": preprocessing_name,
               "description": description, "sklearn_version": sklearn.__version__, "seed": SEED,
               "extra": extra or {}}
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    return Path(path).stat().st_size


def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def make_pipeline(vectorizer_spec, classifier):
    return Pipeline([("vectorizer", make_vectorizer(vectorizer_spec)), ("classifier", classifier)])
