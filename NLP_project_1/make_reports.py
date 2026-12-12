"""
make_reports.py - writes reports/final_evaluation_report.md and README.md from the saved result files
(reports/*.json, reports/*.csv). No metric is typed by hand.   Run: python make_reports.py
"""
import json
from pathlib import Path

import pandas as pd

import Data_preparation as dp
import Model_selection as ms
import Preprocessing_pipeline as pp

P = Path(__file__).resolve().parent
R = P / "reports"


def js(name):
    return json.load(open(R / name, encoding="utf-8"))


def f4(x):
    return f"{x:.4f}"


ar, en, lg = js("arabic_test_metrics.json"), js("english_test_metrics.json"), js("language_test_metrics.json")
summary = pd.read_csv(P / "audits" / "split_summary.csv")
ar_funnel = pd.read_csv(P / "audits" / "arabic_dedup_funnel.csv")
en_funnel = pd.read_csv(P / "audits" / "english_dedup_funnel.csv")
shortcut = pd.read_csv(P / "audits" / "language_length_shortcut_check.csv")
leak = pd.read_csv(P / "audits" / "leakage_checks.csv")
mixed = pd.read_csv(R / "language_mixed_script_predictions.csv")
mixed_sum = pd.read_csv(R / "language_mixed_script_summary.csv")
hand = pd.read_csv(R / "language_handwritten_predictions.csv", keep_default_na=False)
en_probe = pd.read_csv(R / "english_handwritten_probe.csv", keep_default_na=False)
armodels = pd.read_csv(R / "arabic_model_comparison.csv")
arboot = pd.read_csv(R / "arabic_model_bootstrap.csv")
arfeat = pd.read_csv(R / "arabic_feature_comparison.csv")
enfeat = pd.read_csv(R / "english_feature_comparison.csv")
enmodels = pd.read_csv(R / "english_model_comparison.csv")
lgfeat = pd.read_csv(R / "language_feature_comparison.csv")
emoji = pd.read_csv(R / "arabic_emoji_ablation.csv")

# Arabic handwritten probe with the FINAL Arabic model (informal)
art = ms.load_model(P / "Arabic_model_weights.pkl")["pipeline"]
sent_probe = pd.read_csv(dp.PROCESSED_DIR / "sentiment_handwritten_eval.csv", keep_default_na=False)
ar_probe = sent_probe[sent_probe["language"] == "Arabic"].copy()
ar_probe["predicted"] = art.predict(ar_probe["text"].map(pp.preprocess_arabic))
ar_probe["correct"] = ar_probe["predicted"] == ar_probe["expected_sentiment"]
ar_probe.to_csv(R / "arabic_handwritten_probe.csv", index=False, encoding="utf-8-sig")

test_ar_counts = {l: ar["metrics"][f"support_{l}"] for l in ["Positive", "Negative", "Neutral"]}
majority_acc = max(test_ar_counts.values()) / sum(test_ar_counts.values())
am = ar["metrics"]
best_row = armodels.sort_values(["macro_f1", "accuracy"], ascending=False).iloc[0]
chosen_row = armodels[armodels["id"] == ar["selected"]].iloc[0]
unw_row = armodels[armodels["id"] == "SVC C=0.3 unweighted"].iloc[0]
bal_row = armodels[armodels["id"] == "SVC C=0.3 balanced"].iloc[0]
n_indist = int(arboot["verdict"].str.startswith("indistinguishable").sum())
emo = emoji.set_index("variant")


def cm_md(d, labels):
    df = pd.DataFrame(d).T if False else pd.DataFrame(d)
    lines = ["| true \\ predicted | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    for t in labels:
        lines.append(f"| **{t}** | " + " | ".join(str(df.loc[f"true_{t}", f"pred_{p}"]) if False else str(d[f"pred_{p}"][f"true_{t}"]) for p in labels) + " |")
    return "\n".join(lines)


def per_class_md(m, labels):
    lines = ["| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
    for l in labels:
        lines.append(f"| {l} | {f4(m[f'precision_{l}'])} | {f4(m[f'recall_{l}'])} | {f4(m[f'f1_{l}'])} | {m[f'support_{l}']} |")
    return "\n".join(lines)


def split_table(task):
    d = summary[summary["task"] == task]
    return "| Split | Samples | Class distribution |\n|---|---|---|\n" + "\n".join(
        f"| {r.split} | {r.n_samples} | {r.class_distribution} |" for r in d.itertuples())


wrong_probe_en = en_probe[~en_probe["correct"].astype(bool)]
clear = hand[hand["expected_language"].isin(["Arabic", "English"])]
mixed_ar = int((mixed["predicted"] == "Arabic").sum())
mixed_en = int((mixed["predicted"] == "English").sum())

report = f"""# Final evaluation report

All numbers below are read from the files saved by the executed notebooks (`reports/*.json`, `reports/*.csv`, `audits/*.csv`).
Seed for every split and sample: **{dp.SEED}** (a fresh seed; the earlier project used 42 and its Test set had already been looked at).
Each final model was evaluated **once** on its Test set, after model selection was finished on Train -> Validation.

## 1. Data actually used

### Arabic sentiment (Positive / Negative / Neutral)
{split_table("Arabic Sentiment")}

Funnel (`audits/arabic_dedup_funnel.csv`):

{ar_funnel.fillna("").to_markdown(index=False)}

### English sentiment (Positive / Negative; the IMDB file has no Neutral class)
{split_table("English Sentiment")}

{en_funnel.fillna("").to_markdown(index=False)}

### Language classifier (Arabic / English)
{split_table("Language Classifier")}

* Arabic examples inherit the Arabic sentiment split; mixed Arabic/English texts are excluded from training
  (kept as a separate qualitative set of **{len(mixed)}** rows, `data/processed/mixed_script_eval.csv`).
* English examples are segments (max {dp.MAX_SEGMENTS_PER_REVIEW} per review) of the reviews, inheriting the English sentiment split, matched per word-count bin to the Arabic lengths.
* Length-only shortcut check: a classifier that sees only length features reaches **{shortcut.iloc[0]['value']}** validation accuracy (0.5 = chance).
* Leakage checks: **{int(leak['passed'].sum())}/{len(leak)} passed** (`audits/leakage_checks.csv`).

## 2. Model selection (Train -> Validation only)

Decision rule used everywhere: rank by validation macro-F1; paired bootstrap ({ms.N_BOOTSTRAP} resamples of the validation rows, {ms.CI_LEVEL}% percentile interval) of the difference to the best candidate;
if the interval includes 0 the candidates are *indistinguishable on this validation set* and the **simpler** one is chosen.
This is evidence on one validation sample, not a claim of statistical significance on new data.
(I could not find the exact "previously agreed" bootstrap rule in the uploaded files, so this rule was defined explicitly and documented here and in `Model_selection.py`.)

| Task | Chosen features | Chosen classifier |
|---|---|---|
| Arabic sentiment | {ar['features']} - {ar['feature_description']} | {ar['selected']} |
| English sentiment | {en['features']} - {en['feature_description']} | {en['selected']} |
| Language classifier | {lg['features']} - {lg['feature_description']} | {lg['selected']} |

* **Arabic**: best validation macro-F1 was `{best_row['id']}` ({f4(best_row['macro_f1'])}); {n_indist} of {len(arboot)} other candidates were indistinguishable from it, so the simplest, `{ar['selected']}`, was chosen (validation macro-F1 {f4(chosen_row['macro_f1'])}, Neutral F1 {f4(chosen_row['f1_Neutral'])}).
  Without any imbalance handling (`SVC C=0.3 unweighted`) the validation macro-F1 was {f4(unw_row['macro_f1'])} and Neutral F1 {f4(unw_row['f1_Neutral'])}; with `class_weight="balanced"` ({'SVC C=0.3 balanced'}) it was {f4(bal_row['macro_f1'])} / {f4(bal_row['f1_Neutral'])}.
  All Arabic feature sets were indistinguishable on validation, so the smallest (word unigrams) was chosen. Details: `reports/arabic_*.csv`.
* **Emoji check (information only)**: adding emoji tokens changed validation macro-F1 from {f4(emo.loc['baseline (emojis removed)','macro_f1'])} to {f4(emo.loc['emoji tokens added','macro_f1'])} (difference CI [{emoji['ci_low'].iloc[0]:.4f}, {emoji['ci_high'].iloc[0]:.4f}]); the supplied pipeline's emoji removal was kept.
* **English**: `EN-F3m3` (word 1-2 grams, sublinear TF, `min_df=3`) was indistinguishable from the best feature set and is much smaller (see `reports/english_feature_comparison.csv`).
* **Language**: every reasonable candidate reached (almost) perfect validation accuracy, so the simplest (Naive Bayes on character 1-3-grams) was chosen by the rule.

## 3. Final Test results (one evaluation each; final models fitted on Train + Validation)

### Arabic sentiment - Test (n = {ar['test_samples']})
Accuracy **{f4(am['accuracy'])}**, macro-F1 **{f4(am['macro_f1'])}** (always predicting Positive would give accuracy {majority_acc:.4f}).

{per_class_md(am, ['Positive', 'Negative', 'Neutral'])}

{cm_md(ar['confusion_matrix'], ['Positive', 'Negative', 'Neutral'])}

**Neutral class is weak**: F1 {f4(am['f1_Neutral'])} (precision {f4(am['precision_Neutral'])}, recall {f4(am['recall_Neutral'])}) on {am['support_Neutral']} Neutral reviews.
Of the {am['support_Neutral']} Neutral test reviews, {ar['confusion_matrix']['pred_Neutral']['true_Neutral']} were recognised and the rest went mostly to Positive/Negative.
Class weighting raised Neutral from near zero (unweighted) to this level, but it did not make it reliable. Plausible reasons (not tested here): only about 5% of the data is Neutral,
and the Neutral labels are ambiguous (mixed opinions, suggestions, questions), which a bag-of-words model cannot separate well.
Positive and Negative are far better (F1 {f4(am['f1_Positive'])} / {f4(am['f1_Negative'])}).
No data augmentation was used (LLM paraphrasing was not started because the instructor's permission was not confirmed in the task description).

### English sentiment - Test (n = {en['test_samples']})
Accuracy **{f4(en['metrics']['accuracy'])}**, macro-F1 **{f4(en['metrics']['macro_f1'])}**.

{per_class_md(en['metrics'], ['Positive', 'Negative'])}

{cm_md(en['confusion_matrix'], ['Positive', 'Negative'])}

Generalization probe (informal, 20 hand-written English sentences, not used for tuning): **{int(en_probe['correct'].astype(bool).sum())}/{len(en_probe)}** correct.
{"Wrong: " + "; ".join(f"'{t}' (expected {e}, got {p})" for t, e, p in zip(wrong_probe_en['text'], wrong_probe_en['expected_sentiment'], wrong_probe_en['predicted'])) if len(wrong_probe_en) else "No errors on this tiny set - it is too small to say how the model behaves on other domains."}

### Language classifier - Test (n = {lg['test_samples']})
Accuracy **{f4(lg['metrics']['accuracy'])}**, macro-F1 **{f4(lg['metrics']['macro_f1'])}**.

{per_class_md(lg['metrics'], ['Arabic', 'English'])}

{cm_md(lg['confusion_matrix'], ['Arabic', 'English'])}

**Interpretation / limitation**: Arabic and English use different scripts, so this task is nearly trivial on in-domain text; a (near-)perfect score is expected and
does not guarantee perfect behaviour on every real input. Length matching largely removed the length shortcut (length-only classifier: see the check above), but the data is still reviews/segments.
* Mixed Arabic/English reviews ({len(mixed)} rows, never seen in training): predicted Arabic **{mixed_ar}**, English **{mixed_en}**.
  By share of Arabic letters: {"; ".join(f"{r.arabic_share_bin}: {int(r.predicted_Arabic)}/{int(r.n)} Arabic" for r in mixed_sum.itertuples())}.
  The classifier follows the majority script; there is no "correct" label for these texts and no claim is made that mixed input is always classified as a human would.
* Hand-written sentences (short, 9 topics, emoji/elongation): {int((clear['predicted'] == clear['expected_language']).sum())}/{len(clear)} clear-cut cases correct.
  Hand-written mixed sentences: see `reports/language_handwritten_predictions.csv`.

### Informal Arabic hand-written probe (19 sentences, not used for tuning)
Correct: **{int(ar_probe['correct'].sum())}/{len(ar_probe)}**. By class: {", ".join(f"{k} {int(v['sum'])}/{int(v['count'])}" for k, v in ar_probe.groupby('expected_sentiment')['correct'].agg(['sum', 'count']).iterrows())}.
This set is tiny and written by the assistant; it is only a sanity check (see `reports/arabic_handwritten_probe.csv`).

## 4. Known limitations
* Arabic Neutral F1 is low ({f4(am['f1_Neutral'])}); treat Neutral predictions with caution.
* Arabic data is customer-review text in several dialects; English data is movie reviews. Performance on other domains is not measured (only tiny probes).
* The Arabic pipeline removes emojis (as supplied); emoji-only inputs cannot be classified.
* Mixed-script inputs are routed by the language classifier's single decision; the sentiment model then sees the whole text.
* Texts that contain no Arabic or English letters return an error message instead of the three output fields.
* Language classification is nearly perfect on this data because the scripts differ; this is not evidence about other languages (other scripts/languages are not supported).
* Test sets are one fixed random split; no repeated-split or cross-validation estimate of variance was made.
* Bootstrap intervals describe the validation sample only.
"""
(R / "final_evaluation_report.md").write_text(report, encoding="utf-8")

# ---------------- README ----------------
readme = f"""# Multilingual Sentiment Analysis (Classical NLP)

Detects whether a text is **Arabic or English**, routes it to the matching sentiment model and prints exactly:

```
User Text: <original input>
Language: Arabic | English
Sentiment Classification: Positive | Negative | Neutral   (English: Positive | Negative only)
```

Only classical NLP / machine learning is used (regex preprocessing, TF-IDF, linear SVM / Naive Bayes). No transformers, no deep learning, no pretrained language models.
Three separate models: (1) language classifier, (2) Arabic sentiment, (3) English sentiment.

## 1. Datasets (original sources, not modified)
* Arabic: https://www.kaggle.com/datasets/mohamedramadan2040/arabic-customer-reviews (`Final_Data.csv`, labels positive / negative / neutral)
* English: https://www.kaggle.com/datasets/mwallerphunware/imbd-movie-reviews-for-binary-sentiment-analysis (`MovieReviewTrainingDatabase.csv`, labels Positive / Negative)

Copies of the two original zip files are in `data/raw/` (SHA-256 in `data/raw/ORIGINAL_SHA256.txt`). They are only ever read.

## 2. Project structure
```
Preprocessing_pipeline.py          text cleaning (Arabic / English / language), shared by training and prediction
Data_preparation.py                rebuilds all datasets, splits and audits from the original files
Model_selection.py                 helpers: vectorizers, metrics, paired bootstrap, saving models
Training_language_classifier.ipynb \\
Training_arabic_model.ipynb         > feature + model selection (Train->Validation), final fit, single Test evaluation, save .pkl
Training_english_model.ipynb       /
Language_classifier_weights.pkl    fitted vectorizer + classifier (language)
Arabic_model_weights.pkl           fitted vectorizer + classifier (Arabic sentiment)
English_model_weights.pkl          fitted vectorizer + classifier (English sentiment)
Language_classifier.py, Arabic_model.py, English_model.py   inference modules
main.py                            complete pipeline + command line;  app.py = Streamlit interface
make_reports.py                    rebuilds reports/final_evaluation_report.md and this README from saved results
tests/                             preprocessing unit tests + end-to-end verification script
data/raw, data/processed           original zips / prepared splits (CSV)
audits/                            row-level and group-level audit tables, funnels, split assignments, leakage checks
reports/                           metrics (.json/.csv), confusion matrices, final evaluation report, test reports
```

## 3. Installation (fresh Windows machine, PowerShell or CMD, Python 3.10+ installed)
```
cd multilingual_sentiment_nlp_final
py -m venv venv
venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
`scikit-learn` is pinned to the version used to create the `.pkl` files. If you must use another version, re-run step 5 to regenerate the models.

## 4. Run data preparation (about 1 minute; fully reproducible, seed {dp.SEED})
```
python Data_preparation.py
```
Rebuilds `data/processed/` and `audits/` from `data/raw/` and prints the funnels, split sizes, 17 leakage checks and the length-shortcut check.

## 5. Train the models (about 3 minutes; also regenerates the .pkl files and reports)
```
python -m jupyter nbconvert --to notebook --execute --inplace Training_language_classifier.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace Training_english_model.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace Training_arabic_model.ipynb
python make_reports.py
```
(or open the notebooks in Jupyter and use *Run All*). Each notebook selects its model on Train -> Validation, refits on Train + Validation and evaluates **once** on the Test set.
Re-running them reproduces the same numbers (same seed); do not use the Test set to change any choice.

## 6. Run the application
Command line:
```
python main.py
python main.py --text "The movie was great"
python main.py --text "التطبيق ممتاز وسهل الاستخدام"
```
Streamlit interface (opens http://localhost:8501):
```
streamlit run app.py
```

## 7. Test predictions and the code
```
python -m pytest tests/test_preprocessing.py -v
python tests/run_end_to_end_report.py
```
The second command writes `reports/end_to_end_test_report.md` (PASS/FAIL per check: model files, fitted vectorizers, predictions, invalid input, leakage re-checks, relative paths, original files unchanged, Streamlit start-up).

Empty input or text without any Arabic/English letters returns a short error message instead of the three fields (no sentiment is invented).

## 8. Evaluation results (Test sets, each evaluated once; see `reports/final_evaluation_report.md` for details)
| Model | Test samples | Accuracy | Macro-F1 |
|---|---|---|---|
| Arabic sentiment (3 classes) | {ar['test_samples']} | {f4(am['accuracy'])} | {f4(am['macro_f1'])} |
| English sentiment (2 classes) | {en['test_samples']} | {f4(en['metrics']['accuracy'])} | {f4(en['metrics']['macro_f1'])} |
| Language classifier | {lg['test_samples']} | {f4(lg['metrics']['accuracy'])} | {f4(lg['metrics']['macro_f1'])} |

Arabic per-class F1: Positive {f4(am['f1_Positive'])}, Negative {f4(am['f1_Negative'])}, **Neutral {f4(am['f1_Neutral'])}** (weak).

## 9. Known limitations
* **Arabic Neutral is weak** (F1 {f4(am['f1_Neutral'])}); Neutral predictions are unreliable.
* The language classifier's near-perfect score reflects that Arabic and English use different scripts and the test data is in-domain; it is not a general guarantee.
* **Mixed Arabic/English input** is classified by one language decision (usually the majority script); results for such texts are not guaranteed to match a human judgement.
* Training data is Arabic customer reviews (several dialects) and English movie reviews; other domains are only checked with tiny hand-written probes.
* Emojis are removed by the Arabic preprocessing; emoji-only or digit-only input returns an error message.
* No augmentation, no deep learning; one fixed random split (no repeated-split variance estimate).
"""
(P / "README.md").write_text(readme, encoding="utf-8")
print("reports written")
