# Multilingual Sentiment Analysis (Classical NLP)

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
Training_language_classifier.ipynb \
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
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
`scikit-learn` is pinned to the version used to create the `.pkl` files. If you must use another version, re-run step 5 to regenerate the models.

## 4. Run data preparation (about 1 minute; fully reproducible, seed 20261212)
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
| Arabic sentiment (3 classes) | 5239 | 0.8253 | 0.6361 |
| English sentiment (2 classes) | 3736 | 0.9130 | 0.9130 |
| Language classifier | 10298 | 1.0000 | 1.0000 |

Arabic per-class F1: Positive 0.8759, Negative 0.8257, **Neutral 0.2069** (weak).

## 9. Known limitations
* **Arabic Neutral is weak** (F1 0.2069); Neutral predictions are unreliable.
* The language classifier's near-perfect score reflects that Arabic and English use different scripts and the test data is in-domain; it is not a general guarantee.
* **Mixed Arabic/English input** is classified by one language decision (usually the majority script); results for such texts are not guaranteed to match a human judgement.
* Training data is Arabic customer reviews (several dialects) and English movie reviews; other domains are only checked with tiny hand-written probes.
* Emojis are removed by the Arabic preprocessing; emoji-only or digit-only input returns an error message.
* No augmentation, no deep learning; one fixed random split (no repeated-split variance estimate).
