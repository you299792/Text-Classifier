# Tweet Sentiment Classification System

**IT414 – IT Elective 3 · Final Project: Text Classification and Machine Learning System Integration**
Section: 4R10 · Student: Yecyec

A text-classification system that predicts whether a tweet is **negative**, **neutral** or **positive**. Raw text is cleaned and normalized, converted to TF-IDF features, classified by a trained Linear SVM, and served through a Flask API with a web interface.

## Dataset

| | |
|---|---|
| Name | TweetEval – Sentiment |
| Source | Hugging Face: `cardiffnlp/tweet_eval` (config `sentiment`) – https://huggingface.co/datasets/cardiffnlp/tweet_eval |
| Paper | Barbieri et al. (2020). *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification.* Findings of EMNLP 2020 |
| Records | 59,899 (59,859 after cleaning) |
| Input / target | `text` / `label_id` (0 = negative, 1 = neutral, 2 = positive) |
| Class distribution | negative 19.0% · neutral 45.9% · positive 35.1% |

## Results

Stratified 80/20 split (47,887 train / 11,972 test), TF-IDF (1–2 grams, 30,000 features). Precision, recall and F1 are **macro**-averaged.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Linear SVM (selected)** | **65.49%** | 64.37% | 64.87% | **64.60%** |
| Logistic Regression | 64.73% | 63.40% | 65.37% | 64.14% |
| Random Forest | 63.53% | 64.20% | 58.78% | 60.30% |
| Naive Bayes | 62.04% | 63.00% | 56.95% | 58.40% |

The Linear SVM was selected for the best macro-F1, balanced per-class recall, and fast training. Most errors involve the neutral class. See the documentation for the full analysis.

## Project structure

```
.
├── 4R10-Yecyec-TweetEvalSentiment.csv     original dataset
├── 4R10-Yecyec-ProcessedDataset.csv       cleaned + normalized dataset (adds clean_text)
├── ML/
│   ├── 4R10-Yecyec-MLModel.ipynb          exploration, preprocessing, TF-IDF, 4 models, evaluation
│   ├── text_preprocessing.py              shared normalization code
│   └── model/                             best_model, tfidf_vectorizer, metadata, model_comparison.csv
├── system/                                the application
│   ├── app.py                             Flask API
│   ├── templates/index.html               web UI (with history panel)
│   ├── text_preprocessing.py              same code as used in training
│   ├── model/                             saved SVM + TF-IDF vectorizer
│   └── requirements.txt
└── docs/
    ├── 4R10-Yecyec-Documentation.pdf      project documentation
    └── figures/                           figures and UI screenshots
```

## Setup

Requires Python 3.11 (tested with 3.11.5).

```bash
pip install -r system/requirements.txt
```

The first run downloads the NLTK data (punkt, stopwords, wordnet) automatically. To re-run the notebook you also need `pandas matplotlib seaborn jupyter`.

## Run the system

```bash
cd system
python app.py
```

Open http://127.0.0.1:5000, type a tweet, and click **Classify**. The result, relative confidence bars and the preprocessed text are shown, and every classification is saved in the History panel (click an entry to restore it).

### API

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Web interface |
| `/predict` | POST | Body `{"text": "..."}` → predicted sentiment |
| `/health` | GET | Status and model name |

```bash
curl -X POST http://127.0.0.1:5000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "The movie is not good."}'
```
```json
{"success": true, "input": "The movie is not good.", "model": "Linear SVM",
 "preprocessed": "movie not good", "prediction": "negative",
 "scores": {"negative": 0.5851, "neutral": 0.1785, "positive": 0.2364}}
```

`scores` is a softmax of the SVM decision values (relative confidence, not calibrated probabilities).

Validation: invalid JSON or a non-string `text` → 400; empty text, text over 1000 characters, or text with no meaningful words after cleaning → 422; unexpected model errors → 500.

## Re-train the model

```bash
cd ML
jupyter nbconvert --to notebook --execute --inplace 4R10-Yecyec-MLModel.ipynb
```

This regenerates the processed dataset and the files in `ML/model/` (Random Forest training takes about 6 minutes). Copy `best_model.joblib`, `tfidf_vectorizer.joblib` and `metadata.joblib` to `system/model/` afterwards so the app uses the new model.

## Pipeline

1. **Cleaning:** missing values, conflicting labels, duplicates.
2. **Normalization:** remove mentions, URLs and RT/QT; keep hashtag words; lowercase; expand contractions; remove punctuation, digits and emojis; tokenize; remove stopwords (negations kept); lemmatize.
3. **Features:** TF-IDF, unigrams + bigrams, fitted on training data only.
4. **Models:** Naive Bayes, Logistic Regression, Linear SVM, Random Forest.
5. **Evaluation:** accuracy, macro/weighted precision, recall and F1, confusion matrices.
6. **Deployment:** Flask API + HTML interface using the saved SVM and vectorizer.

## Limitations

- About 65% accuracy: TF-IDF ignores context, so sarcasm and slang are often misclassified.
- Emojis are removed, and informal words such as "gonna" are split into two tokens.
- Hyper-parameters were set by hand, not tuned with cross-validation.

## Acknowledgements and references

Dataset: TweetEval (Barbieri et al., 2020), Hugging Face. Libraries: scikit-learn, NLTK, pandas, NumPy, Flask, joblib, matplotlib, seaborn. Course materials: IT414 lecture resources and Final Project Guidelines (USTEP).
