"""
Export the trained SentimentAnalyzer model, sample dataset, and verification
test results into a self-contained JSON bundle (docs/model_data.json) for
static GitHub Pages hosting.
"""

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
from sklearn.metrics import accuracy_score

from main import NEW_TEST_STATEMENTS
from sentiment_analyzer import SentimentAnalyzer

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DOCS_DIR = BASE_DIR / "docs"


def export_static_bundle(output_path: Path = DOCS_DIR / "model_data.json") -> Path:
    """Train SentimentAnalyzer and export model weights + datasets for static JS inference."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    analyzer = SentimentAnalyzer(random_state=42)
    analyzer.train_from_csv(DATA_DIR / "training_data.csv")

    features = analyzer.pipeline.named_steps["features"]
    word_vec = features.transformer_list[0][1]
    char_vec = features.transformer_list[1][1]
    clf = analyzer.pipeline.named_steps["classifier"]

    classes: List[str] = [str(c) for c in clf.classes_]
    intercept: List[float] = [round(float(b), 8) for b in clf.intercept_]
    coef = clf.coef_  # shape: (n_classes, n_word_features + n_char_features)

    n_word = len(word_vec.vocabulary_)

    word_vocab: Dict[str, List[float]] = {}
    for term, idx in word_vec.vocabulary_.items():
        idf_val = float(word_vec.idf_[idx])
        weights = [round(float(coef[c_idx, idx]), 8) for c_idx in range(len(classes))]
        word_vocab[term] = [round(idf_val, 8)] + weights

    char_vocab: Dict[str, List[float]] = {}
    for term, idx in char_vec.vocabulary_.items():
        idf_val = float(char_vec.idf_[idx])
        col_idx = n_word + idx
        weights = [round(float(coef[c_idx, col_idx]), 8) for c_idx in range(len(classes))]
        char_vocab[term] = [round(idf_val, 8)] + weights

    # Sample reviews & baseline predictions
    sample_df = pd.read_csv(DATA_DIR / "sample_reviews.csv")
    sample_preds = analyzer.predict(sample_df["review_text"].tolist())
    combined_sample = pd.concat(
        [
            sample_df[["id", "review_text", "actual_sentiment"]].reset_index(drop=True),
            sample_preds.drop(columns=["review_text"]).reset_index(drop=True),
        ],
        axis=1,
    )
    combined_sample["match"] = (
        combined_sample["actual_sentiment"] == combined_sample["predicted_sentiment"]
    )
    combined_sample["source"] = "Sample"

    sample_accuracy = round(
        accuracy_score(
            combined_sample["actual_sentiment"], combined_sample["predicted_sentiment"]
        )
        * 100.0,
        2,
    )

    # 3 new unseen test statements
    test_texts = [item[0] for item in NEW_TEST_STATEMENTS]
    expected_labels = [item[1] for item in NEW_TEST_STATEMENTS]
    test_preds = analyzer.predict(test_texts)
    verification_rows = []
    for idx, (text, exp, row) in enumerate(
        zip(test_texts, expected_labels, test_preds.to_dict(orient="records")),
        start=1,
    ):
        verification_rows.append(
            {
                "test_id": idx,
                "statement": text,
                "expected": exp,
                "predicted": row["predicted_sentiment"],
                "confidence": row["confidence"],
                "prob_positive": row["prob_positive"],
                "prob_negative": row["prob_negative"],
                "prob_neutral": row["prob_neutral"],
                "verified": "PASS" if exp == row["predicted_sentiment"] else "FAIL",
            }
        )

    bundle = {
        "model_info": {
            "name": "TF-IDF (Word + Char N-grams) + Logistic Regression",
            "classes": classes,
            "intercept": intercept,
            "word_vocab": word_vocab,
            "char_vocab": char_vocab,
        },
        "sample_reviews": combined_sample.to_dict(orient="records"),
        "sample_accuracy": sample_accuracy,
        "correct_count": int(combined_sample["match"].sum()),
        "verification": verification_rows,
    }

    output_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    return output_path


if __name__ == "__main__":
    out = export_static_bundle()
    size_kb = out.stat().st_size / 1024.0
    print(f"Exported static model bundle to {out} ({size_kb:.1f} KB)")
