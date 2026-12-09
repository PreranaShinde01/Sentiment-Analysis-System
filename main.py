"""
Main runner for the Sentiment Analysis System.

Executes tasks (a) through (e):
  a) Loads the prepared dataset of >= 15 sample reviews/feedback statements.
  b) Trains a TF-IDF + Logistic Regression classifier and classifies each statement
     as Positive, Negative, or Neutral.
  c) Displays the classification results in a structured table and saves CSV output.
  d) Calculates summary counts/percentages per category and generates a visual chart.
  e) Tests the system with 3 new unseen statements and verifies prediction correctness.
"""

import argparse
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

from sentiment_analyzer import (
    SentimentAnalyzer,
    compute_summary_statistics,
    format_structured_table,
    plot_sentiment_distribution,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

NEW_TEST_STATEMENTS: List[Tuple[str, str]] = [
    (
        "The customer service team was wonderfully helpful and the product arrived ahead of schedule!",
        "Positive",
    ),
    (
        "Terrible build quality, the device stopped working after two days and support never replied.",
        "Negative",
    ),
    (
        "The shipment was delivered on Tuesday morning and contains the standard accessories.",
        "Neutral",
    ),
]


def run_pipeline(custom_texts: List[str] = None) -> None:
    """Run the full sentiment analysis workflow or classify custom input texts."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_path = DATA_DIR / "training_data.csv"
    reviews_path = DATA_DIR / "sample_reviews.csv"

    analyzer = SentimentAnalyzer(random_state=42)
    analyzer.train_from_csv(train_path)

    if custom_texts:
        custom_df = analyzer.predict(custom_texts)
        print("\n=== Custom Statement Classification ===")
        print(
            format_structured_table(
                custom_df[
                    [
                        "review_text",
                        "predicted_sentiment",
                        "confidence",
                        "prob_positive",
                        "prob_negative",
                        "prob_neutral",
                    ]
                ],
                max_text_width=65,
            )
        )
        return

    # (a) Load dataset with >= 15 sample reviews
    reviews_df = pd.read_csv(reviews_path)
    if len(reviews_df) < 15:
        raise ValueError(f"Expected at least 15 reviews, found {len(reviews_df)}.")

    print("=" * 80)
    print("SENTIMENT ANALYSIS SYSTEM (TF-IDF + Logistic Regression)")
    print("=" * 80)
    print(f"(a) Loaded dataset: {reviews_path.name} ({len(reviews_df)} statements)")

    # (b) Classify statements
    predictions_df = analyzer.predict(reviews_df["review_text"].tolist())
    results_df = pd.concat(
        [
            reviews_df[["id", "review_text", "actual_sentiment"]].reset_index(drop=True),
            predictions_df.drop(columns=["review_text"]).reset_index(drop=True),
        ],
        axis=1,
    )
    results_df["match"] = (
        results_df["actual_sentiment"] == results_df["predicted_sentiment"]
    )

    # (c) Display classification results in a structured table
    table_cols = [
        "id",
        "review_text",
        "predicted_sentiment",
        "confidence",
        "actual_sentiment",
        "match",
    ]
    display_df = results_df[table_cols].rename(
        columns={
            "id": "ID",
            "review_text": "Review / Feedback Statement",
            "predicted_sentiment": "Predicted",
            "confidence": "Confidence (%)",
            "actual_sentiment": "Expected",
            "match": "Correct",
        }
    )
    print("\n(c) Classification Results Table:")
    print(format_structured_table(display_df, max_text_width=55))

    results_csv = OUTPUT_DIR / "classification_results.csv"
    results_df.to_csv(results_csv, index=False)

    # Evaluation metrics on sample dataset
    acc = accuracy_score(
        results_df["actual_sentiment"], results_df["predicted_sentiment"]
    )
    print(f"\nSample Dataset Accuracy: {acc * 100:.2f}% ({results_df['match'].sum()}/{len(results_df)} correct)")
    print("\nClassification Report:")
    print(
        classification_report(
            results_df["actual_sentiment"],
            results_df["predicted_sentiment"],
            zero_division=0,
        )
    )

    # (d) Summary statistics & Chart
    summary_df = compute_summary_statistics(results_df, sentiment_col="predicted_sentiment")
    print("(d) Summary Statistics (Predicted Sentiment Counts):")
    print(format_structured_table(summary_df))

    summary_csv = OUTPUT_DIR / "summary_statistics.csv"
    summary_df.to_csv(summary_csv, index=False)

    chart_path = OUTPUT_DIR / "sentiment_chart.png"
    plot_sentiment_distribution(
        summary_df,
        chart_path,
        title=f"Sentiment Distribution ({len(results_df)} Sample Reviews)",
    )
    print(f"Chart saved to: {chart_path}")

    # (e) Test system with 3 new statements and verify correctness
    test_texts = [item[0] for item in NEW_TEST_STATEMENTS]
    expected_labels = [item[1] for item in NEW_TEST_STATEMENTS]
    test_preds_df = analyzer.predict(test_texts)

    verification_df = pd.DataFrame(
        {
            "Test #": [1, 2, 3],
            "New Statement": test_texts,
            "Expected": expected_labels,
            "Predicted": test_preds_df["predicted_sentiment"].tolist(),
            "Confidence (%)": test_preds_df["confidence"].tolist(),
            "Verified": [
                "PASS" if exp == pred else "FAIL"
                for exp, pred in zip(
                    expected_labels, test_preds_df["predicted_sentiment"].tolist()
                )
            ],
        }
    )

    print("\n(e) Verification on 3 New Unseen Statements:")
    print(format_structured_table(verification_df, max_text_width=52))

    test_csv = OUTPUT_DIR / "new_statements_test_results.csv"
    verification_df.to_csv(test_csv, index=False)

    all_passed = all(v == "PASS" for v in verification_df["Verified"])
    print(
        f"\nNew Statement Verification Summary: "
        f"{sum(v == 'PASS' for v in verification_df['Verified'])}/{len(verification_df)} passed "
        f"({'ALL VERIFIED' if all_passed else 'SOME FAILED'})"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Sentiment Analysis System.")
    parser.add_argument(
        "--text",
        nargs="+",
        help="Optional custom text statement(s) to classify instead of running the full pipeline.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(custom_texts=args.text)
