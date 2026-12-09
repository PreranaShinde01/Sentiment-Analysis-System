"""
Sentiment Analysis System core module.

Provides text preprocessing, TF-IDF + Logistic Regression sentiment
classification (Positive, Negative, Neutral), summary statistics,
and matplotlib/seaborn chart generation.
"""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless/script chart export
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

SENTIMENT_ORDER = ["Positive", "Negative", "Neutral"]
SENTIMENT_COLORS = {
    "Positive": "#2ecc71",
    "Negative": "#e74c3c",
    "Neutral": "#95a5a6",
}


def preprocess_text(text: str) -> str:
    """Normalize whitespace and casing while preserving negation contractions."""
    if not isinstance(text, str):
        text = str(text)
    cleaned = text.strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


class SentimentAnalyzer:
    """Supervised text classifier for Positive, Negative, and Neutral sentiment."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        word_vectorizer = TfidfVectorizer(
            preprocessor=preprocess_text,
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w+(?:'\w+)?\b",
            sublinear_tf=True,
            min_df=1,
        )
        char_vectorizer = TfidfVectorizer(
            preprocessor=preprocess_text,
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=2,
        )
        self.pipeline: Pipeline = Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            ("word_tfidf", word_vectorizer),
                            ("char_tfidf", char_vectorizer),
                        ]
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        C=3.0,
                        max_iter=1000,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        self.is_trained: bool = False

    def fit(self, texts: List[str], labels: List[str]) -> "SentimentAnalyzer":
        """Train the sentiment classification pipeline on labeled text data."""
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length.")
        if not texts:
            raise ValueError("Training dataset cannot be empty.")

        self.pipeline.fit(texts, labels)
        self.is_trained = True
        return self

    def train_from_csv(self, csv_path: Path) -> "SentimentAnalyzer":
        """Load labeled training data from CSV and train the classifier."""
        df = pd.read_csv(csv_path)
        if "text" not in df.columns or "sentiment" not in df.columns:
            raise ValueError("Training CSV must contain 'text' and 'sentiment' columns.")
        return self.fit(df["text"].tolist(), df["sentiment"].tolist())

    def predict(self, texts: List[str]) -> pd.DataFrame:
        """Predict sentiment labels and class probabilities for input statements."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained before calling predict().")

        preds = self.pipeline.predict(texts)
        probs = self.pipeline.predict_proba(texts)
        classes = list(self.pipeline.named_steps["classifier"].classes_)

        rows: List[Dict[str, object]] = []
        for text, pred, prob_row in zip(texts, preds, probs):
            prob_map = {cls: float(p) for cls, p in zip(classes, prob_row)}
            rows.append(
                {
                    "review_text": text,
                    "predicted_sentiment": pred,
                    "confidence": round(prob_map[pred] * 100.0, 2),
                    "prob_positive": round(prob_map.get("Positive", 0.0) * 100.0, 2),
                    "prob_negative": round(prob_map.get("Negative", 0.0) * 100.0, 2),
                    "prob_neutral": round(prob_map.get("Neutral", 0.0) * 100.0, 2),
                }
            )
        return pd.DataFrame(rows)


def compute_summary_statistics(
    results_df: pd.DataFrame, sentiment_col: str = "predicted_sentiment"
) -> pd.DataFrame:
    """Compute statement count and percentage for each sentiment category."""
    total = len(results_df)
    counts = results_df[sentiment_col].value_counts().to_dict()

    summary_rows = []
    for category in SENTIMENT_ORDER:
        count = int(counts.get(category, 0))
        pct = round((count / total) * 100.0, 2) if total > 0 else 0.0
        summary_rows.append(
            {
                "Sentiment": category,
                "Count": count,
                "Percentage": pct,
            }
        )
    return pd.DataFrame(summary_rows)


def format_structured_table(
    df: pd.DataFrame, max_text_width: int = 58
) -> str:
    """Format a DataFrame into a clean ASCII bordered table for terminal display."""
    display_df = df.copy()
    for col in display_df.columns:
        if display_df[col].dtype == object:
            display_df[col] = display_df[col].apply(
                lambda val: (
                    str(val)[: max_text_width - 3] + "..."
                    if len(str(val)) > max_text_width
                    else str(val)
                )
            )

    headers = list(display_df.columns)
    str_rows = [[str(val) for val in row] for row in display_df.values]

    col_widths = [len(h) for h in headers]
    for row in str_rows:
        for idx, val in enumerate(row):
            col_widths[idx] = max(col_widths[idx], len(val))

    border = "+-" + "-+-".join("-" * w for w in col_widths) + "-+"
    header_line = (
        "| " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers)) + " |"
    )

    lines = [border, header_line, border]
    for row in str_rows:
        line = (
            "| "
            + " | ".join(val.ljust(col_widths[i]) for i, val in enumerate(row))
            + " |"
        )
        lines.append(line)
    lines.append(border)
    return "\n".join(lines)


def plot_sentiment_distribution(
    summary_df: pd.DataFrame,
    output_path: Path,
    title: str = "Sentiment Analysis Distribution",
) -> Path:
    """Generate a dual bar-and-donut chart showing sentiment counts and percentages."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    categories = summary_df["Sentiment"].tolist()
    counts = summary_df["Count"].tolist()
    percentages = summary_df["Percentage"].tolist()
    colors = [SENTIMENT_COLORS.get(cat, "#3498db") for cat in categories]

    plt.style.use("seaborn-whitegrid")
    fig, (ax_bar, ax_pie) = plt.subplots(1, 2, figsize=(12, 5.2), dpi=150)
    fig.patch.set_facecolor("white")

    # Left panel: Bar Chart
    bars = ax_bar.bar(categories, counts, color=colors, edgecolor="#2c3e50", width=0.55)
    ax_bar.set_title("Statement Count by Sentiment", fontsize=13, fontweight="bold", pad=12)
    ax_bar.set_xlabel("Sentiment Category", fontsize=11)
    ax_bar.set_ylabel("Number of Statements", fontsize=11)
    max_count = max(counts) if counts else 1
    ax_bar.set_ylim(0, max_count + max(2, int(max_count * 0.25)))
    ax_bar.yaxis.get_major_locator().set_params(integer=True)

    for bar, count, pct in zip(bars, counts, percentages):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_count * 0.03,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#2c3e50",
        )

    # Right panel: Donut Chart
    non_zero = [(cat, cnt, col) for cat, cnt, col in zip(categories, counts, colors) if cnt > 0]
    if non_zero:
        pie_labels = [item[0] for item in non_zero]
        pie_counts = [item[1] for item in non_zero]
        pie_colors = [item[2] for item in non_zero]
        wedges, texts, autotexts = ax_pie.pie(
            pie_counts,
            labels=pie_labels,
            colors=pie_colors,
            autopct="%1.1f%%",
            startangle=140,
            pctdistance=0.75,
            wedgeprops={"width": 0.48, "edgecolor": "white", "linewidth": 2},
            textprops={"fontsize": 10.5},
        )
        for autotext in autotexts:
            autotext.set_fontweight("bold")
            autotext.set_color("#1a252f")
        ax_pie.text(
            0,
            0,
            f"Total\n{sum(counts)}",
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            color="#2c3e50",
        )
    else:
        ax_pie.text(0.5, 0.5, "No Data", ha="center", va="center", fontsize=12)

    ax_pie.set_title("Sentiment Share (%)", fontsize=13, fontweight="bold", pad=12)

    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.98, color="#1a252f")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
