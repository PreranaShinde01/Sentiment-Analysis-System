"""
Flask web application for the Sentiment Analysis System.

Provides an interactive browser dashboard displaying:
- Dataset classification table (18 baseline sample reviews + persisted live inputs)
- Real-time summary statistics and Matplotlib sentiment distribution chart
- 3 new unseen test statement verification results
- Live interactive sentiment prediction API (/api/predict) that persists
  submitted statements, appends them to the table, and regenerates the chart
"""

from datetime import datetime
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional

import pandas as pd
from flask import Flask, jsonify, make_response, render_template, request, send_from_directory
from sklearn.metrics import accuracy_score

from main import NEW_TEST_STATEMENTS
from sentiment_analyzer import (
    SentimentAnalyzer,
    compute_summary_statistics,
    plot_sentiment_distribution,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
DEFAULT_LIVE_REVIEWS_PATH = DATA_DIR / "live_reviews.csv"

LIVE_CSV_COLUMNS = [
    "id",
    "review_text",
    "predicted_sentiment",
    "confidence",
    "prob_positive",
    "prob_negative",
    "prob_neutral",
    "created_at",
]

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
app.config["LIVE_REVIEWS_PATH"] = str(DEFAULT_LIVE_REVIEWS_PATH)

STATE_LOCK = threading.Lock()


def _get_live_reviews_path() -> Path:
    return Path(app.config.get("LIVE_REVIEWS_PATH", DEFAULT_LIVE_REVIEWS_PATH))


def _load_live_reviews(live_path: Path) -> pd.DataFrame:
    if live_path.exists() and live_path.stat().st_size > 0:
        df = pd.read_csv(live_path)
        for col in LIVE_CSV_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df[LIVE_CSV_COLUMNS]
    return pd.DataFrame(columns=LIVE_CSV_COLUMNS)


def _save_live_reviews(df: pd.DataFrame, live_path: Path) -> None:
    live_path.parent.mkdir(parents=True, exist_ok=True)
    df[LIVE_CSV_COLUMNS].to_csv(live_path, index=False)


def _build_analyzer_and_verification() -> Dict[str, object]:
    analyzer = SentimentAnalyzer(random_state=42)
    analyzer.train_from_csv(DATA_DIR / "training_data.csv")

    test_texts = [item[0] for item in NEW_TEST_STATEMENTS]
    expected_labels = [item[1] for item in NEW_TEST_STATEMENTS]
    test_preds_df = analyzer.predict(test_texts)
    verification_rows: List[Dict[str, object]] = []
    for idx, (text, exp, row) in enumerate(
        zip(test_texts, expected_labels, test_preds_df.to_dict(orient="records")),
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
    return {"analyzer": analyzer, "verification": verification_rows}


CORE = _build_analyzer_and_verification()


def build_dashboard_state(live_path: Optional[Path] = None) -> Dict[str, object]:
    """Build combined dashboard state from sample reviews and persisted live reviews."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    analyzer: SentimentAnalyzer = CORE["analyzer"]  # type: ignore[assignment]
    live_csv = live_path or _get_live_reviews_path()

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
    combined_sample["created_at"] = ""

    live_df = _load_live_reviews(live_csv)
    if not live_df.empty:
        live_rows = live_df.copy()
        live_rows["actual_sentiment"] = "Live Input"
        live_rows["match"] = None
        live_rows["source"] = "Live"
        all_results_df = pd.concat(
            [combined_sample, live_rows[combined_sample.columns]],
            ignore_index=True,
        )
    else:
        all_results_df = combined_sample

    summary_df = compute_summary_statistics(
        all_results_df, sentiment_col="predicted_sentiment"
    )

    # Persist latest combined tables and regenerate distribution chart
    all_results_df.to_csv(OUTPUT_DIR / "classification_results.csv", index=False)
    summary_df.to_csv(OUTPUT_DIR / "summary_statistics.csv", index=False)

    chart_path = OUTPUT_DIR / "sentiment_chart.png"
    plot_sentiment_distribution(
        summary_df,
        chart_path,
        title=f"Sentiment Distribution ({len(all_results_df)} Total Statements)",
    )

    sample_accuracy = round(
        accuracy_score(
            combined_sample["actual_sentiment"], combined_sample["predicted_sentiment"]
        )
        * 100.0,
        2,
    )

    return {
        "results": all_results_df.to_dict(orient="records"),
        "summary": summary_df.to_dict(orient="records"),
        "verification": CORE["verification"],
        "total_reviews": len(all_results_df),
        "sample_count": len(combined_sample),
        "live_count": len(live_df),
        "accuracy": sample_accuracy,
        "correct_count": int(combined_sample["match"].sum()),
        "chart_version": int(time.time() * 1000),
    }


def _summary_map(summary_rows: List[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    return {str(row["Sentiment"]): row for row in summary_rows}


@app.route("/")
def index():
    """Render the interactive Sentiment Analysis dashboard."""
    with STATE_LOCK:
        state = build_dashboard_state()
    return render_template(
        "index.html",
        results=state["results"],
        summary=state["summary"],
        summary_map=_summary_map(state["summary"]),  # type: ignore[arg-type]
        verification=state["verification"],
        total_reviews=state["total_reviews"],
        sample_count=state["sample_count"],
        live_count=state["live_count"],
        accuracy=state["accuracy"],
        correct_count=state["correct_count"],
        chart_version=state["chart_version"],
    )


@app.route("/favicon.ico")
def favicon():
    """Avoid 404 noise for browser favicon requests."""
    return ("", 204)


@app.route("/outputs/<path:filename>")
def serve_output(filename: str):
    """Serve generated charts and CSV output files without stale caching."""
    response = make_response(send_from_directory(str(OUTPUT_DIR), filename))
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Classify a statement, persist it to live_reviews.csv, and update chart/stats."""
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Please enter a statement to classify."}), 400

    with STATE_LOCK:
        analyzer: SentimentAnalyzer = CORE["analyzer"]  # type: ignore[assignment]
        pred_df = analyzer.predict([text])
        prediction = pred_df.to_dict(orient="records")[0]

        live_csv = _get_live_reviews_path()
        live_df = _load_live_reviews(live_csv)
        sample_df = pd.read_csv(DATA_DIR / "sample_reviews.csv")
        max_sample_id = int(sample_df["id"].max()) if not sample_df.empty else 0
        max_live_id = int(live_df["id"].max()) if not live_df.empty else 0
        next_id = max(max_sample_id, max_live_id) + 1

        new_entry = {
            "id": next_id,
            "review_text": text,
            "predicted_sentiment": prediction["predicted_sentiment"],
            "confidence": prediction["confidence"],
            "prob_positive": prediction["prob_positive"],
            "prob_negative": prediction["prob_negative"],
            "prob_neutral": prediction["prob_neutral"],
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        updated_live_df = pd.concat(
            [live_df, pd.DataFrame([new_entry])], ignore_index=True
        )
        _save_live_reviews(updated_live_df, live_csv)

        state = build_dashboard_state(live_path=live_csv)

        added_row = {
            **new_entry,
            "actual_sentiment": "Live Input",
            "match": None,
            "source": "Live",
        }

        return jsonify(
            {
                **prediction,
                "entry": added_row,
                "total_reviews": state["total_reviews"],
                "sample_count": state["sample_count"],
                "live_count": state["live_count"],
                "summary": state["summary"],
                "summary_map": _summary_map(state["summary"]),  # type: ignore[arg-type]
                "chart_url": f"/outputs/sentiment_chart.png?v={state['chart_version']}",
            }
        )


@app.route("/api/reset-live", methods=["POST"])
def api_reset_live():
    """Remove persisted live statements and restore baseline sample-only chart/stats."""
    with STATE_LOCK:
        live_csv = _get_live_reviews_path()
        if live_csv.exists():
            live_csv.unlink()
        state = build_dashboard_state(live_path=live_csv)
        return jsonify(
            {
                "total_reviews": state["total_reviews"],
                "sample_count": state["sample_count"],
                "live_count": state["live_count"],
                "summary": state["summary"],
                "summary_map": _summary_map(state["summary"]),  # type: ignore[arg-type]
                "chart_url": f"/outputs/sentiment_chart.png?v={state['chart_version']}",
            }
        )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
