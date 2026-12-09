"""Automated unit and integration tests for the Sentiment Analysis System."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from app import app
from main import NEW_TEST_STATEMENTS
from sentiment_analyzer import (
    SentimentAnalyzer,
    compute_summary_statistics,
    plot_sentiment_distribution,
    preprocess_text,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"


class TestSentimentAnalysisSystem(unittest.TestCase):
    """Verify dataset requirements, classification accuracy, statistics, and charts."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.train_df = pd.read_csv(DATA_DIR / "training_data.csv")
        cls.reviews_df = pd.read_csv(DATA_DIR / "sample_reviews.csv")
        cls.analyzer = SentimentAnalyzer(random_state=42)
        cls.analyzer.train_from_csv(DATA_DIR / "training_data.csv")

    def test_dataset_minimum_size_and_no_leakage(self) -> None:
        self.assertGreaterEqual(len(self.reviews_df), 15)
        train_texts = {preprocess_text(t) for t in self.train_df["text"]}
        review_texts = {preprocess_text(t) for t in self.reviews_df["review_text"]}
        self.assertEqual(len(train_texts & review_texts), 0)

    def test_sample_reviews_classification(self) -> None:
        preds = self.analyzer.predict(self.reviews_df["review_text"].tolist())
        self.assertEqual(len(preds), len(self.reviews_df))
        self.assertTrue(
            set(preds["predicted_sentiment"]).issubset({"Positive", "Negative", "Neutral"})
        )
        accuracy = (
            preds["predicted_sentiment"].values
            == self.reviews_df["actual_sentiment"].values
        ).mean()
        self.assertGreaterEqual(accuracy, 0.85)

    def test_summary_statistics_sum_to_total(self) -> None:
        preds = self.analyzer.predict(self.reviews_df["review_text"].tolist())
        summary = compute_summary_statistics(preds)
        self.assertEqual(int(summary["Count"].sum()), len(self.reviews_df))
        self.assertAlmostEqual(float(summary["Percentage"].sum()), 100.0, places=1)

    def test_chart_generation(self) -> None:
        preds = self.analyzer.predict(self.reviews_df["review_text"].tolist())
        summary = compute_summary_statistics(preds)
        with tempfile.TemporaryDirectory() as tmpdir:
            chart_path = Path(tmpdir) / "test_chart.png"
            out = plot_sentiment_distribution(summary, chart_path)
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 1000)

    def test_three_new_statements(self) -> None:
        texts = [item[0] for item in NEW_TEST_STATEMENTS]
        expected = [item[1] for item in NEW_TEST_STATEMENTS]

        # Ensure new test statements are unseen in training data
        train_texts = {preprocess_text(t) for t in self.train_df["text"]}
        for t in texts:
            self.assertNotIn(preprocess_text(t), train_texts)

        preds = self.analyzer.predict(texts)
        self.assertEqual(preds["predicted_sentiment"].tolist(), expected)

    def test_web_app_routes_and_live_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            original_live_path = app.config.get("LIVE_REVIEWS_PATH")
            temp_live_csv = Path(tmpdir) / "live_reviews.csv"
            app.config["LIVE_REVIEWS_PATH"] = str(temp_live_csv)
            try:
                client = app.test_client()
                home_resp = client.get("/")
                self.assertEqual(home_resp.status_code, 200)
                self.assertIn(b"Sentiment Analysis System", home_resp.data)

                chart_resp = client.get("/outputs/sentiment_chart.png")
                self.assertEqual(chart_resp.status_code, 200)

                api_resp = client.post(
                    "/api/predict",
                    json={"text": "Amazing product, super fast delivery!"},
                )
                self.assertEqual(api_resp.status_code, 200)
                data = api_resp.get_json()
                self.assertEqual(data["predicted_sentiment"], "Positive")
                self.assertEqual(data["total_reviews"], 19)
                self.assertEqual(data["live_count"], 1)
                self.assertEqual(data["entry"]["id"], 19)
                self.assertEqual(data["summary_map"]["Positive"]["Count"], 8)
                self.assertTrue(temp_live_csv.exists())

                # Verify persisted live statement renders in HTML table on reload
                reload_resp = client.get("/")
                self.assertEqual(reload_resp.status_code, 200)
                self.assertIn(b"Amazing product, super fast delivery!", reload_resp.data)

                # Reset live entries and verify baseline is restored
                reset_resp = client.post("/api/reset-live")
                self.assertEqual(reset_resp.status_code, 200)
                reset_data = reset_resp.get_json()
                self.assertEqual(reset_data["total_reviews"], 18)
                self.assertEqual(reset_data["live_count"], 0)
                self.assertFalse(temp_live_csv.exists())

                bad_resp = client.post("/api/predict", json={"text": ""})
                self.assertEqual(bad_resp.status_code, 400)
            finally:
                app.config["LIVE_REVIEWS_PATH"] = original_live_path
                # Ensure baseline state & chart on disk are clean after test
                client = app.test_client()
                client.get("/")

    def test_github_pages_static_bundle_and_js_parity(self) -> None:
        docs_dir = PROJECT_DIR / "docs"
        for required_file in [
            PROJECT_DIR / "index.html",
            PROJECT_DIR / "requirements.txt",
            PROJECT_DIR / "Procfile",
            PROJECT_DIR / ".github" / "workflows" / "deploy-pages.yml",
            docs_dir / "index.html",
            docs_dir / "app.js",
            docs_dir / "model_data.json",
            docs_dir / ".nojekyll",
        ]:
            self.assertTrue(required_file.exists(), f"Missing {required_file}")

        bundle = json.loads((docs_dir / "model_data.json").read_text(encoding="utf-8"))
        self.assertEqual(len(bundle["sample_reviews"]), 18)
        self.assertEqual(len(bundle["verification"]), 3)

        # Verify JavaScript prediction logic in docs/app.js matches Python scikit-learn
        test_sentences = [
            "Amazing service! Everything worked smoothly and arrived early.",
            "Terrible experience, the app keeps crashing and support ignored me.",
            "The package was delivered on Wednesday afternoon as scheduled.",
            "The customer support was friendly and fast!",
        ]
        py_preds = self.analyzer.predict(test_sentences).to_dict(orient="records")

        node_script = f"""
        const fs = require('fs');
        const vm = require('vm');
        const code = fs.readFileSync({json.dumps(str(docs_dir / 'app.js'))}, 'utf8');
        const ctx = {{
            document: {{ addEventListener: () => {{}}, getElementById: () => ({{ addEventListener: () => {{}} }}) }},
            window: {{ addEventListener: () => {{}}, devicePixelRatio: 1 }},
            localStorage: {{ getItem: () => null, setItem: () => {{}}, removeItem: () => {{}} }},
            console,
            Math,
            Map,
            Array,
            JSON,
            Number,
            String,
            Object,
        }};
        vm.createContext(ctx);
        vm.runInContext(code, ctx);
        ctx._bundleJson = fs.readFileSync({json.dumps(str(docs_dir / 'model_data.json'))}, 'utf8');
        ctx._textsJson = {json.dumps(json.dumps(test_sentences))};
        const outJson = vm.runInContext(`
            MODEL_BUNDLE = JSON.parse(_bundleJson);
            JSON.stringify(JSON.parse(_textsJson).map(t => predictSentiment(t)));
        `, ctx);
        console.log(outJson);
        """
        proc = subprocess.run(
            ["node", "-e", node_script],
            capture_output=True,
            text=True,
            check=True,
        )
        js_preds = json.loads(proc.stdout.strip())

        for py_row, js_row in zip(py_preds, js_preds):
            self.assertEqual(js_row["predicted_sentiment"], py_row["predicted_sentiment"])
            self.assertAlmostEqual(js_row["confidence"], py_row["confidence"], delta=0.05)
            self.assertAlmostEqual(js_row["prob_positive"], py_row["prob_positive"], delta=0.05)
            self.assertAlmostEqual(js_row["prob_negative"], py_row["prob_negative"], delta=0.05)
            self.assertAlmostEqual(js_row["prob_neutral"], py_row["prob_neutral"], delta=0.05)


if __name__ == "__main__":
    unittest.main()
