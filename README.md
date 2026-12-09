# Sentiment Analysis System

A supervised machine learning text-classification system that classifies customer reviews and feedback statements into **Positive**, **Negative**, or **Neutral** categories, computes summary statistics, generates visual charts, tracks live user inputs, and verifies predictions on unseen test statements.

## Deploy on GitHub Pages (Works Directly from Static Hosting)

GitHub Pages only hosts static HTML/CSS/JavaScript (not Python servers). To ensure the deployed GitHub link works 100% interactively—including the **Live Sentiment Analyzer**, **persistent table updates (`localStorage`)**, and **dynamic Bar + Donut charts**—the trained `TF-IDF + Logistic Regression` model weights are exported into [`docs/model_data.json`](docs/model_data.json) and executed directly in the browser via [`docs/app.js`](docs/app.js).

### Steps to Upload & Deploy on GitHub
1. Create a new repository on GitHub and upload all files in this folder (including `docs/`, `index.html`, and `.github/`).
2. In your GitHub repository, go to **Settings → Pages**.
3. Under **Build and deployment**:
   - Either choose **Deploy from a branch** → branch **`main`** → folder **`/docs`** (or `/ (root)`), **or**
   - Choose **GitHub Actions** (uses [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml)).
4. Open your published `https://<username>.github.io/<repo-name>/` link — the full dashboard, live analyzer, table tracking, and charts will work immediately in any visitor's browser.

> If you update `data/training_data.csv`, `data/sample_reviews.csv`, or `main.py` test statements, regenerate the GitHub Pages bundle with:
> ```powershell
> C:\ProgramData\Anaconda3\python.exe export_static.py
> ```

---

## Project Structure

- [`docs/`](docs/) — Self-contained GitHub Pages static web app (`index.html`, `app.js`, `model_data.json`, `.nojekyll`).
- [`index.html`](index.html) — Root redirect to `./docs/` so both `/ (root)` and `/docs` GitHub Pages settings work.
- [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) — GitHub Actions workflow to deploy `docs/` to GitHub Pages.
- [`export_static.py`](export_static.py) — Exports trained scikit-learn TF-IDF + Logistic Regression weights and evaluation data to `docs/model_data.json`.
- [`app.py`](app.py) & [`templates/index.html`](templates/index.html) — Local/cloud Flask web server (`Procfile` & `requirements.txt` included for Python hosting like Render/Railway).
- [`sentiment_analyzer.py`](sentiment_analyzer.py) — Core ML training, classification, summary statistics, and Matplotlib chart module.
- [`main.py`](main.py) — CLI runner executing tasks (a)–(e) and supporting `--text` predictions.
- [`data/training_data.csv`](data/training_data.csv) & [`data/sample_reviews.csv`](data/sample_reviews.csv) — Training corpus (153 statements) and evaluation dataset (18 sample reviews).
- [`tests/test_sentiment_system.py`](tests/test_sentiment_system.py) — Automated `unittest` suite.

## Run Locally

### Local Web UI (Flask)
```powershell
.\run_web.bat
```
Then open http://127.0.0.1:5000 in your browser.

### Local CLI Pipeline (Tasks a–e)
```powershell
.\run.bat
```

### Automated Tests
```powershell
$env:PATH = "C:\ProgramData\Anaconda3;C:\ProgramData\Anaconda3\Library\bin;" + $env:PATH
python -m unittest discover -s tests -v
```
