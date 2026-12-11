# Job Offers Agent

An AI agent that reads job offers, extracts structured data from them, scores each offer against your CV and writes a daily ranking. A small TensorFlow model learns from your own "interested / not interested" ratings and adds its score to the report.

**Stack:** Python 3.12 · pydantic / pydantic-ai · Google Gemini · SQLite · TensorFlow / Keras · scikit-learn

## How it works

1. You save job offers as `.txt` files in `offers/`.
2. `run.py` processes every new offer:
   - an **extraction agent** turns the raw text into a `JobOffer` (title, company, location, work mode, seniority, salary, skills),
   - a **matching agent** compares it with `cv.md` and returns a `MatchResult` (score 0–100, matched and missing skills, reason),
   - the result is saved in `jobs.db`. Offers already in the database are skipped, so the LLM is never paid twice for the same text.
3. If a trained model exists, it adds a "probability you're interested" score to every offer.
4. The top offers are written to `report.md`.
5. `rate.py` collects your ratings and `train.py` trains the preference model on them.
6. `baseline.py` checks whether the TensorFlow model is better than simpler approaches (scikit-learn).

## Project structure

| File | Purpose |
| --- | --- |
| `config.py` | Paths and settings; loads `.env` |
| `models.py` | Pydantic models `JobOffer` and `MatchResult` |
| `sources.py` | Reads offers from `offers/*.txt` (id = hash of the content) |
| `agents.py` | pydantic-ai agents: extraction and CV matching |
| `db.py` | SQLite storage (`jobs.db`, one `offers` table) |
| `run.py` | Main pipeline: process new offers, apply the model, write the report |
| `rate.py` | Interactive rating of offers in the terminal |
| `ml.py` | TensorFlow model: text vectorisation + small dense network |
| `train.py` | Trains the model on your ratings and saves `preference_model.keras` |
| `baseline.py` | Compares the TensorFlow model with scikit-learn baselines using cross-validation |

Generated at runtime: `jobs.db`, `report.md`, `preference_model.keras`.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install scikit-learn   # needed only for baseline.py
```

Create `.env` next to `config.py`:

```
LLM_MODEL=google:gemini-3.5-flash
GOOGLE_API_KEY=your-key

# optional: quieter output
PYDANTIC_AI_NO_BANNER=1
TF_CPP_MIN_LOG_LEVEL=2
TF_ENABLE_ONEDNN_OPTS=0
```

Get a free Gemini API key at [aistudio.google.com](https://aistudio.google.com). Then put your CV as plain text in `cv.md`.

`.env`, `cv.md`, `offers/` and the generated files contain private data and should stay out of Git.

## Usage

```powershell
python run.py      # process new offers and write report.md
python rate.py     # rate offers: y = interested, n = not, Enter = skip, q = quit
python train.py    # train the preference model (needs at least 10 ratings, both y and n)
python baseline.py # compare the model with scikit-learn baselines
```

After training, run `python run.py` again and each offer in the report shows both scores, for example `Match (LLM): 78/100 · model: 64%`.

## Baseline comparison (scikit-learn)

`baseline.py` answers one question: does the TensorFlow model actually add anything? It scores four approaches on your ratings with stratified cross-validation, so every offer is judged by a model that did not see it during training:

| Model | What it shows |
| --- | --- |
| Majority class | Always gives the more common answer; the floor every model must beat |
| LLM score alone | Whether the 0–100 LLM match score already predicts your choices, with no training |
| TF-IDF + logistic regression (scikit-learn) | A classic, fast, explainable text classifier on the same input text |
| TensorFlow model | The `ml.py` model, trained and tested the same way |

For each one it prints accuracy and ROC AUC (0.5 = random, 1.0 = perfect ranking). If logistic regression matches the TensorFlow model, the simpler model is enough for the current amount of data. It needs at least 10 ratings with at least 2 `y` and 2 `n`; with a few dozen ratings, differences of about 0.1 are still noise.

## Limitations

- **Gemini free tier:** a limited number of requests per minute and per day. Each offer uses 2 requests, so `run.py` waits 30 seconds after every offer. Offers that fail (429 or 503 errors) are not saved and are retried on the next run.
- **Preference model:** it needs a few dozen ratings before its scores mean much. With 20 or more ratings, training also reports `val_accuracy`.
- **Text normalisation:** the model's input has Polish diacritics removed (`ą` → `a`), which avoids an encoding error when Keras saves the model on Windows.

## Possible extensions

- More offer sources: links, RSS feeds, official job-board APIs
- One LLM call per offer instead of two (half the API usage)
- Ranking by a combined LLM + model score
- Notifications e-mail and a Streamlit UI
- Tests, CI/CD, Docker and deployment on AWS
