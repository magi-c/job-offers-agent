import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
OFFERS_DIR = BASE_DIR / "offers"
CV_PATH = BASE_DIR / "cv.md"
DB_PATH = BASE_DIR / "jobs.db"
REPORT_PATH = BASE_DIR / "report.md"
MODEL_PATH = BASE_DIR / "preference_model.keras"

LLM_MODEL = os.getenv("LLM_MODEL", "google:gemini-3.5-flash")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise RuntimeError("GOOGLE_API_KEY is missing - check your .env file")

TOP_N = 10  # ile ofert pokazać w raporcie