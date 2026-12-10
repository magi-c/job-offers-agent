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

# TODO: choose model
LLM_MODEL = os.getenv("LLM_MODEL", "openai:gpt-4o-mini") 
TOP_N = 10  # ile ofert pokazać w raporcie