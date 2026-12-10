from pydantic_ai import Agent

from config import LLM_MODEL
from models import JobOffer, MatchResult

extractor = Agent(
    LLM_MODEL,
    output_type=JobOffer,
    system_prompt=(
    "You are extracting data from job adverts. Use only the information from the text."
        "If something is missing, leave the field blank or enter 'unknown'."
        "List your skills briefly, e.g. 'Python', 'AWS', 'TensorFlow'."
    ),
)


def extract(text: str) -> JobOffer:
    return extractor.run_sync(text).output