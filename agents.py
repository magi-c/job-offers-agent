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

matcher = Agent(
    LLM_MODEL,
    output_type=MatchResult,
    system_prompt=(
        "Judge how well the job offer matches the candidate's CV. "
        "Provide a score from 0 to 100 and explain your reasoning. "
        "Consider required skills, experience level, and work mode. "
        "Be specific and do not invent skills that are not present in the CV. "
    ),
)


def match(offer: JobOffer, cv: str) -> MatchResult:
    prompt = f"CV:\n{cv}\n\nOFERTA (JSON):\n{offer.model_dump_json(indent=2)}"
    return matcher.run_sync(prompt).output