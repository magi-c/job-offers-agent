from typing import Literal

from pydantic import BaseModel, Field


class JobOffer(BaseModel):
    """Catalogued data from job offers."""
    title: str
    company: str
    location: str | None = None
    work_mode: Literal["remote", "hybrid", "onsite", "unknown"] = "unknown"
    seniority: Literal["junior", "mid", "senior", "lead", "unknown"] = "unknown"
    salary_min: int | None = Field(None, description="The lowest monthly salary")
    salary_max: int | None = Field(None, description="The highest monthly salary")
    currency: str | None = None
    required_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)


class MatchResult(BaseModel):
    """Assessment of job offer match to CV."""
    score: int = Field(ge=0, le=100)
    matched_skills: list[str]
    missing_skills: list[str]
    reason: str = Field(description="Justification in 1-2 sentences")