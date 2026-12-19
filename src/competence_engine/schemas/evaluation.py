"""Pydantic schemas for Final Deterministic Evaluation and Coaching Summaries."""

from pydantic import BaseModel, Field

from competence_engine.schemas.evidence import EvidenceItem
from competence_engine.schemas.interview import Term


class DimensionEvaluation(BaseModel):
    dimension_id: str = Field(..., description="Dimension ID")
    name: str = Field(..., description="Dimension name")
    weight: float = Field(..., description="Dimension weight")
    score: float = Field(..., ge=0.0, le=1.0, description="Calculated score (0.0 to 1.0)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Evidence sufficiency confidence (0.0 to 1.0)")
    demonstrated_indicators: list[str] = Field(default_factory=list, description="IDs of demonstrated indicators")
    missing_indicators: list[str] = Field(default_factory=list, description="IDs of missing indicators")
    evidence: list[EvidenceItem] = Field(default_factory=list, description="Evidence items for this dimension")


class CoachingSummary(BaseModel):
    key_strength: str = Field(..., description="Observed primary strength based on evidence")
    next_improvement: str = Field(..., description="Single focused recommendation for next improvement")


class AnswerReview(BaseModel):
    """One question and answer, side by side with the coach's rating and a stronger example."""

    question: str
    answer: str
    score: int | None = Field(None, ge=1, le=10)
    tip: str | None = None
    better_answer: str | None = None
    correct: str | None = None
    terms: list[Term] = Field(default_factory=list)
    probe: bool = False


class CompletedEvaluation(BaseModel):
    session_id: str = Field(..., description="Interview session ID")
    framework_id: str = Field(..., description="Competency pack framework ID")
    overall_score: float = Field(..., ge=0.0, le=1.0, description="Deterministic overall proficiency score")
    evidence_confidence: float = Field(..., ge=0.0, le=1.0, description="Overall evidence-sufficiency confidence")
    dimensions: list[DimensionEvaluation] = Field(default_factory=list)
    coaching_summary: CoachingSummary = Field(...)
    answers: list[AnswerReview] = Field(default_factory=list, description="Each answer next to a stronger example")
