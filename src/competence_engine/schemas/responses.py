"""API response schemas — explicit top-level fields for client consumption."""

from pydantic import BaseModel, Field

from competence_engine.schemas.evidence import EvidenceItem
from competence_engine.schemas.interview import Term


class TurnFeedback(BaseModel):
    """Returned after every participant response — surfaces engine analysis at the top level."""

    session_id: str = Field(..., description="Interview session ID")
    turn_id: str = Field(..., description="Turn that was just analysed")
    status: str = Field(..., description="Session status after analysis (ASK or COMPLETE)")
    completion_reason: str | None = Field(None, description="Why the session ended, if COMPLETE")
    is_complete: bool = Field(..., description="True when the session has ended")

    # ── What the engine found in this turn ───────────────────────────────
    extracted_evidence: list[EvidenceItem] = Field(
        default_factory=list,
        description="Evidence items extracted from this response, each linked to its source turn",
    )
    demonstrated_indicator_ids: list[str] = Field(
        default_factory=list,
        description="All indicator IDs demonstrated across the whole session so far",
    )
    missing_indicator_ids: list[str] = Field(
        default_factory=list,
        description="Indicator IDs still unresolved across the whole session",
    )
    evidence_confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Ratio of demonstrated indicators to total indicators (evidence sufficiency)",
    )

    # ── Next action ───────────────────────────────────────────────────────
    next_question: str | None = Field(
        None,
        description="Follow-up question targeting the highest-priority gap (None when complete)",
    )
    answer_score: int | None = Field(
        None, ge=1, le=10, description="Rating of the answer just given, 1-10 (None when not rated)"
    )
    better_answer: str | None = Field(None, description="Example of a stronger answer to the question just answered")
    coaching_tip: str | None = Field(
        None, description="One short suggestion for giving a stronger answer, based on the last answer"
    )
    correct: str | None = Field(None, description="Fact check of the answer just given: yes, no or unsure")
    terms: list[Term] = Field(default_factory=list, description="Key terms for the question just answered, defined")
    questions_asked: int = Field(..., description="Total questions asked including this turn")
    question_budget: int = Field(..., description="Maximum questions configured for the session")
