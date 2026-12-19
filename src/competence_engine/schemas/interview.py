"""Pydantic schemas for Interview Sessions, Turns, and State Transitions."""

from datetime import UTC, datetime
from enum import Enum

from pydantic import BaseModel, Field

from competence_engine.schemas.evidence import EvidenceItem


class SessionStatus(str, Enum):
    START = "START"
    ASK = "ASK"
    ANALYZE = "ANALYZE"
    FOLLOW_UP = "FOLLOW_UP"
    COMPLETE = "COMPLETE"


class CompletionReason(str, Enum):
    EVIDENCE_SUFFICIENT = "EVIDENCE_SUFFICIENT"
    QUESTION_BUDGET_EXHAUSTED = "QUESTION_BUDGET_EXHAUSTED"
    MANUAL_TERMINATION = "MANUAL_TERMINATION"
    INSUFFICIENT_PARTICIPANT_RESPONSE = "INSUFFICIENT_PARTICIPANT_RESPONSE"


class Term(BaseModel):
    """A key term and a one-line plain definition, shown to the person as a quick-read tooltip."""

    term: str = Field(..., description="The word or concept")
    definition: str = Field(..., description="One-line plain-English definition")


class PlanItem(BaseModel):
    """One planned question of a drill, written when the session starts."""

    question: str = Field(..., description="The question to ask")
    covers: list[str] = Field(
        default_factory=list,
        description="Private notes for the judge: what a good answer includes. Never shown as 'the answer'.",
    )


class Turn(BaseModel):
    turn_id: str = Field(..., description="Unique turn identifier (e.g., turn_1)")
    question: str = Field(..., description="Question delivered to participant")
    response: str | None = Field(None, description="Participant text response")
    answer_score: int | None = Field(None, description="Coach's 1-10 rating of the response to this turn")
    coaching_tip: str | None = Field(None, description="Advice for a stronger answer to this turn's question")
    better_answer: str | None = Field(None, description="Example of a stronger answer to this turn's question")
    correct: str | None = Field(None, description="Fact check of the response: yes, no or unsure")
    terms: list[Term] = Field(default_factory=list, description="Key terms for this question, defined")
    covers: list[str] = Field(default_factory=list, description="Private notes on what a good answer covers (drill)")
    probe: bool = Field(False, description="Drill: an adaptive depth probe built from the previous answer, not a planned question")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    evidence_extracted: list[EvidenceItem] = Field(default_factory=list)


class InterviewSession(BaseModel):
    session_id: str = Field(..., description="Unique UUID for this interview session")
    framework_id: str = Field(..., description="Competency pack ID used for this session")
    participant_id: str = Field("anonymous", description="Participant or candidate identifier")
    status: SessionStatus = Field(SessionStatus.START, description="Current state machine status")
    current_turn: int = Field(1, description="Current turn number (1-based)")
    questions_asked: int = Field(0, description="Total questions asked so far")
    question_budget: int = Field(4, description="Maximum question limit configured")
    turns: list[Turn] = Field(default_factory=list, description="History of turns")
    evidence: list[EvidenceItem] = Field(default_factory=list, description="All accumulated evidence items")
    completion_reason: CompletionReason | None = Field(None, description="Reason for session completion")
    coaching_summary: dict | None = Field(None, description="Cached model-written coaching summary")
    plan: list[PlanItem] = Field(
        default_factory=list, description="Drill: the questions written at launch, asked in order (empty = free flow)"
    )
    probes: bool = Field(
        False, description="Drill: ask an adaptive depth probe after each planned opener (off for retakes)"
    )
    participant_context: str = Field(
        "", description="What the participant said about themselves and their goal (steers the questions)"
    )
