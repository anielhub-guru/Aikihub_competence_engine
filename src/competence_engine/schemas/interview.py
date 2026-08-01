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


class Turn(BaseModel):
    turn_id: str = Field(..., description="Unique turn identifier (e.g., turn_1)")
    question: str = Field(..., description="Question delivered to participant")
    response: str | None = Field(None, description="Participant text response")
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
