"""Pydantic schemas for Evidence Items and LLM Evidence Extraction."""

from pydantic import BaseModel, Field


class EvidenceItem(BaseModel):
    indicator_id: str = Field(..., description="Target indicator ID (e.g., ST-01)")
    indicator_description: str = Field("", description="Human-readable indicator description")
    source_turn_id: str = Field(..., description="ID of the participant turn where evidence was observed")
    quote: str = Field(..., description="Direct verbatim quote or close paraphrase from the response")
    explanation: str = Field(..., description="Explanation of how the quoted response demonstrates the indicator")
    demonstrated: bool = Field(True, description="Whether the evidence demonstrates the indicator")


class ExtractionResult(BaseModel):
    evidence_items: list[EvidenceItem] = Field(default_factory=list, description="Extracted evidence items")
    missing_indicator_ids: list[str] = Field(default_factory=list, description="IDs of unresolved indicators")
