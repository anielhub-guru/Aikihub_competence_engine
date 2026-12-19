"""Pydantic schemas for Competency Packs, Dimensions, and Indicators."""

import math
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator


class Indicator(BaseModel):
    id: str = Field(..., description="Unique indicator identifier (e.g., ST-01)")
    description: str = Field(..., description="Behavioral detail or evidence criterion")
    required: bool = Field(True, description="Whether this indicator is required for baseline proficiency")


class Dimension(BaseModel):
    id: str = Field(..., description="Unique dimension identifier (e.g., situation_task)")
    name: str = Field(..., description="Human-readable dimension name")
    weight: float = Field(..., ge=0.0, le=1.0, description="Relative weight in final score aggregation")
    description: str = Field(..., description="Dimension description and purpose")
    indicators: list[Indicator] = Field(..., min_length=1, description="Indicators for this dimension")

    @model_validator(mode="after")
    def validate_unique_indicator_ids(self) -> Self:
        indicator_ids = [ind.id for ind in self.indicators]
        if len(indicator_ids) != len(set(indicator_ids)):
            raise ValueError(f"Duplicate indicator IDs found in dimension '{self.id}'")
        return self


class CompetencyPack(BaseModel):
    id: str = Field(..., description="Unique pack identifier (e.g., star_problem_solving)")
    name: str = Field(..., description="Human-readable pack title")
    description: str = Field(..., description="High-level competency pack description")
    opening_question: str = Field(..., description="Configured initial question to start the interview")
    mode: Literal["freeflow", "drill"] = Field(
        "freeflow",
        description="freeflow: every question follows from the last answer. "
        "drill: a question list is written when the session starts and asked in order.",
    )
    max_question_budget: int = Field(4, ge=1, le=10, description="Maximum turns/questions allowed")
    dimensions: list[Dimension] = Field(..., min_length=1, description="Dimensions defining this competency")

    @model_validator(mode="after")
    def validate_weights_and_ids(self) -> Self:
        dim_ids = [dim.id for dim in self.dimensions]
        if len(dim_ids) != len(set(dim_ids)):
            raise ValueError(f"Duplicate dimension IDs found in pack '{self.id}'")

        total_weight = sum(dim.weight for dim in self.dimensions)
        if not math.isclose(total_weight, 1.0, abs_tol=1e-3):
            raise ValueError(f"Total dimension weights must sum to 1.0 (got {total_weight:.3f})")

        all_indicators: list[str] = []
        for dim in self.dimensions:
            all_indicators.extend(ind.id for ind in dim.indicators)
        if len(all_indicators) != len(set(all_indicators)):
            raise ValueError(f"Duplicate indicator IDs found across dimensions in pack '{self.id}'")

        return self
