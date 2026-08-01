"""Abstract Base Class for LLM Providers."""

from abc import ABC, abstractmethod

from competence_engine.schemas.evidence import ExtractionResult
from competence_engine.schemas.framework import CompetencyPack, Indicator
from competence_engine.schemas.interview import Turn


class LLMProvider(ABC):
    """Abstract provider interface for evidence extraction and question generation."""

    @abstractmethod
    async def extract_evidence(
        self,
        pack: CompetencyPack,
        turns: list[Turn],
        current_turn: Turn,
    ) -> ExtractionResult:
        """Extract structured evidence items from participant turn."""
        pass

    @abstractmethod
    async def generate_followup(
        self,
        pack: CompetencyPack,
        turns: list[Turn],
        target_indicator: Indicator,
    ) -> str:
        """Generate a natural follow-up question targeting a specific missing indicator."""
        pass
