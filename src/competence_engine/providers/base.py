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
        context: str = "",
    ) -> str:
        """Generate a natural follow-up question targeting a specific missing indicator."""
        pass

    async def generate_followup_with_tip(
        self,
        pack: CompetencyPack,
        turns: list[Turn],
        target_indicator: Indicator,
        context: str = "",
    ) -> tuple[int | None, str | None, str | None, str]:
        """Return (answer score 1-10, tip, model answer, follow-up question). Missing parts are None."""
        question = await self.generate_followup(pack, turns, target_indicator, context)
        return None, None, None, question

    async def generate_coaching_summary(
        self, turns: list[Turn], context: str
    ) -> tuple[str, str, int | None, str | None] | None:
        """Model-written (strength, next step, final-answer score, final model answer); None = templated."""
        del turns, context
        return None

    async def generate_opening(self, pack: CompetencyPack, context: str) -> str:
        """Opening question tailored to what the person said about themselves (default: the pack's own)."""
        del context
        return pack.opening_question
