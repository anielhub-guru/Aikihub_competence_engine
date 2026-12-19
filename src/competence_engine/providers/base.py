"""Abstract Base Class for LLM Providers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from competence_engine.schemas.evidence import ExtractionResult
from competence_engine.schemas.framework import CompetencyPack, Indicator
from competence_engine.schemas.interview import PlanItem, Term, Turn


# Used when the model gives its checks but no usable follow-up question: never show raw model output as a question.
FALLBACK_FOLLOWUP = "Go a level deeper on that: how does it actually work, and when would it fail?"


@dataclass
class Review:
    """Feedback on the last answer plus the next question. Anything the model didn't give is None / empty."""

    question: str
    score: int | None = None
    tip: str | None = None
    better: str | None = None
    correct: str | None = None  # "yes" | "no" | "unsure"
    terms: list[Term] = field(default_factory=list)


@dataclass
class Summary:
    """End-of-session feedback; `score`, `better`, `correct` and `terms` are about the FINAL answer."""

    strength: str
    step: str
    score: int | None = None
    better: str | None = None
    correct: str | None = None
    terms: list[Term] = field(default_factory=list)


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
        target_indicator: Indicator | None,
        context: str = "",
        planned_next: str | None = None,
        probe: bool = False,
    ) -> Review:
        """Rate the last answer and write the next question. In a drill `planned_next` is the question to ask
        (the model may only rate and teach); `probe` asks for a depth question built from what they just said.
        Both have `target_indicator` None."""
        if planned_next:
            return Review(question=planned_next)
        if probe or target_indicator is None:
            return Review(question=FALLBACK_FOLLOWUP)
        return Review(question=await self.generate_followup(pack, turns, target_indicator, context))

    async def generate_coaching_summary(self, turns: list[Turn], context: str) -> Summary | None:
        """Model-written end-of-session feedback; None = use the templated one."""
        del turns, context
        return None

    async def generate_plan(
        self, context: str, count: int, questions: list[str] | None = None
    ) -> list[PlanItem]:
        """Write `count` drill questions from what the person said (their role, a job description), each with
        private notes on what a good answer covers. With `questions` the questions are fixed (a retake) and only
        the notes are written. [] = not supported / nothing usable."""
        del context, count, questions
        return []

    async def generate_opening(self, pack: CompetencyPack, context: str) -> str:
        """Opening question tailored to what the person said about themselves (default: the pack's own)."""
        del context
        return pack.opening_question
