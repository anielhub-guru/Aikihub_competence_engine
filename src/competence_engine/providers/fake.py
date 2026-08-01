"""Deterministic Fake LLM Provider — keyword-based extraction with context-aware follow-ups."""

from competence_engine.providers.base import LLMProvider
from competence_engine.schemas.evidence import EvidenceItem, ExtractionResult
from competence_engine.schemas.framework import CompetencyPack, Indicator
from competence_engine.schemas.interview import Turn

# Maps every indicator ID to: (keywords, follow-up question template)
# The template is used by generate_followup to produce contextually relevant questions.
_INDICATOR_TEMPLATES: dict[str, tuple[list[str], str]] = {
    "ST-01": (
        ["situation", "background", "problem", "incident", "context", "scenario"],
        "To make sure I understand the full picture — could you briefly describe the situation "
        "or context that led to this challenge?",
    ),
    "ST-02": (
        ["task", "objective", "goal", "responsibility", "assigned", "role", "owned"],
        "What specifically was *your* responsibility in that situation? "
        "What were you personally trying to achieve?",
    ),
    "AC-01": (
        [
            "action", "diagnosed", "investigated", "fixed", "logs", "troubleshot",
            "debugged", "checked", "inspected", "ran", "deployed", "implemented",
        ],
        "Walk me through the specific steps you took to investigate or address that — "
        "what did you actually do first, second, and so on?",
    ),
    "AC-02": (
        ["rationale", "trade-off", "why", "decided", "reason", "chose", "because", "approach"],
        "What specific technical approach or fix did you decide on, and why did you choose that option over alternatives?",
    ),
    "RS-01": (
        ["result", "outcome", "resolved", "fixed", "impact", "metrics", "improved", "achieved"],
        "What was the end result? How did things look after you finished?",
    ),
    "RS-02": (
        [
            "learning", "post-mortem", "future", "prevent", "reflection",
            "retrospective", "takeaway", "lesson", "next time",
        ],
        "Looking back, what did you learn from this, and how has it changed "
        "how you approach similar problems?",
    ),
}


class DeterministicFakeProvider(LLMProvider):
    """
    Deterministic LLM provider for fast, reproducible tests.

    Evidence extraction:
    - Only looks at the *current* response text (not prior turns — the engine
      deduplicates across turns).
    - Uses indicator-level keyword lists; evidence is only emitted when at least
      one keyword matches in the response.

    Follow-up generation:
    - Uses a per-indicator contextual template so the question feels natural and
      targeted rather than generic.
    - Falls back to a generic probe when the indicator is not in the template map.
    """

    def __init__(self, keyword_mapping: dict[str, list[str]] | None = None) -> None:
        # Allow tests to inject a custom mapping; default to the shared templates.
        if keyword_mapping is not None:
            self.keyword_mapping = keyword_mapping
        else:
            self.keyword_mapping = {
                ind_id: keywords
                for ind_id, (keywords, _) in _INDICATOR_TEMPLATES.items()
            }

    async def extract_evidence(
        self,
        pack: CompetencyPack,
        turns: list[Turn],
        current_turn: Turn,
    ) -> ExtractionResult:
        response_text = (current_turn.response or "").lower()

        # Build the set of indicators *already demonstrated in previous turns*
        # so we don't re-emit duplicate evidence items for the same indicator.
        already_demonstrated: set[str] = set()
        for turn in turns:
            if turn.turn_id == current_turn.turn_id:
                continue
            for item in turn.evidence_extracted:
                if item.demonstrated:
                    already_demonstrated.add(item.indicator_id)

        all_indicators = [ind for dim in pack.dimensions for ind in dim.indicators]
        extracted: list[EvidenceItem] = []
        demonstrated_this_turn: set[str] = set()

        for ind in all_indicators:
            # Skip indicators already proven in earlier turns
            if ind.id in already_demonstrated:
                continue
            keywords = self.keyword_mapping.get(ind.id, [ind.id.lower()])
            matching_kw = [kw for kw in keywords if kw in response_text]
            if matching_kw:
                # Find the verbatim sentence(s) containing a matched keyword
                sentences = [
                    s.strip()
                    for s in response_text.replace(".", ". ").split(". ")
                    if any(kw in s for kw in matching_kw)
                ]
                quote = sentences[0] if sentences else f"({', '.join(matching_kw)})"
                extracted.append(
                    EvidenceItem(
                        indicator_id=ind.id,
                        source_turn_id=current_turn.turn_id,
                        quote=quote,
                        explanation=(
                            f"Keyword(s) [{', '.join(matching_kw)}] observed in response — "
                            f"supports indicator: {ind.description}"
                        ),
                        demonstrated=True,
                    )
                )
                demonstrated_this_turn.add(ind.id)

        all_demonstrated = already_demonstrated | demonstrated_this_turn
        missing = [ind.id for ind in all_indicators if ind.id not in all_demonstrated]

        return ExtractionResult(
            evidence_items=extracted,
            missing_indicator_ids=missing,
        )

    async def generate_followup(
        self,
        pack: CompetencyPack,
        turns: list[Turn],
        target_indicator: Indicator,
    ) -> str:
        """Return a contextually targeted follow-up question for the missing indicator."""
        _, template = _INDICATOR_TEMPLATES.get(
            target_indicator.id, ([], "Could you tell me more about that?")
        )
        return template
