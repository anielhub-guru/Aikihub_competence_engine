"""Deterministic Fake LLM Provider for unit testing."""

from competence_engine.providers.base import LLMProvider
from competence_engine.schemas.evidence import EvidenceItem, ExtractionResult
from competence_engine.schemas.framework import CompetencyPack, Indicator
from competence_engine.schemas.interview import Turn


class DeterministicFakeProvider(LLMProvider):
    """Deterministic LLM provider that extracts evidence based on keyword heuristics."""

    def __init__(self, keyword_mapping: dict[str, list[str]] | None = None) -> None:
        """
        keyword_mapping: dict mapping indicator_id -> list of keywords.
        If a keyword is present in the response text, that indicator is marked as demonstrated.
        """
        self.keyword_mapping = keyword_mapping or {
            "ST-01": ["situation", "background", "problem", "incident", "context"],
            "ST-02": ["task", "objective", "goal", "responsibility", "assigned"],
            "AC-01": ["action", "diagnose", "investigate", "fix", "logs", "troubleshoot", "debug"],
            "AC-02": ["rationale", "trade-off", "why", "decided", "reason"],
            "RS-01": ["result", "outcome", "resolved", "fixed", "impact", "metrics"],
            "RS-02": ["learning", "post-mortem", "future", "prevent", "reflection"],
        }

    async def extract_evidence(
        self,
        pack: CompetencyPack,
        turns: list[Turn],
        current_turn: Turn,
    ) -> ExtractionResult:
        response_text = (current_turn.response or "").lower()
        extracted: list[EvidenceItem] = []
        demonstrated_ids: set[str] = set()

        # Check existing evidence across prior turns
        for turn in turns:
            for item in turn.evidence_extracted:
                if item.demonstrated:
                    demonstrated_ids.add(item.indicator_id)

        all_indicators = [ind for dim in pack.dimensions for ind in dim.indicators]

        for ind in all_indicators:
            keywords = self.keyword_mapping.get(ind.id, [ind.id.lower()])
            matching_kw = [kw for kw in keywords if kw in response_text]
            if matching_kw:
                item = EvidenceItem(
                    indicator_id=ind.id,
                    source_turn_id=current_turn.turn_id,
                    quote=f"Matched keywords ({', '.join(matching_kw)}) in response",
                    explanation=f"Demonstrates indicator {ind.id} ({ind.description})",
                    demonstrated=True,
                )
                extracted.append(item)
                demonstrated_ids.add(ind.id)

        missing = [ind.id for ind in all_indicators if ind.id not in demonstrated_ids]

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
        return f"Could you provide more details regarding {target_indicator.description.lower()}?"
