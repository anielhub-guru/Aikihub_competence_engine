"""Shared structured coaching behavior for remote chat transports."""

import json
from abc import abstractmethod

from pydantic import ValidationError

from competence_engine.providers import coaching
from competence_engine.providers.base import LLMProvider, Review, Summary
from competence_engine.providers.errors import ProviderError
from competence_engine.schemas.evidence import EvidenceItem, ExtractionResult
from competence_engine.schemas.framework import CompetencyPack, Indicator
from competence_engine.schemas.interview import PlanItem, Turn


def _normalise(text: str) -> str:
    return " ".join("".join(c.lower() if c.isalnum() else " " for c in text).split())


def _is_verbatim(quote: str, response_text: str) -> bool:
    """Verbatim up to case, punctuation and spacing (speech transcripts vary in all three)."""
    return quote in response_text or _normalise(quote) in _normalise(response_text)


def _last_answer(turns: list[Turn]) -> str:
    return next((t.response for t in reversed(turns) if t.response), "") or ""


class StructuredChatProvider(LLMProvider):
    """Provider-independent prompting, validation, and one bounded JSON repair."""

    async def extract_evidence(
        self,
        pack: CompetencyPack,
        turns: list[Turn],
        current_turn: Turn,
    ) -> ExtractionResult:
        del turns
        indicators = [
            indicator for dimension in pack.dimensions for indicator in dimension.indicators
        ]
        indicator_data = [
            {
                "id": indicator.id,
                "description": indicator.description,
                "required": indicator.required,
            }
            for indicator in indicators
        ]
        messages = [
            {
                "role": "system",
                "content": (
                    "Extract evidence for a developmental coaching interview. "
                    "Return only JSON with an evidence_items array. Each item must contain "
                    "indicator_id, quote, explanation, and demonstrated. A quote must be "
                    "verbatim from the participant response. Never "
                    "invent or infer an unstated action or result."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Indicators:\n{json.dumps(indicator_data, indent=2)}\n\n"
                    f"Participant response for {current_turn.turn_id}:\n"
                    f"{current_turn.response or ''}"
                ),
            },
        ]
        raw_response = await self._complete(messages, json_mode=True)
        try:
            return self._parse_extraction(raw_response, current_turn, indicators)
        except (json.JSONDecodeError, TypeError, ValidationError, ValueError):
            repair_messages = [
                {
                    "role": "system",
                    "content": (
                        "Repair the supplied output. Return only valid JSON with an evidence_items "
                        "array. Preserve only claims and verbatim quotes supported by the "
                        "participant."
                    ),
                },
                {
                    "role": "user",
                    "content": raw_response[:8000],
                },
            ]
            repaired = await self._complete(repair_messages, json_mode=True)
            try:
                return self._parse_extraction(repaired, current_turn, indicators)
            except (json.JSONDecodeError, TypeError, ValidationError, ValueError) as error:
                raise ProviderError(
                    "malformed_response",
                    "The model returned invalid structured evidence after one repair attempt.",
                ) from error

    async def generate_followup(
        self,
        pack: CompetencyPack,
        turns: list[Turn],
        target_indicator: Indicator,
        context: str = "",
    ) -> str:
        return (await self.generate_followup_with_tip(pack, turns, target_indicator, context)).question

    async def generate_followup_with_tip(
        self,
        pack: CompetencyPack,
        turns: list[Turn],
        target_indicator: Indicator | None,
        context: str = "",
        planned_next: str | None = None,
        probe: bool = False,
    ) -> Review:
        del pack
        messages = coaching.followup_messages(turns, target_indicator, context, planned_next, probe)
        review = coaching.parse_review(
            await self._complete(messages, json_mode=False), _last_answer(turns), planned_next
        )
        if not review.question:
            raise ProviderError("empty_response", "The model returned an empty follow-up question.")
        return review

    async def generate_coaching_summary(self, turns: list[Turn], context: str) -> Summary | None:
        return coaching.parse_summary(
            await self._complete(coaching.summary_messages(turns, context), json_mode=False),
            _last_answer(turns),
        )

    async def generate_plan(
        self, context: str, count: int, questions: list[str] | None = None
    ) -> list[PlanItem]:
        raw = await self._complete(coaching.plan_messages(context, count, questions), json_mode=False)
        return coaching.parse_plan(raw, count, questions)

    async def generate_opening(self, pack: CompetencyPack, context: str) -> str:
        if not context.strip():
            return pack.opening_question
        question = (
            await self._complete(coaching.opening_messages(context, pack), json_mode=False)
        ).strip().strip('"')
        return question or pack.opening_question

    def _parse_extraction(
        self,
        raw_text: str,
        current_turn: Turn,
        indicators: list[Indicator],
    ) -> ExtractionResult:
        clean_text = raw_text.strip()
        if clean_text.startswith("```"):
            lines = clean_text.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            clean_text = "\n".join(lines).strip()

        parsed = json.loads(clean_text)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("evidence_items"), list):
            raise ValueError("evidence_items must be a list")

        response_text = current_turn.response or ""
        indicator_ids = {indicator.id for indicator in indicators}
        evidence_items: list[EvidenceItem] = []
        demonstrated_ids: set[str] = set()
        for raw_item in parsed["evidence_items"]:
            if not isinstance(raw_item, dict):
                raise ValueError("evidence item must be an object")
            indicator_id = str(raw_item.get("indicator_id", ""))
            quote = str(raw_item.get("quote", "")).strip()
            demonstrated = raw_item.get("demonstrated") is True
            if indicator_id not in indicator_ids or not demonstrated:
                continue
            if not quote or not _is_verbatim(quote, response_text):
                # A small model paraphrased. Ignore this one item instead of failing the whole answer.
                continue
            item = EvidenceItem(
                indicator_id=indicator_id,
                source_turn_id=current_turn.turn_id,
                quote=quote,
                explanation=str(raw_item.get("explanation", "")).strip(),
                demonstrated=True,
            )
            evidence_items.append(item)
            demonstrated_ids.add(indicator_id)

        return ExtractionResult(
            evidence_items=evidence_items,
            missing_indicator_ids=sorted(indicator_ids - demonstrated_ids),
        )

    @abstractmethod
    async def _complete(self, messages: list[dict[str, str]], json_mode: bool) -> str:
        """Return assistant text from the concrete transport."""
        raise NotImplementedError
