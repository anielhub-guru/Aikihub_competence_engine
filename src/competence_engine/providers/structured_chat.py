"""Shared structured coaching behavior for remote chat transports."""

import json
from abc import abstractmethod

from pydantic import ValidationError

from competence_engine.providers.base import LLMProvider
from competence_engine.providers.errors import ProviderError
from competence_engine.schemas.evidence import EvidenceItem, ExtractionResult
from competence_engine.schemas.framework import CompetencyPack, Indicator
from competence_engine.schemas.interview import Turn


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
    ) -> str:
        del pack
        transcript = "\n".join(
            f"Q: {turn.question}\nA: {turn.response or '(no response)'}" for turn in turns
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "Write one concise, empathetic, open-ended interview follow-up. "
                    "Ask one question only and target the specified missing evidence."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Transcript:\n{transcript}\n\nMissing evidence:\n"
                    f"{target_indicator.id}: {target_indicator.description}"
                ),
            },
        ]
        question = (await self._complete(messages, json_mode=False)).strip().strip('"')
        if not question:
            raise ProviderError("empty_response", "The model returned an empty follow-up question.")
        return question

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
            if not quote or quote not in response_text:
                raise ValueError("evidence quote is not verbatim")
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
