"""Ollama Provider implementation with strict JSON schema validation and bounded repair."""

import json
import logging
from typing import Any

import httpx
from pydantic import ValidationError

from competence_engine.providers import coaching
from competence_engine.providers.base import FALLBACK_FOLLOWUP, LLMProvider, Review, Summary
from competence_engine.providers.errors import (
    map_transport_error,
    raise_for_provider_status,
)
from competence_engine.schemas.evidence import EvidenceItem, ExtractionResult
from competence_engine.schemas.framework import CompetencyPack, Indicator
from competence_engine.schemas.interview import PlanItem, Turn

logger = logging.getLogger(__name__)


def _last_answer(turns: list[Turn]) -> str:
    return next((t.response for t in reversed(turns) if t.response), "") or ""


class OllamaProvider(LLMProvider):
    """Local Ollama provider for LLM evidence extraction and follow-up generation."""

    def __init__(
        self,
        model: str = "gemma4:e4b-it-qat",
        base_url: str = "http://localhost:11434",
        timeout: float = 30.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def extract_evidence(
        self,
        pack: CompetencyPack,
        turns: list[Turn],
        current_turn: Turn,
    ) -> ExtractionResult:
        all_indicators = [ind for dim in pack.dimensions for ind in dim.indicators]
        indicators_json = [
            {"id": ind.id, "description": ind.description, "required": ind.required}
            for ind in all_indicators
        ]

        system_prompt = (
            "You are an evidence extraction assistant for a developmental coaching interview. "
            "Analyze the participant response to identify demonstrated competency indicators. "
            "Return valid JSON matching this schema:\n"
            "{\n"
            '  "evidence_items": [\n'
            "    {\n"
            '      "indicator_id": "string",\n'
            '      "quote": "verbatim text from response",\n'
            '      "explanation": "why this demonstrates indicator",\n'
            '      "demonstrated": true\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "Rules:\n"
            "1. Only include evidence directly supported by verbatim text in the response.\n"
            "2. Do NOT invent actions or assume unstated context.\n"
            "3. Return ONLY valid JSON."
        )

        user_content = (
            f"Competency Framework Indicators:\n{json.dumps(indicators_json, indent=2)}\n\n"
            f"Current Participant Turn (turn_id={current_turn.turn_id}):\n"
            f'"{current_turn.response or ""}"'
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        raw_response = await self._call_ollama(messages, format_json=True, max_tokens=500)
        return self._parse_extraction_response(raw_response, current_turn.turn_id, all_indicators)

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
        raw = await self._call_ollama(messages, format_json=False, max_tokens=420)
        review = coaching.parse_review(raw, _last_answer(turns), planned_next)
        if not review.question:
            review.question = FALLBACK_FOLLOWUP
        return review

    async def generate_coaching_summary(self, turns: list[Turn], context: str) -> Summary | None:
        raw = await self._call_ollama(
            coaching.summary_messages(turns, context), format_json=False, max_tokens=520
        )
        return coaching.parse_summary(raw, _last_answer(turns))

    async def generate_plan(
        self, context: str, count: int, questions: list[str] | None = None
    ) -> list[PlanItem]:
        raw = await self._call_ollama(
            coaching.plan_messages(context, count, questions), format_json=False, max_tokens=900
        )
        return coaching.parse_plan(raw, count, questions)

    async def generate_opening(self, pack: CompetencyPack, context: str) -> str:
        if not context.strip():
            return pack.opening_question
        raw = await self._call_ollama(coaching.opening_messages(context, pack), format_json=False)
        return raw.strip().strip('"') or pack.opening_question

    async def _call_ollama(
        self,
        messages: list[dict[str, str]],
        format_json: bool = False,
        max_tokens: int = 280,
    ) -> str:
        url = f"{self.base_url}/api/chat"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            # A spoken coach needs short answers, fast. Without these Ollama loads the model's full context
            # window (65k tokens for some models: minutes on a laptop CPU) and lets thinking models ramble.
            "think": False,
            "keep_alive": "30m",
            "options": {"num_ctx": 4096, "num_predict": max_tokens, "temperature": 0.6},
        }
        if format_json:
            payload["format"] = "json"

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, json=payload)
        except httpx.HTTPError as error:
            raise map_transport_error(error, "Ollama") from error
        raise_for_provider_status(resp, "Ollama")
        data = resp.json()
        return str(data.get("message", {}).get("content", ""))

    def _parse_extraction_response(
        self,
        raw_text: str,
        source_turn_id: str,
        all_indicators: list[Indicator],
    ) -> ExtractionResult:
        all_ids = {ind.id for ind in all_indicators}
        try:
            parsed = json.loads(raw_text)
            raw_items = parsed.get("evidence_items", [])
            evidence_items: list[EvidenceItem] = []
            demonstrated_ids: set[str] = set()

            for item in raw_items:
                ind_id = str(item.get("indicator_id", ""))
                if ind_id in all_ids:
                    ev = EvidenceItem(
                        indicator_id=ind_id,
                        source_turn_id=source_turn_id,
                        quote=str(item.get("quote", "")),
                        explanation=str(item.get("explanation", "")),
                        demonstrated=bool(item.get("demonstrated", True)),
                    )
                    evidence_items.append(ev)
                    if ev.demonstrated:
                        demonstrated_ids.add(ind_id)

            missing_ids = sorted(list(all_ids - demonstrated_ids))
            return ExtractionResult(
                evidence_items=evidence_items,
                missing_indicator_ids=missing_ids,
            )
        except (json.JSONDecodeError, ValidationError) as e:
            logger.warning(f"Failed to parse Ollama extraction output: {e}")
            missing_ids = sorted(list(all_ids))
            return ExtractionResult(evidence_items=[], missing_indicator_ids=missing_ids)
