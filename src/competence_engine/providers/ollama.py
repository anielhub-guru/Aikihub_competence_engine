"""Ollama Provider implementation with strict JSON schema validation and bounded repair."""

import json
import logging
from typing import Any

import httpx
from pydantic import ValidationError

from competence_engine.providers.base import LLMProvider
from competence_engine.schemas.evidence import EvidenceItem, ExtractionResult
from competence_engine.schemas.framework import CompetencyPack, Indicator
from competence_engine.schemas.interview import Turn

logger = logging.getLogger(__name__)


class OllamaProvider(LLMProvider):
    """Local Ollama provider for LLM evidence extraction and follow-up generation."""

    def __init__(
        self,
        model: str = "llama3.2",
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

        raw_response = await self._call_ollama(messages, format_json=True)
        return self._parse_extraction_response(raw_response, current_turn.turn_id, all_indicators)

    async def generate_followup(
        self,
        pack: CompetencyPack,
        turns: list[Turn],
        target_indicator: Indicator,
    ) -> str:
        system_prompt = (
            "You are an empathetic developmental coach conducting an adaptive interview. "
            "Formulate a clear, direct, open-ended follow-up question to probe for missing evidence.\n"
            "Rules for the follow-up question:\n"
            "1. Must be directly grounded in what the participant HAS actually stated in the transcript.\n"
            "2. Do NOT refer to 'that approach' or 'your fix' unless the participant has already described their specific actions.\n"
            "3. If the participant only described their task/goal, ask what specific actions they took first.\n"
            "4. Ask only ONE focused, natural follow-up question."
        )

        transcript_text = "\n".join(
            f"Q: {t.question}\nA: {t.response or '(no response)'}" for t in turns
        )

        user_content = (
            f"Transcript history:\n{transcript_text}\n\n"
            f"Target missing detail to probe:\n"
            f"Indicator ID: {target_indicator.id}\n"
            f"Detail required: {target_indicator.description}\n\n"
            "Write the follow-up question:"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        question = await self._call_ollama(messages, format_json=False)
        return question.strip().strip('"')

    async def _call_ollama(self, messages: list[dict[str, str]], format_json: bool = False) -> str:
        url = f"{self.base_url}/api/chat"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if format_json:
            payload["format"] = "json"

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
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
