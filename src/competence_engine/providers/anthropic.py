"""Anthropic Messages API provider."""

from typing import Any

import httpx

from competence_engine.providers.errors import (
    ProviderError,
    map_transport_error,
    raise_for_provider_status,
)
from competence_engine.providers.structured_chat import StructuredChatProvider


class AnthropicProvider(StructuredChatProvider):
    """Native Anthropic Messages API transport."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://api.anthropic.com/v1",
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.client = client

    async def _complete(self, messages: list[dict[str, str]], json_mode: bool) -> str:
        del json_mode
        system_parts = [message["content"] for message in messages if message["role"] == "system"]
        conversation = [message for message in messages if message["role"] != "system"]
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 1200,
            "messages": conversation,
            "temperature": 0,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        headers = {
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            "x-api-key": self.api_key,
        }
        try:
            if self.client is not None:
                response = await self.client.post(
                    f"{self.base_url}/messages",
                    json=payload,
                    headers=headers,
                    timeout=self.timeout,
                )
            else:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(
                        f"{self.base_url}/messages",
                        json=payload,
                        headers=headers,
                    )
        except httpx.HTTPError as error:
            raise map_transport_error(error, "Anthropic") from error

        raise_for_provider_status(response, "Anthropic")
        try:
            data = response.json()
            content = data["content"]
            if not isinstance(content, list):
                raise TypeError("content must be a list")
            return "".join(
                str(block.get("text", ""))
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ProviderError(
                "malformed_response",
                "Anthropic returned an invalid Messages API response.",
            ) from error
