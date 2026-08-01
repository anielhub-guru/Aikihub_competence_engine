"""Provider errors with stable, secret-safe categories."""

import httpx


class ProviderError(RuntimeError):
    """A model-provider failure safe to expose to an engine client."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def raise_for_provider_status(response: httpx.Response, provider: str) -> None:
    """Map upstream HTTP status codes without reflecting response bodies or headers."""
    if response.is_success:
        return
    status = response.status_code
    if status in {401, 403}:
        raise ProviderError("authentication", f"{provider} rejected the configured API key.")
    if status == 404:
        raise ProviderError("model_not_found", f"{provider} could not find the configured model.")
    if status == 429:
        raise ProviderError("rate_limited", f"{provider} rate limit reached; retry later.")
    if status in {408, 504}:
        raise ProviderError("timeout", f"{provider} timed out while generating a response.")
    if status in {502, 503}:
        raise ProviderError("unavailable", f"{provider} is temporarily unavailable.")
    raise ProviderError("upstream_error", f"{provider} request failed with HTTP {status}.")


def map_transport_error(error: httpx.HTTPError, provider: str) -> ProviderError:
    """Convert transport failures to stable errors without including request details."""
    if isinstance(error, httpx.TimeoutException):
        return ProviderError("timeout", f"{provider} timed out while generating a response.")
    return ProviderError("unavailable", f"{provider} could not be reached.")
