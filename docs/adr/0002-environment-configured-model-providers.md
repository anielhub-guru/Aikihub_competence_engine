# 2. Environment-Configured Model Providers

Date: 2026-08-01

## Status

Accepted

## Context

The engine currently isolates model-dependent behavior behind `LLMProvider`, but
only includes local Ollama inference and a deterministic fake used by tests.
AikiPrep also owns a separate Ollama implementation. Moving provider selection
into the engine is the first step toward making AikiPrep a client of the engine
instead of a second inference implementation.

Cloud inference sends interview transcripts to an external processor and adds
cost, rate-limit, and availability dependencies. Credentials must therefore stay
outside REST request bodies, persisted sessions, logs, and API responses.

## Decision

The engine selects one provider at process startup from environment variables.
It supports:

1. Ollama through its local chat API.
2. OpenAI, OpenRouter, and custom OpenAI-compatible services through one shared
   protocol adapter.
3. Anthropic through a native Messages API adapter.
4. The deterministic fake provider for offline tests and demonstrations.

`COMPETENCE_ENGINE_PROVIDER` selects the active provider. Model, base URL,
timeout, and credentials are also resolved from environment variables. The
generic `COMPETENCE_ENGINE_API_KEY` takes precedence over a provider-specific
key. The REST API never accepts credentials.

All concrete providers preserve the existing `LLMProvider` contract. Evidence
extraction, source linking, state transitions, question limits, storage, and
score aggregation remain provider-independent. Provider failures are explicit;
the engine does not silently fall back to another provider.

## Alternatives Considered

### Separate adapter for every vendor

This makes vendor differences explicit but duplicates request construction,
response parsing, error mapping, and tests for services that implement the same
chat-completions protocol.

### Runtime provider and credential selection through REST

This could support per-session providers, but would introduce secret handling,
multi-tenant isolation, persistence, and audit requirements that are outside the
current self-hosted engine scope.

## Consequences

### Positive

- AikiPrep can eventually delegate inference to one engine boundary.
- OpenAI-compatible services share one implementation and test suite.
- Secrets remain process configuration and are not persisted by the engine.
- Offline tests continue to use the deterministic fake provider.

### Negative / Trade-offs

- Cloud providers receive transcript content and may retain it under their own
  data policies.
- Operators must configure a model and API key before selecting a cloud provider.
- Provider cost, quotas, rate limits, and availability are external dependencies.
- OpenAI-compatible services can differ in optional behavior despite sharing the
  same core protocol.
