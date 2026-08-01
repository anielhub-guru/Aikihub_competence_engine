# 1. Single-Competency V1 Boundary

Date: 2026-07-31

## Status

Accepted

Provider scope in decision 4 is superseded by
[ADR-0002](0002-environment-configured-model-providers.md).

## Context

We are building an open-source, evidence-grounded adaptive evaluation engine. The primary goal of version 1 is to validate a core hypothesis: whether an adaptive, evidence-grounded interview provides more useful developmental coaching than fixed-question flows.

To avoid over-engineering, premature optimization, or scope creep before validating core user value, we must establish clear architectural boundaries for version 1.

## Decision

Version 1 of the engine will support:
1. **Single-Competency Scope:** Each interview session evaluates exactly one competency framework pack at a time.
2. **Text-Only Interface:** The engine accepts text transcripts and returns text questions. Audio/speech capture remains in client applications.
3. **Deterministic State Machine & Aggregation:** State transitions, question limits, and score calculations are strictly deterministic. LLM calls are bounded to structured evidence extraction and contextual question phrasing.
4. **Local Providers:** Bounded support for local Ollama models and a deterministic fake provider for tests.
5. **SQLite Storage:** Lightweight file-backed/in-memory SQLite session persistence.

Explicitly deferred until after v1 validation:
- Multi-competency sessions.
- Audio / speech-to-text processing inside the engine.
- Longitudinal user profiles and historical trend analysis.
- Multi-tenant cloud databases (PostgreSQL) and remote auth.
- General plugin registries and SDK publication.

## Consequences

### Positive
- Allows rapid validation of adaptive evidence-grounded coaching value.
- Eliminates external infrastructure requirements (runs completely locally with SQLite and Ollama).
- Ensures unit and integration tests are 100% fast, deterministic, and runnable without external APIs.

### Negative / Trade-offs
- Clients cannot evaluate multi-competency profiles in a single session during v1.
- Clients must coordinate multiple single-competency sessions if they wish to test across several competencies.
