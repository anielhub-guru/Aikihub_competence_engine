# System Architecture: Aikihub Competence Engine

## Overview

The Aikihub Competence Engine is an open-source, configuration-driven, adaptive evaluation system. It conducts structured text interviews, collects evidence grounded in participant responses, selects targeted follow-ups, and computes evidence-grounded developmental evaluations.

## Architectural Architecture & State Machine

```
                   +------------------+
                   |   POST /start    |
                   +--------+---------+
                            |
                            v
                   +------------------+
                   |      START       | (Initialize Session & Opening Question)
                   +--------+---------+
                            |
                            v
                   +------------------+
                   |       ASK        | (Deliver Question to Client)
                   +--------+---------+
                            |
                     Participant Response
                            |
                            v
                   +------------------+
                   |     ANALYZE      | (Extract Evidence & Gaps via LLM)
                   +--------+---------+
                            |
           +----------------+----------------+
           |                                 |
   Evidence Sufficient               Evidence Insufficient
    OR Budget Reached                 & Budget Remaining
           |                                 |
           v                                 v
+----------------------+           +-------------------+
|       COMPLETE       |           |     FOLLOW_UP     | (Generate Targeted Question)
+----------+-----------+           +---------+---------+
           |                                 |
     Calculate Score                         +----+ (Loop back to ASK)
    & Formulate Feedback
```

## Component Boundaries

1. **Competency Pack Loader & Validator:** Loads JSON/YAML framework definitions describing dimensions, indicators, rubrics, and weightings.
2. **Session Engine & State Machine:** Manages state transitions (`START`, `ASK`, `ANALYZE`, `FOLLOW_UP`, `COMPLETE`), question limits, turn history, and persistence.
3. **Evidence Extractor:** Interacts with the LLM provider to extract structured evidence items linked to specific turn IDs and detect missing evidence indicators.
4. **Follow-up Selector:** Deterministically selects the highest-priority unresolved evidence gap and prompts the LLM to format a natural follow-up question.
5. **Evaluation Engine:** Computes deterministic dimension proficiency scores from demonstrated evidence items, computes evidence-sufficiency confidence, and generates structured feedback.
6. **Provider Layer:** Abstract interface supporting local Ollama, OpenAI-compatible transports, native Anthropic Messages, and a deterministic fake provider for reliable offline tests. One provider is selected from environment variables at process startup; credentials never enter REST payloads or persisted sessions.

## Provider Configuration Flow

```text
Environment -> ProviderSettings -> Provider Factory -> LLMProvider
                                                    |- OllamaProvider
                                                    |- OpenAICompatibleProvider
                                                    |- AnthropicProvider
                                                    `- DeterministicFakeProvider
```

OpenAI and OpenRouter use the OpenAI-compatible adapter with provider-specific
defaults. Custom gateways use the same adapter with an explicit base URL. The
engine does not switch providers after startup and never falls back silently.
Provider HTTP failures are mapped to stable authentication, rate-limit, timeout,
model-not-found, unavailable, and malformed-response categories.

## Data Invariants

- **Traceability:** Every evidence item must record `source_turn_id` referencing the exact participant turn where it was observed.
- **Score Grounding:** Unsupported dimensions receive score 0. Score totals are calculated deterministically via weighted aggregation of validated dimension scores.
- **Confidence Separation:** Confidence reflects *evidence sufficiency* (ratio of observed indicators to required indicators), not model self-certainty or applicant proficiency score.
- **Deterministic Limits:** An interview must stop when the question budget is reached, regardless of evidence completeness.
- **Credential Isolation:** API keys are process environment only and must not appear in REST requests, stored sessions, logs, or errors.
