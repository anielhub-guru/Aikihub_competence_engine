# Aikihub Competence Engine

An open-source, configuration-driven, adaptive conversational competency evaluation engine.

> [!IMPORTANT]
> The engine is designed for developmental coaching, not employment, certification, or eligibility decisions.
> All evaluations report observed conversational evidence grounded in participant responses.

## Overview

The Aikihub Competence Engine provides an evidence-grounded adaptive interviewing system. Rather than relying on a fixed list of static questions or opaque end-to-end LLM scoring, the engine:

1. **Loads configuration-driven competency packs** defining dimensions, rubrics, and targeted evidence indicators.
2. **Conducts structured single-competency adaptive interviews**, selecting follow-up questions dynamically based on unresolved evidence gaps.
3. **Extracts turn-level evidence** linked explicitly to source turns in the interview transcript.
4. **Calculates overall proficiency deterministically** from evidence-linked dimension scores.
5. **Reports evidence-sufficiency confidence separately** from score, ensuring transparency when evidence is incomplete.

## System Boundaries

- **Input:** Text transcripts (transcription and voice capture happen in client applications).
- **LLM Usage:** Strictly bounded to structured evidence extraction and natural follow-up wording. State transitions, question budgets, and score aggregations are deterministic.
- **Provider Support:** Supports local Ollama, OpenAI, OpenRouter, Anthropic, custom OpenAI-compatible endpoints, and a deterministic fake provider for tests.

## Quick Start

### Requirements

- Python 3.11+
- Virtual environment (`venv`)

### Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Select a model provider

The provider is selected once when the API process starts. Ollama remains the
default and requires no API key:

```bash
export COMPETENCE_ENGINE_PROVIDER=ollama
export COMPETENCE_ENGINE_MODEL=gemma4:e4b-it-qat
```

Cloud providers require an explicit model and an environment-only API key:

```bash
# OpenAI
export COMPETENCE_ENGINE_PROVIDER=openai
export COMPETENCE_ENGINE_MODEL=<model-id>
export OPENAI_API_KEY=<api-key>

# OpenRouter
export COMPETENCE_ENGINE_PROVIDER=openrouter
export COMPETENCE_ENGINE_MODEL=<vendor/model-id>
export OPENROUTER_API_KEY=<api-key>

# Anthropic
export COMPETENCE_ENGINE_PROVIDER=anthropic
export COMPETENCE_ENGINE_MODEL=<model-id>
export ANTHROPIC_API_KEY=<api-key>
```

For an OpenAI-compatible gateway used with OpenCode or another client:

```bash
export COMPETENCE_ENGINE_PROVIDER=openai_compatible
export COMPETENCE_ENGINE_MODEL=<model-id>
export COMPETENCE_ENGINE_BASE_URL=https://gateway.example/v1
export COMPETENCE_ENGINE_API_KEY=<api-key>
```

`COMPETENCE_ENGINE_API_KEY` overrides a provider-specific key. Optional settings
are `COMPETENCE_ENGINE_TIMEOUT_SECONDS`, `COMPETENCE_ENGINE_APP_URL`, and
`COMPETENCE_ENGINE_APP_NAME`; the last two add OpenRouter attribution headers.
Keys are never accepted through the REST API or persisted in interview sessions.

When a cloud provider is active, transcript content is sent to that provider and
is subject to its cost, retention, privacy, and availability policies.

### Running Tests

```bash
pytest
```

### Static Analysis and Linting

```bash
ruff check .
mypy src
```

## Documentation

- [How the Engine Works](docs/HOW_IT_WORKS.md)
- [Architecture Overview](docs/architecture.md)
- [Repository Workflow](docs/REPOSITORY_WORKFLOW.md)
- [Architecture Decision Records (ADRs)](docs/adr/)
- [Contribution Guidelines](CONTRIBUTING.md)

## License

[MIT License](LICENSE)
