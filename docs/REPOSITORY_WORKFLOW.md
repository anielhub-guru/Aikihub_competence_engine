# Repository Workflow & Public Rules

## Repository Scope & Boundary

The **Aikihub Competence Engine** is an open-source, reusable text-based intelligence layer:

- Configuration-driven competency definitions and validation.
- Single-competency interview state machines and question budget management.
- Transcript-grounded evidence and gap extraction.
- Targeted follow-up question selection.
- Rubric-linked evaluation and evidence-sufficiency confidence calculation.
- Ollama and deterministic fake LLM providers.
- Public REST contracts, SQLite persistence, tests, and documentation.

### Separation Invariants

- The engine **must not** import client code, use client UI types, depend on desktop frameworks or speech-to-text libraries (e.g., Whisper, Tauri), or contain client-specific branding.
- The engine **must not** contain proprietary prompts or client application assets.
- Clients consume only the documented, versioned REST API contract.

## Version-One Scope

Version one validates a core hypothesis: **adaptive, evidence-grounded interview turn selection provides more useful developmental coaching than fixed question sequences.**

Included in v1:
- Single competency per interview session.
- Configuration-driven competency packs.
- State transitions: `START` → `ASK` → `ANALYZE` → `FOLLOW_UP` | `COMPLETE`.
- Turn-level source-linked evidence extraction.
- Deterministic score aggregation and evidence-sufficiency confidence reporting.
- Ollama integration and deterministic fake provider.
- SQLite session storage.
- REST API.

Explicitly deferred:
- Speech-to-text / voice capture.
- Multi-competency sessions.
- Longitudinal profiles and historical trend analysis.
- General plugin registry or SDK publishing.
- Multi-tenant cloud authentication and PostgreSQL support.

## Commit Guidelines

Commits must:
- Represent one architectural or behavioral concern.
- Use imperative Conventional Commit subjects (`feat`, `fix`, `docs`, `test`, `chore`, `refactor`).
- Keep documentation updated in the same commit as functional changes.
- Avoid introducing proprietary client code, secret keys, or sample user data.

## Public Release Checklist

Before releasing any engine version:
- [ ] No client-specific code, assets, private paths, or branding exist in the repository.
- [ ] No proprietary prompts or non-distributable framework packs are included.
- [ ] No claims of verified competency or psychometric validity are made.
- [ ] Deterministic tests pass without external LLM dependencies.
- [ ] Type checks (`mypy src`) and linter checks (`ruff check .`) pass cleanly.
