# Contributing to Aikihub Competence Engine

Thank you for your interest in contributing! We welcome contributions to the adaptive competency engine.

## Code of Conduct

We expect all contributors to maintain a respectful, inclusive, and constructive environment.

## Design and Safety Principles

When contributing code or documentation, please adhere to our core principles:

1. **Developmental Coaching Only:** The engine is built for developmental coaching, not employment, certification, disciplinary, or eligibility decisions.
2. **Evidence-Grounded Judgments:** Every evaluation judgment must link back to specific observed evidence in participant responses. Unsupported claims must not be marked as demonstrated.
3. **Deterministic Aggregation:** Score totals and confidence calculations must remain deterministic and auditable. LLMs must not assign final scores directly.
4. **No Caller Assumptions:** The engine must remain client-agnostic. Do not include application-specific branding, assets, UI dependencies, or proprietary prompts.
5. **Quality Checks:** All PRs must pass static typing (`mypy`), linting (`ruff`), and deterministic automated tests (`pytest`).

## Commit Convention

We follow Conventional Commits:

- `feat:` New features or API endpoints.
- `fix:` Bug fixes.
- `docs:` Documentation additions or updates.
- `test:` Unit or integration tests.
- `chore:` Maintenance, dependency updates, or configuration changes.
- `refactor:` Code refactoring without behavioral changes.

Example:
```text
feat: validate configuration-driven competency packs
docs: record single-competency v1 boundary in ADR
```

## Pull Request Process

1. Fork the repository and create your branch from `main`.
2. Ensure all tests and type checks pass locally:
   ```bash
   ruff check .
   mypy src
   pytest
   ```
3. Update relevant documentation in `docs/` in the same commit as your functional changes.
4. Submit your pull request with a clear description of the problem solved.
