"""Unit tests for CompetenceEngine state transitions and evaluations."""

import pytest

from competence_engine.engine import CompetenceEngine
from competence_engine.packs import get_demonstration_pack
from competence_engine.providers.fake import DeterministicFakeProvider
from competence_engine.schemas.interview import CompletionReason, SessionStatus
from competence_engine.storage.sqlite import SQLiteSessionStore


@pytest.fixture
def engine() -> CompetenceEngine:
    store = SQLiteSessionStore(":memory:")
    provider = DeterministicFakeProvider()
    eng = CompetenceEngine(provider=provider, store=store)
    pack = get_demonstration_pack()
    eng.register_pack(pack)
    return eng


@pytest.mark.asyncio
async def test_start_interview(engine: CompetenceEngine) -> None:
    session = await engine.start_interview("star_problem_solving", "test_user")
    assert session.session_id is not None
    assert session.status == SessionStatus.ASK
    assert session.current_turn == 1
    assert session.questions_asked == 1
    assert len(session.turns) == 1
    assert session.turns[0].question == engine.get_pack("star_problem_solving").opening_question


@pytest.mark.asyncio
async def test_adaptive_interview_flow_and_evaluation(engine: CompetenceEngine) -> None:
    session = await engine.start_interview("star_problem_solving", "test_user")
    session_id = session.session_id

    # Response 1: Provides situation, background, task
    session = await engine.submit_response(
        session_id,
        "We experienced a database incident where connection pools timed out. My task was to fix it.",
    )
    assert session.status == SessionStatus.ASK
    assert session.current_turn == 2
    assert session.questions_asked == 2
    assert len(session.evidence) >= 2

    # Response 2: Provides action, diagnosis, fix, rationale, result, learning
    session = await engine.submit_response(
        session_id,
        "I investigated logs and debugged the connection limits. My rationale was trade-off between RAM and connections. The outcome resolved the issue and we wrote a post-mortem learning document.",
    )
    assert session.status == SessionStatus.COMPLETE
    assert session.completion_reason == CompletionReason.EVIDENCE_SUFFICIENT

    # Evaluate results
    eval_result = engine.compute_evaluation(session_id)
    assert eval_result.overall_score > 0.8
    assert eval_result.evidence_confidence == 1.0
    assert eval_result.coaching_summary.key_strength != ""


@pytest.mark.asyncio
async def test_question_budget_exhaustion(engine: CompetenceEngine) -> None:
    session = await engine.start_interview("star_problem_solving", "test_user")
    session_id = session.session_id

    # Provide responses that do NOT match all indicators
    for i in range(4):
        if session.status == SessionStatus.COMPLETE:
            break
        session = await engine.submit_response(session_id, f"Vague response turn {i+1}")

    assert session.status == SessionStatus.COMPLETE
    assert session.completion_reason == CompletionReason.QUESTION_BUDGET_EXHAUSTED

    eval_result = engine.compute_evaluation(session_id)
    assert eval_result.evidence_confidence < 0.5
