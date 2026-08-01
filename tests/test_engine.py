"""Unit tests for CompetenceEngine state transitions and TurnFeedback responses."""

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

    # Response 1: mentions situation, background context, task
    fb1 = await engine.submit_response(
        session_id,
        "We had a situation with database timeouts. My task was to fix the context issue.",
    )
    # Should still be in progress — not enough evidence yet
    assert fb1.status == SessionStatus.ASK.value
    assert fb1.is_complete is False
    assert fb1.next_question is not None
    assert len(fb1.extracted_evidence) >= 1
    assert fb1.evidence_confidence < 1.0
    assert len(fb1.missing_indicator_ids) > 0

    # Response 2: mentions action, debug, rationale, result, learning
    fb2 = await engine.submit_response(
        session_id,
        (
            "I investigated and debugged the action logs, evaluated trade-offs for rationale, "
            "resolved the result outcome, and wrote a learning reflection post-mortem."
        ),
    )
    assert fb2.is_complete is True
    assert fb2.completion_reason == CompletionReason.EVIDENCE_SUFFICIENT.value
    assert fb2.next_question is None
    assert fb2.evidence_confidence == 1.0

    # Evaluate — scores should be high
    eval_result = engine.compute_evaluation(session_id)
    assert eval_result.overall_score > 0.8
    assert eval_result.evidence_confidence == 1.0
    assert eval_result.coaching_summary.key_strength != ""


@pytest.mark.asyncio
async def test_question_budget_exhaustion(engine: CompetenceEngine) -> None:
    session = await engine.start_interview("star_problem_solving", "test_user")
    session_id = session.session_id

    last_fb = None
    for i in range(10):  # exceeds budget
        if last_fb and last_fb.is_complete:
            break
        last_fb = await engine.submit_response(session_id, f"vague {i}")

    assert last_fb is not None
    assert last_fb.is_complete
    assert last_fb.completion_reason == CompletionReason.QUESTION_BUDGET_EXHAUSTED.value

    eval_result = engine.compute_evaluation(session_id)
    assert eval_result.evidence_confidence < 0.5


@pytest.mark.asyncio
async def test_turn_feedback_contains_all_expected_fields(engine: CompetenceEngine) -> None:
    """Smoke test: every TurnFeedback field must be populated and valid."""
    session = await engine.start_interview("star_problem_solving")
    fb = await engine.submit_response(
        session.session_id,
        "There was a background situation during the incident.",
    )
    # Non-None fields
    assert fb.session_id
    assert fb.turn_id == "turn_1"
    assert fb.status in ("ASK", "COMPLETE")
    assert isinstance(fb.is_complete, bool)
    assert 0.0 <= fb.evidence_confidence <= 1.0
    assert isinstance(fb.questions_asked, int)
    assert isinstance(fb.question_budget, int)
    # Evidence items link back to the turn
    for item in fb.extracted_evidence:
        assert item.source_turn_id == "turn_1"
