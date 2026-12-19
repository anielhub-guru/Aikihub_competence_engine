"""Fact checks, key terms, drill plans and retakes."""

import pytest

from competence_engine.engine import CompetenceEngine
from competence_engine.packs import get_demonstration_pack, get_drill_pack
from competence_engine.providers.base import Review, Summary
from competence_engine.providers.coaching import (
    parse_plan,
    parse_review,
    parse_summary,
    parse_terms,
)
from competence_engine.providers.fake import DeterministicFakeProvider
from competence_engine.schemas.interview import SessionStatus, Term
from competence_engine.storage.sqlite import SQLiteSessionStore

ALL_YES = "ON_TOPIC: yes\nSPECIFIC: yes\nREASONED: yes\nEXAMPLE: yes\n"


def test_terms_are_parsed_from_the_usual_shapes() -> None:
    raw = "peeking = stopping a test the first time it looks significant; p-value: how surprising the data is if nothing is going on\n- **leakage** - test data reaching training"
    assert parse_terms(raw) == [
        Term(term="peeking", definition="stopping a test the first time it looks significant"),
        Term(term="p-value", definition="how surprising the data is if nothing is going on"),
        Term(term="leakage", definition="test data reaching training"),
    ]
    assert parse_terms("no definitions here") == []
    assert parse_terms("a = b") == []  # too thin to teach anything


def test_a_confident_wrong_answer_is_capped_but_unsure_is_not() -> None:
    wrong = parse_review(ALL_YES + "CORRECT: no\nTIP: t\nBETTER: b\nTERMS: tuple = an immutable list\nQUESTION: q?", "word " * 90)
    assert wrong.score == 4 and wrong.correct == "no"
    assert [t.term for t in wrong.terms] == ["tuple"]
    unsure = parse_review(ALL_YES + "CORRECT: unsure\nTIP: t\nBETTER: b\nQUESTION: q?", "word " * 90)
    assert unsure.score == 8 and unsure.correct == "unsure", "a 9 or 10 needs the facts confirmed"
    confirmed = parse_review(ALL_YES + "CORRECT: yes\nTIP: t\nBETTER: b\nQUESTION: q?", "word " * 90)
    assert confirmed.score == 10


def test_tip_and_better_do_not_swallow_terms() -> None:
    review = parse_review(
        "ON_TOPIC: yes\nSPECIFIC: no\nREASONED: no\nEXAMPLE: no\nCORRECT: yes\nTIP: Be specific.\n"
        "BETTER: It tiny.\nTERMS: effect size = how big a difference is\nQUESTION: Why?"
    )
    assert review.better == "It tiny."
    assert review.terms[0].term == "effect size"
    assert review.question == "Why?"


def test_summary_carries_fact_check_and_terms_for_the_last_answer() -> None:
    summary = parse_summary(
        "STRENGTH: Good.\nNEXT STEP: Add examples.\nLAST CHECKS: yes, yes, yes, yes\nLAST CORRECT: no\n"
        "LAST TERMS: recall = share of real cases caught\nLAST BETTER: Say X.",
        "word " * 90,
    )
    assert summary is not None
    assert summary.correct == "no" and summary.score == 4
    assert summary.better == "Say X." and summary.terms[0].term == "recall"


def test_plan_parsing() -> None:
    raw = "Q1: Explain statistical versus practical significance to a manager.\nCOVERS: large samples make tiny effects significant; compare with cost\n**Q2:** The lift is 0.1 percentage points. Is it worth shipping?\nCOVERS: effect size; cost\nQ3: ok?"
    items = parse_plan(raw, 8)
    assert [i.question[:7] for i in items] == ["Explain", "The lif"]  # "ok?" is too short to be a question
    assert items[0].covers == ["large samples make tiny effects significant", "compare with cost"]
    assert parse_plan("nothing useful", 8) == []
    # a retake keeps its own questions whatever the model wrote
    fixed = parse_plan("Q1: reworded\nCOVERS: a thing to say", 2, ["Original one?", "Original two?"])
    assert [i.question for i in fixed] == ["Original one?", "Original two?"]
    assert fixed[0].covers == ["a thing to say"] and fixed[1].covers == []


@pytest.fixture
def engine() -> CompetenceEngine:
    eng = CompetenceEngine(provider=DeterministicFakeProvider(), store=SQLiteSessionStore(":memory:"))
    eng.register_pack(get_demonstration_pack())
    eng.register_pack(get_drill_pack())
    return eng


@pytest.mark.asyncio
async def test_drill_mixes_planned_questions_with_depth_probes(engine: CompetenceEngine) -> None:
    session = await engine.start_interview("screening_drill", context="Data scientist. A/B testing.")
    assert len(session.plan) == 8 and session.probes
    assert session.question_budget == 10, "8 planned domain questions plus just 2 depth probes"
    assert session.turns[0].question == session.plan[0].question
    assert session.turns[0].covers == session.plan[0].covers

    asked = [session.turns[0].question]
    finished = False
    for _ in range(10):
        fb = await engine.submit_response(session.session_id, "An answer with enough words to be counted.")
        if fb.is_complete:
            finished = True
            break
        asked.append(fb.next_question)
    assert finished and len(asked) == 10

    stored = engine.store.get_session(session.session_id)
    assert stored is not None
    kinds = [t.probe for t in stored.turns]
    assert kinds == [False, True, False, False, False, False, True, False, False, False]
    assert kinds.count(False) == 8, "domain questions are the priority"
    planned = [t.question for t in stored.turns if not t.probe]
    assert planned == [item.question for item in session.plan], "planned questions keep their order"
    assert all(t.covers == [] for t in stored.turns if t.probe)

    evaluation = await engine.compute_evaluation_async(session.session_id)
    assert evaluation.dimensions == []
    assert [a.probe for a in evaluation.answers] == kinds


@pytest.mark.asyncio
async def test_drill_review_fields_reach_the_turn_feedback(engine: CompetenceEngine) -> None:
    class Teaching(DeterministicFakeProvider):
        async def generate_followup_with_tip(self, pack, turns, target_indicator, context="", planned_next=None, probe=False):  # type: ignore[override]
            assert target_indicator is None and planned_next
            assert turns[-1].covers, "the judge must see the private notes for the question just answered"
            return Review(question=planned_next, score=7, tip="t", better="b", correct="no", terms=[Term(term="x", definition="a plain definition")])

        async def generate_coaching_summary(self, turns, context):  # type: ignore[override]
            return Summary(strength="s", step="n", score=3, better="lb", correct="no", terms=[Term(term="y", definition="another definition")])

    eng = CompetenceEngine(provider=Teaching(), store=SQLiteSessionStore(":memory:"))
    eng.register_pack(get_drill_pack())
    session = await eng.start_interview("screening_drill", context="x", questions=["One?", "Two?"])
    fb = await eng.submit_response(session.session_id, "word " * 30)
    assert (fb.answer_score, fb.correct, [t.term for t in fb.terms]) == (7, "no", ["x"])
    # the final answer gets no per-turn review: the end-of-session summary supplies it
    assert (await eng.submit_response(session.session_id, "word " * 30)).is_complete
    evaluation = await eng.compute_evaluation_async(session.session_id)
    last = evaluation.answers[-1]
    assert (last.correct, [t.term for t in last.terms], last.better_answer) == ("no", ["y"], "lb")


@pytest.mark.asyncio
async def test_retake_asks_exactly_the_given_questions(engine: CompetenceEngine) -> None:
    questions = ["What is a p-value?", "Why is peeking bad?"]
    session = await engine.start_interview("screening_drill", context="x", questions=questions)
    assert [item.question for item in session.plan] == questions
    assert session.question_budget == 2 and session.turns[0].question == questions[0]
    assert not session.probes, "a retake asks exactly the given questions, no adaptive probes"
    fb = await engine.submit_response(session.session_id, "a decent answer, long enough")
    assert fb.next_question == questions[1]
    fb = await engine.submit_response(session.session_id, "another decent answer")
    assert fb.is_complete
    assert engine.store.get_session(session.session_id).status == SessionStatus.COMPLETE  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_freeflow_still_works_without_a_plan(engine: CompetenceEngine) -> None:
    session = await engine.start_interview("star_problem_solving", context="x")
    assert session.plan == [] and session.question_budget == 4


def test_probe_budget_keeps_domain_questions_the_majority() -> None:
    from competence_engine.engine import probe_count

    assert [probe_count(n) for n in (1, 2, 5, 8, 10)] == [0, 1, 1, 2, 3]
    for planned in range(2, 11):
        assert probe_count(planned) * 2 <= planned  # domain questions are always the clear majority


def test_the_judge_never_sees_the_next_planned_question() -> None:
    from competence_engine.providers.coaching import followup_messages
    from competence_engine.schemas.interview import Turn

    turns = [Turn(turn_id="turn_1", question="What flaws does automated testing have?", response="It misses bugs.")]
    messages = followup_messages(turns, None, "Engineer", planned_next="How do you know a change is safe to merge?")
    everything = messages[0]["content"] + messages[1]["content"]
    assert "safe to merge" not in everything, "a small model answers the next question instead of the last one"
    assert "QUESTION:" not in messages[0]["content"], "the drill reply has no QUESTION line"
    assert "What flaws does automated testing have?" in messages[1]["content"]
    assert "It misses bugs." in messages[1]["content"]


def test_a_drill_reply_without_a_question_line_still_parses() -> None:
    review = parse_review(
        ALL_YES + "CORRECT: no\nTIP: Lead with the verdict.\nBETTER: Tests only check what was thought of.\n"
        "TERMS: coverage = how much code the tests run",
        "word " * 90,
        planned_next="Next planned question?",
    )
    assert review.question == "Next planned question?"
    assert (review.correct, review.score) == ("no", 4)
    assert review.tip == "Lead with the verdict." and review.better == "Tests only check what was thought of."
    assert [t.term for t in review.terms] == ["coverage"]


def test_scores_spread_instead_of_collapsing_to_one_or_ten() -> None:
    from competence_engine.providers.coaching import score_from_checks

    mix = "ON_TOPIC: yes\nSPECIFIC: partly\nREASONED: partly\nEXAMPLE: no"
    assert score_from_checks(mix, 50) == 5
    assert score_from_checks(mix, 100) == 6
    assert score_from_checks("ON_TOPIC: partly\nSPECIFIC: yes\nREASONED: partly\nEXAMPLE: no", 120) == 6
    # one wrong "off topic" flag no longer flattens a good answer to 1 (but it can't score well)
    assert score_from_checks("ON_TOPIC: no\nSPECIFIC: yes\nREASONED: yes\nEXAMPLE: yes", 150) == 2
    # a model that says "yes" to everything still can't hand out a 9 or 10 without confirmed facts
    assert parse_review(ALL_YES + "CORRECT: unsure\nTIP: t\nBETTER: b\nQUESTION: q?", "word " * 150).score == 8


def test_checks_without_a_question_never_become_the_question() -> None:
    raw = "ON_TOPIC: no\nSPECIFIC: no\nREASONED: no\nEXAMPLE: no\nCORRECT: no\nTIP: Give an example."
    review = parse_review(raw, "word " * 20)
    assert review.question == "", "the provider replaces it with a safe question"
    assert review.tip == "Give an example."
    assert "ON_TOPIC" not in review.question
    # plain text with no labels is still taken as the question
    assert parse_review("What did you check first?").question == "What did you check first?"
    # partly is understood in the end-of-session checks too
    summary = parse_summary("STRENGTH: s.\nNEXT STEP: n.\nLAST CHECKS: yes, partly, partly, no\nLAST CORRECT: yes\nLAST BETTER: b.", "word " * 50)
    assert summary is not None and summary.score == 5  # 2+1+1+0, +1 for 40 words
