from competence_engine.engine import guard_score
from competence_engine.providers.coaching import parse_review, parse_summary


def test_not_knowing_never_scores_well() -> None:
    assert guard_score("I don't know, nothing comes to mind right now.", 9) == 1
    assert guard_score("No idea.", None) == 1


def test_short_answers_are_capped() -> None:
    assert guard_score("Yes it works", 9) == 3
    assert guard_score("I looked at the numbers and picked the cheaper supplier", 9) == 6


def test_a_full_answer_keeps_the_models_rating() -> None:
    assert guard_score("word " * 40, 8) == 8


def test_reply_and_summary_parsing() -> None:
    review = parse_review(
        "ON_TOPIC: yes\nSPECIFIC: no\nREASONED: no\nEXAMPLE: no\nTIP: Be specific.\nBETTER: I would check n=1 first.\nQUESTION: Why induction?"
    )
    assert (review.score, review.tip, review.better, review.question) == (
        2, "Be specific.", "I would check n=1 first.", "Why induction?"
    )
    assert (review.correct, review.terms) == (None, [])
    summary = parse_summary(
        "STRENGTH: Good.\nNEXT STEP: Add examples.\nLAST CHECKS: yes, no, no, no\nLAST BETTER: Say X."
    )
    assert summary is not None
    assert (summary.strength, summary.step, summary.score, summary.better) == ("Good.", "Add examples.", 2, "Say X.")


def test_score_comes_from_the_checks_not_the_models_number() -> None:
    from competence_engine.providers.coaching import score_from_checks

    all_yes = "ON_TOPIC: yes\nSPECIFIC: yes\nREASONED: yes\nEXAMPLE: yes"
    assert score_from_checks(all_yes, 100) == 10
    assert score_from_checks(all_yes, 10) == 8
    assert score_from_checks("ON_TOPIC: yes\nSPECIFIC: no\nREASONED: no\nEXAMPLE: no", 30) == 2
    assert score_from_checks("ON_TOPIC: no\nSPECIFIC: yes\nREASONED: yes\nEXAMPLE: yes", 90) == 2
    assert score_from_checks("ON_TOPIC: no\nSPECIFIC: no\nREASONED: no\nEXAMPLE: no", 10) == 1
    assert score_from_checks("no checks here", 50) is None


def test_a_bare_model_number_is_never_trusted_above_six() -> None:
    assert parse_review("SCORE: 9\nTIP: x\nBETTER: y\nQUESTION: z?").score == 6
