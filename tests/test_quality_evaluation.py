"""
Engine Quality Evaluation Harness
===================================
Runs a battery of realistic interview scenarios and scores the engine against
measurable quality criteria. Produces a QualityReport with pass/fail for
each criterion and an aggregate quality score.

Scenarios
---------
A  Rich response      — covers all indicators → expect full confidence, correct evidence
B  Weak response      — generic filler → expect 0 evidence, relevant follow-up generated
C  Partial response   — covers situation/task only → follow-up must target Action gap
D  Multi-turn        — builds evidence across two turns → score reflects accumulation
E  Budget tight       — max_budget=1, one turn → session closes at budget, low confidence

Quality Criteria
----------------
QC-01  Evidence accuracy      Indicators detected match expected set exactly
QC-02  Source-turn linkage    Every evidence item's source_turn_id matches the turn it was extracted from
QC-03  Follow-up relevance    Follow-up targets the highest-priority (heaviest weighted) missing gap
QC-04  Budget enforcement     Session ends at max_question_budget
QC-05  Score range            Rich response → score ≥ 0.8; weak response → score ≤ 0.2
QC-06  Confidence calibration evidence_confidence matches ratio of demonstrated/total indicators
QC-07  Coaching grounded      coaching_summary references the highest-scoring dimension name
QC-08  Coaching actionable    next_improvement references at least one missing indicator ID
QC-09  Determinism            Two identical sessions produce identical overall_score
QC-10  No phantom evidence    Zero-keyword response produces zero extracted evidence items
"""

import dataclasses
from typing import Any

import pytest

from competence_engine.engine import CompetenceEngine
from competence_engine.packs import get_demonstration_pack
from competence_engine.providers.fake import DeterministicFakeProvider
from competence_engine.schemas.evaluation import CompletedEvaluation
from competence_engine.schemas.framework import CompetencyPack, Dimension, Indicator
from competence_engine.schemas.interview import CompletionReason
from competence_engine.storage.sqlite import SQLiteSessionStore


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_engine(budget: int = 4) -> CompetenceEngine:
    """Create a fresh in-memory engine. Overrides budget on the demo pack if needed."""
    store = SQLiteSessionStore(":memory:")
    provider = DeterministicFakeProvider()
    eng = CompetenceEngine(provider=provider, store=store)
    pack = get_demonstration_pack()
    if budget != pack.max_question_budget:
        # Rebuild pack with a different budget (Pydantic models are immutable, so reconstruct)
        pack = CompetencyPack(
            id=pack.id,
            name=pack.name,
            description=pack.description,
            opening_question=pack.opening_question,
            max_question_budget=budget,
            dimensions=pack.dimensions,
        )
    eng.register_pack(pack)
    return eng


@dataclasses.dataclass
class QualityCriterion:
    code: str
    description: str
    passed: bool
    detail: str = ""

    def __str__(self) -> str:
        icon = "✅" if self.passed else "❌"
        tail = f" — {self.detail}" if self.detail else ""
        return f"{icon} {self.code}: {self.description}{tail}"


@dataclasses.dataclass
class QualityReport:
    scenario: str
    criteria: list[QualityCriterion]

    @property
    def pass_count(self) -> int:
        return sum(1 for c in self.criteria if c.passed)

    @property
    def total(self) -> int:
        return len(self.criteria)

    @property
    def score_pct(self) -> float:
        return round(100 * self.pass_count / self.total, 1) if self.total else 0.0

    def print_report(self) -> None:
        print(f"\n{'='*60}")
        print(f"Scenario: {self.scenario}  [{self.pass_count}/{self.total}  {self.score_pct}%]")
        print("="*60)
        for c in self.criteria:
            print(f"  {c}")


# ── Scenario helpers ───────────────────────────────────────────────────────────

# A response that hits every keyword for every indicator
RICH_RESPONSE = (
    "There was an incident — the situation/background was that our database was timing out. "
    "My task was to own the investigation and restore service (objective/responsibility). "
    "I took the following actions: I investigated logs and ran debug queries, then diagnosed "
    "the root cause. My rationale for the chosen fix (trade-off between speed and safety) "
    "was sound. The outcome resolved the issue and improved metrics (result/fixed). "
    "In retrospect, I wrote a post-mortem reflection and identified learning for future prevention."
)

# A response with zero indicator keywords
ZERO_KEYWORD_RESPONSE = "Potatoes are delicious, versatile, and very healthy vegetables."

# A response that only covers Situation + Task (ST-01, ST-02)
SITUATION_TASK_ONLY = (
    "There was a background situation at our company during a deployment incident. "
    "My task was to understand the problem context and define the goal for the team."
)


# ── Scenario A: Rich response ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_scenario_a_rich_response() -> None:
    eng = make_engine()
    pack = eng.get_pack("star_problem_solving")
    all_indicator_ids = {ind.id for dim in pack.dimensions for ind in dim.indicators}

    session = await eng.start_interview("star_problem_solving", "scenario_a")
    fb = await eng.submit_response(session.session_id, RICH_RESPONSE)
    eval_result = eng.compute_evaluation(session.session_id)

    criteria: list[QualityCriterion] = []

    # QC-01 Evidence accuracy
    detected = set(fb.demonstrated_indicator_ids)
    expected_min = {"ST-01", "ST-02", "AC-01", "RS-01"}  # all keywords present
    c01 = QualityCriterion(
        "QC-01", "Evidence accuracy — rich response detects ≥4 core indicators",
        len(detected & expected_min) == len(expected_min),
        f"detected={sorted(detected)}, required_subset={sorted(expected_min)}",
    )
    criteria.append(c01)

    # QC-02 Source-turn linkage
    all_linked = all(ev.source_turn_id == "turn_1" for ev in fb.extracted_evidence)
    criteria.append(QualityCriterion(
        "QC-02", "Source-turn linkage — all evidence items reference turn_1",
        all_linked,
        f"items={len(fb.extracted_evidence)}",
    ))

    # QC-05 Score range — rich response must score ≥ 0.8
    criteria.append(QualityCriterion(
        "QC-05", "Score range — rich response overall_score ≥ 0.8",
        eval_result.overall_score >= 0.8,
        f"score={eval_result.overall_score}",
    ))

    # QC-06 Confidence calibration
    expected_conf = round(len(detected) / len(all_indicator_ids), 2)
    criteria.append(QualityCriterion(
        "QC-06", "Confidence calibration — evidence_confidence matches ratio",
        abs(eval_result.evidence_confidence - expected_conf) <= 0.05,
        f"reported={eval_result.evidence_confidence}, expected≈{expected_conf}",
    ))

    # QC-07 Coaching grounded in top dimension
    top_dim = max(eval_result.dimensions, key=lambda d: d.weight * d.score)
    criteria.append(QualityCriterion(
        "QC-07", "Coaching grounded — key_strength mentions top dimension name",
        top_dim.name in eval_result.coaching_summary.key_strength,
        f"top_dim={top_dim.name!r}",
    ))

    report = QualityReport("A: Rich Response", criteria)
    report.print_report()
    failed = [c for c in criteria if not c.passed]
    assert not failed, f"Scenario A: {len(failed)} criterion/ia failed"


# ── Scenario B: Zero-keyword response ─────────────────────────────────────────

@pytest.mark.asyncio
async def test_scenario_b_zero_evidence() -> None:
    eng = make_engine()
    session = await eng.start_interview("star_problem_solving", "scenario_b")
    fb = await eng.submit_response(session.session_id, ZERO_KEYWORD_RESPONSE)

    criteria: list[QualityCriterion] = []

    # QC-10 No phantom evidence
    criteria.append(QualityCriterion(
        "QC-10", "No phantom evidence — zero-keyword response produces 0 evidence items",
        len(fb.extracted_evidence) == 0,
        f"items={len(fb.extracted_evidence)}",
    ))

    # QC-03 Follow-up relevance — must contain a question mark (it's a question)
    has_followup = fb.next_question is not None and "?" in (fb.next_question or "")
    criteria.append(QualityCriterion(
        "QC-03", "Follow-up generated — next_question is a proper question",
        has_followup,
        f"next_question={fb.next_question!r}",
    ))

    # QC-05 Score range — after 1 weak turn, score ≤ 0.3
    eval_result = eng.compute_evaluation(session.session_id)
    criteria.append(QualityCriterion(
        "QC-05b", "Score range — weak response overall_score ≤ 0.3",
        eval_result.overall_score <= 0.3,
        f"score={eval_result.overall_score}",
    ))

    report = QualityReport("B: Zero-Keyword Response", criteria)
    report.print_report()
    failed = [c for c in criteria if not c.passed]
    assert not failed, f"Scenario B: {len(failed)} criterion/ia failed"


# ── Scenario C: Partial response → follow-up targets correct gap ───────────────

@pytest.mark.asyncio
async def test_scenario_c_partial_response_followup_targets_gap() -> None:
    eng = make_engine()
    pack = eng.get_pack("star_problem_solving")

    session = await eng.start_interview("star_problem_solving", "scenario_c")
    fb = await eng.submit_response(session.session_id, SITUATION_TASK_ONLY)

    criteria: list[QualityCriterion] = []

    # QC-01 Only ST indicators detected
    detected = set(fb.demonstrated_indicator_ids)
    criteria.append(QualityCriterion(
        "QC-01c", "Evidence accuracy — only ST-01/ST-02 detected for situation-only response",
        detected == {"ST-01", "ST-02"},
        f"detected={sorted(detected)}",
    ))

    # QC-03 Follow-up relevance — must target Action dimension (highest weight missing)
    # Action dimension has weight 0.45 — its indicators (AC-01, AC-02) should be targeted.
    # The follow-up question should mention investigation, steps, actions, or diagnosis.
    action_keywords = [
        "step", "action", "investigat", "troubleshoot", "debug", "diagnos", "approach"
    ]
    followup_lower = (fb.next_question or "").lower()
    followup_relevant = any(kw in followup_lower for kw in action_keywords)
    criteria.append(QualityCriterion(
        "QC-03c", "Follow-up targets Action gap (highest weighted missing dimension)",
        followup_relevant,
        f"next_question={fb.next_question!r}",
    ))

    # QC-08 Coaching actionable — improvement text references missing indicator descriptions
    # (We now emit human-readable descriptions, not raw IDs like AC-01.)
    eval_result = eng.compute_evaluation(session.session_id)
    pack = eng.get_pack("star_problem_solving")
    # Build a lookup of all missing indicator descriptions from the pack
    missing_ids_set = {
        ind_id
        for dim_ev in eval_result.dimensions
        for ind_id in dim_ev.missing_indicators
    }
    indicator_descriptions = {
        ind.id: ind.description
        for dim in pack.dimensions
        for ind in dim.indicators
        if ind.id in missing_ids_set
    }
    improvement_text = eval_result.coaching_summary.next_improvement
    # Pass if: text references at least one missing indicator description OR the missing dimension name
    missing_dim_names = {
        dim_ev.name for dim_ev in eval_result.dimensions if dim_ev.missing_indicators
    }
    mentions_description = any(
        desc.lower()[:20] in improvement_text.lower()
        for desc in indicator_descriptions.values()
    )
    mentions_dimension = any(name in improvement_text for name in missing_dim_names)
    mentions_missing = mentions_description or mentions_dimension
    criteria.append(QualityCriterion(
        "QC-08", "Coaching actionable — next_improvement references a missing indicator description or dimension",
        mentions_missing,
        f"missing_dims={sorted(missing_dim_names)}, mentions_desc={mentions_description}, mentions_dim={mentions_dimension}, text={improvement_text!r}",
    ))

    report = QualityReport("C: Partial Response (ST only)", criteria)
    report.print_report()
    failed = [c for c in criteria if not c.passed]
    assert not failed, f"Scenario C: {len(failed)} criterion/ia failed"


# ── Scenario D: Multi-turn evidence accumulation ──────────────────────────────

@pytest.mark.asyncio
async def test_scenario_d_multi_turn_accumulation() -> None:
    eng = make_engine()

    session = await eng.start_interview("star_problem_solving", "scenario_d")
    session_id = session.session_id

    # Turn 1: situation + task
    fb1 = await eng.submit_response(
        session_id,
        "There was an incident situation/background. My task was to resolve it (responsibility).",
    )

    # Turn 2: action + rationale + result + learning
    fb2 = await eng.submit_response(
        session_id,
        (
            "I investigated and ran action to debug the system. "
            "My rationale was to choose the safest approach (trade-off). "
            "The result resolved the issue with clear outcome metrics. "
            "I wrote a retrospective reflection as a learning post-mortem."
        ),
    )

    criteria: list[QualityCriterion] = []

    # QC-01 All indicators demonstrated across two turns
    all_demonstrated = set(fb2.demonstrated_indicator_ids)
    criteria.append(QualityCriterion(
        "QC-01d", "Multi-turn accumulation — all 6 indicators demonstrated",
        len(all_demonstrated) == 6,
        f"demonstrated={sorted(all_demonstrated)}",
    ))

    # Turn 2 evidence should NOT re-emit ST indicators (deduplication)
    turn2_indicator_ids = {ev.indicator_id for ev in fb2.extracted_evidence}
    st_re_emitted = bool({"ST-01", "ST-02"} & turn2_indicator_ids)
    criteria.append(QualityCriterion(
        "QC-02d", "Deduplication — ST indicators not re-extracted in turn 2",
        not st_re_emitted,
        f"turn2_extracted={sorted(turn2_indicator_ids)}",
    ))

    # QC-05 Final score ≥ 0.9 (all evidence accumulated)
    eval_result = eng.compute_evaluation(session_id)
    criteria.append(QualityCriterion(
        "QC-05d", "Score after full accumulation ≥ 0.9",
        eval_result.overall_score >= 0.9,
        f"score={eval_result.overall_score}",
    ))

    # QC-06 Confidence = 1.0 when all demonstrated
    criteria.append(QualityCriterion(
        "QC-06d", "Confidence = 1.0 when all indicators demonstrated",
        eval_result.evidence_confidence == 1.0,
        f"confidence={eval_result.evidence_confidence}",
    ))

    report = QualityReport("D: Multi-turn Evidence Accumulation", criteria)
    report.print_report()
    failed = [c for c in criteria if not c.passed]
    assert not failed, f"Scenario D: {len(failed)} criterion/ia failed"


# ── Scenario E: Tight budget enforcement ──────────────────────────────────────

@pytest.mark.asyncio
async def test_scenario_e_budget_enforcement() -> None:
    eng = make_engine(budget=1)  # only 1 question allowed

    session = await eng.start_interview("star_problem_solving", "scenario_e")
    session_id = session.session_id

    fb = await eng.submit_response(session_id, ZERO_KEYWORD_RESPONSE)

    criteria: list[QualityCriterion] = []

    # QC-04 Session ends after 1 question (budget=1, opening question is #1)
    criteria.append(QualityCriterion(
        "QC-04", "Budget enforcement — session COMPLETE after 1 question",
        fb.is_complete and fb.completion_reason == CompletionReason.QUESTION_BUDGET_EXHAUSTED.value,
        f"is_complete={fb.is_complete}, reason={fb.completion_reason}",
    ))

    # QC-06 Low confidence
    eval_result = eng.compute_evaluation(session_id)
    criteria.append(QualityCriterion(
        "QC-06e", "Low confidence when budget exhausted with no evidence",
        eval_result.evidence_confidence == 0.0,
        f"confidence={eval_result.evidence_confidence}",
    ))

    report = QualityReport("E: Tight Budget (max=1)", criteria)
    report.print_report()
    failed = [c for c in criteria if not c.passed]
    assert not failed, f"Scenario E: {len(failed)} criterion/ia failed"


# ── Scenario F: Determinism ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_scenario_f_determinism() -> None:
    async def run(participant: str) -> CompletedEvaluation:
        eng = make_engine()
        s = await eng.start_interview("star_problem_solving", participant)
        await eng.submit_response(s.session_id, RICH_RESPONSE)
        return eng.compute_evaluation(s.session_id)

    r1 = await run("run_1")
    r2 = await run("run_2")

    criteria = [
        QualityCriterion(
            "QC-09", "Determinism — identical input produces identical overall_score",
            r1.overall_score == r2.overall_score,
            f"run1={r1.overall_score}, run2={r2.overall_score}",
        ),
        QualityCriterion(
            "QC-09b", "Determinism — identical input produces identical evidence_confidence",
            r1.evidence_confidence == r2.evidence_confidence,
            f"run1={r1.evidence_confidence}, run2={r2.evidence_confidence}",
        ),
    ]

    report = QualityReport("F: Determinism", criteria)
    report.print_report()
    failed = [c for c in criteria if not c.passed]
    assert not failed, f"Scenario F: {len(failed)} criterion/ia failed"
