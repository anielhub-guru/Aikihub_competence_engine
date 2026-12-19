"""Core Competence Evaluation Engine and State Machine logic."""

import uuid

from competence_engine.providers.base import LLMProvider, Review
from competence_engine.providers.errors import ProviderError
from competence_engine.schemas.evaluation import (
    AnswerReview,
    CoachingSummary,
    CompletedEvaluation,
    DimensionEvaluation,
)
from competence_engine.schemas.evidence import EvidenceItem
from competence_engine.schemas.framework import CompetencyPack, Dimension, Indicator
from competence_engine.schemas.interview import (
    CompletionReason,
    InterviewSession,
    PlanItem,
    SessionStatus,
    Turn,
)
from competence_engine.schemas.responses import TurnFeedback
from competence_engine.storage.sqlite import SQLiteSessionStore


# Domain questions come first: a drill adds a depth probe after only every other topic's opener.
PROBE_EVERY = 4


def probe_count(planned: int) -> int:
    """How many depth probes a drill of `planned` written questions gets (after planned question 1, 5, 9...)."""
    return sum(1 for asked in range(1, planned) if asked % PROBE_EVERY == 1)


_NON_ANSWER_PHRASES = (
    "don't know", "dont know", "do not know", "no idea", "not sure", "nothing comes to mind",
    "can't think", "cant think", "cannot think", "can't describe", "can't remember", "no comment",
    "i have nothing", "skip", "pass", "next question", "move on",
)


def guard_score(answer: str, score: int | None) -> int | None:
    """Hard limits on a model's rating so a non-answer can never score well.

    "I don't know" and dodging score 1; very short answers can't beat 3; short ones can't beat 6."""
    text = " ".join(answer.lower().replace("\u2019", "'").split())
    words = len(text.split())
    if words <= 25 and any(phrase in text for phrase in _NON_ANSWER_PHRASES):
        return 1
    if words < 8:
        return min(score, 3) if score else 3
    if words < 20 and score:
        return min(score, 6)
    return score


class CompetenceEngine:
    """Core evaluation engine orchestrating state transitions, LLM providers, and evaluation."""

    def __init__(
        self,
        provider: LLMProvider,
        store: SQLiteSessionStore | None = None,
        packs: dict[str, CompetencyPack] | None = None,
    ) -> None:
        self.provider = provider
        self.store = store or SQLiteSessionStore()
        self.packs = packs or {}

    def register_pack(self, pack: CompetencyPack) -> None:
        """Register a validated competency framework pack."""
        self.packs[pack.id] = pack

    def get_pack(self, framework_id: str) -> CompetencyPack:
        if framework_id not in self.packs:
            raise KeyError(f"Competency pack '{framework_id}' is not registered.")
        return self.packs[framework_id]

    async def start_interview(
        self,
        framework_id: str,
        participant_id: str = "anonymous",
        context: str = "",
        questions: list[str] | None = None,
    ) -> InterviewSession:
        """Start a session. A drill pack, or an explicit `questions` list (a retake of a past interview), asks a
        written list of questions in order; otherwise every question follows from the last answer."""
        pack = self.get_pack(framework_id)
        session_id = str(uuid.uuid4())
        context = context.strip()[:3000]

        plan: list[PlanItem] = []
        if pack.mode == "drill" or questions:
            plan = await self._make_plan(pack, context, questions)
        # A fresh drill is mostly planned domain questions, with a few adaptive depth probes that follow what the
        # person says; a retake asks only the planned questions so the scores stay comparable.
        probes = bool(plan) and not questions

        opening = pack.opening_question
        if plan:
            opening = plan[0].question
        elif context:
            try:
                opening = (await self.provider.generate_opening(pack, context)).strip() or opening
            except Exception:  # noqa: BLE001 - a model hiccup must never block the start
                opening = pack.opening_question

        initial_turn = Turn(
            turn_id="turn_1",
            question=opening,
            response=None,
            covers=plan[0].covers if plan else [],
        )

        session = InterviewSession(
            session_id=session_id,
            framework_id=framework_id,
            participant_id=participant_id,
            status=SessionStatus.ASK,
            current_turn=1,
            questions_asked=1,
            question_budget=(len(plan) + (probe_count(len(plan)) if probes else 0)) or pack.max_question_budget,
            turns=[initial_turn],
            evidence=[],
            completion_reason=None,
            participant_context=context,
            plan=plan,
            probes=probes,
        )

        self.store.save_session(session)
        return session

    async def _make_plan(
        self, pack: CompetencyPack, context: str, questions: list[str] | None
    ) -> list[PlanItem]:
        """The drill's question list, written now. A retake keeps its questions even if the notes can't be written."""
        fixed = [q.strip() for q in (questions or []) if q.strip()][:12]
        try:
            items = await self.provider.generate_plan(
                context, len(fixed) or pack.max_question_budget, fixed or None
            )
        except ProviderError:
            if not fixed:
                raise
            items = []
        if fixed and not items:
            items = [PlanItem(question=q) for q in fixed]
        if not items:
            raise ProviderError("malformed_response", "The model did not return a usable list of questions.")
        return items

    async def submit_response(
        self,
        session_id: str,
        response_text: str,
    ) -> TurnFeedback:
        session = self.store.get_session(session_id)
        if not session:
            raise KeyError(f"Interview session '{session_id}' not found.")

        if session.status == SessionStatus.COMPLETE:
            raise ValueError(f"Interview session '{session_id}' is already completed.")

        pack = self.get_pack(session.framework_id)
        current_turn = session.turns[-1]
        analysed_turn_id = current_turn.turn_id
        current_turn.response = response_text.strip()

        # Reject trivial / insufficient responses
        if len(current_turn.response) < 3:
            session.status = SessionStatus.COMPLETE
            session.completion_reason = CompletionReason.INSUFFICIENT_PARTICIPANT_RESPONSE
            self.store.save_session(session)
            return self._build_feedback(
                session=session,
                turn_id=analysed_turn_id,
                extracted_this_turn=[],
                next_question=None,
                all_indicators_count=sum(len(d.indicators) for d in pack.dimensions),
            )

        if session.plan:
            return await self._submit_planned(session, current_turn, analysed_turn_id)

        session.status = SessionStatus.ANALYZE

        # Extract evidence using LLM provider
        extraction = await self.provider.extract_evidence(pack, session.turns, current_turn)
        current_turn.evidence_extracted = extraction.evidence_items

        # Deduplicate and accumulate evidence
        existing_indicator_ids = {ev.indicator_id for ev in session.evidence if ev.demonstrated}
        for ev in extraction.evidence_items:
            if ev.demonstrated and ev.indicator_id not in existing_indicator_ids:
                session.evidence.append(ev)
                existing_indicator_ids.add(ev.indicator_id)

        all_indicators = [ind for dim in pack.dimensions for ind in dim.indicators]
        demonstrated_ids = {ev.indicator_id for ev in session.evidence if ev.demonstrated}
        required_indicators = [ind for ind in all_indicators if ind.required]
        missing_required = [ind for ind in required_indicators if ind.id not in demonstrated_ids]
        all_missing = [ind for ind in all_indicators if ind.id not in demonstrated_ids]

        # ── Stopping rules ────────────────────────────────────────────────
        if not all_missing:
            session.status = SessionStatus.COMPLETE
            session.completion_reason = CompletionReason.EVIDENCE_SUFFICIENT
            self.store.save_session(session)
            return self._build_feedback(
                session=session,
                turn_id=analysed_turn_id,
                extracted_this_turn=extraction.evidence_items,
                next_question=None,
                all_indicators_count=len(all_indicators),
            )

        if session.questions_asked >= pack.max_question_budget:
            session.status = SessionStatus.COMPLETE
            session.completion_reason = CompletionReason.QUESTION_BUDGET_EXHAUSTED
            self.store.save_session(session)
            return self._build_feedback(
                session=session,
                turn_id=analysed_turn_id,
                extracted_this_turn=extraction.evidence_items,
                next_question=None,
                all_indicators_count=len(all_indicators),
            )

        # ── Select follow-up target: context-aware progression ────────────
        target_indicator = self._select_target_indicator(
            pack, demonstrated_ids, missing_required, all_missing
        )
        review = await self.provider.generate_followup_with_tip(
            pack, session.turns, target_indicator, session.participant_context
        )
        followup_question = review.question
        self._apply_review(current_turn, review)

        next_turn_id = f"turn_{len(session.turns) + 1}"
        next_turn = Turn(turn_id=next_turn_id, question=followup_question, response=None)
        session.turns.append(next_turn)
        session.current_turn = len(session.turns)
        session.questions_asked += 1
        session.status = SessionStatus.ASK

        self.store.save_session(session)
        return self._build_feedback(
            session=session,
            turn_id=analysed_turn_id,
            extracted_this_turn=extraction.evidence_items,
            next_question=followup_question,
            all_indicators_count=len(all_indicators),
            turn=current_turn,
        )

    async def _submit_planned(
        self, session: InterviewSession, current_turn: Turn, analysed_turn_id: str
    ) -> TurnFeedback:
        """Drill: the next question is already written. The model only rates the answer, checks the facts and
        teaches the key terms; evidence extraction is skipped."""
        pack = self.get_pack(session.framework_id)
        planned_asked = sum(1 for t in session.turns if not t.probe)
        # Now and then, after a planned opener, probe how deep the answer goes (while planned questions remain),
        # then carry on with the planned list.
        probe = (
            session.probes
            and not current_turn.probe
            and planned_asked % PROBE_EVERY == 1
            and planned_asked < len(session.plan)
        )
        if not probe and planned_asked >= len(session.plan):
            session.status = SessionStatus.COMPLETE
            session.completion_reason = CompletionReason.QUESTION_BUDGET_EXHAUSTED
            self.store.save_session(session)
            return self._build_feedback(session, analysed_turn_id, [], None, 0)

        planned = None if probe else session.plan[planned_asked]
        review = await self.provider.generate_followup_with_tip(
            pack,
            session.turns,
            None,
            session.participant_context,
            planned_next=planned.question if planned else None,
            probe=probe,
        )
        self._apply_review(current_turn, review)
        session.turns.append(
            Turn(
                turn_id=f"turn_{len(session.turns) + 1}",
                question=planned.question if planned else review.question,
                covers=planned.covers if planned else [],
                probe=probe,
            )
        )
        session.current_turn = len(session.turns)
        session.questions_asked += 1
        session.status = SessionStatus.ASK
        self.store.save_session(session)
        return self._build_feedback(session, analysed_turn_id, [], session.turns[-1].question, 0, turn=current_turn)

    @staticmethod
    def _apply_review(turn: Turn, review: Review) -> None:
        turn.answer_score = guard_score(turn.response or "", review.score)
        turn.coaching_tip = review.tip
        turn.better_answer = review.better
        turn.correct = review.correct
        turn.terms = review.terms

    # ── Internal helpers ──────────────────────────────────────────────────

    def _build_feedback(
        self,
        session: InterviewSession,
        turn_id: str,
        extracted_this_turn: list[EvidenceItem],
        next_question: str | None,
        all_indicators_count: int,
        turn: Turn | None = None,
    ) -> TurnFeedback:
        demonstrated_ids = [
            ev.indicator_id for ev in session.evidence if ev.demonstrated
        ]
        all_ids = set()
        if session.framework_id in self.packs:
            pack = self.packs[session.framework_id]
            all_ids = {ind.id for dim in pack.dimensions for ind in dim.indicators}
        missing_ids = sorted(all_ids - set(demonstrated_ids))
        confidence = round(
            len(demonstrated_ids) / all_indicators_count if all_indicators_count > 0 else 0.0,
            2,
        )
        return TurnFeedback(
            session_id=session.session_id,
            turn_id=turn_id,
            status=session.status.value,
            completion_reason=(
                session.completion_reason.value if session.completion_reason else None
            ),
            is_complete=(session.status == SessionStatus.COMPLETE),
            extracted_evidence=extracted_this_turn,
            demonstrated_indicator_ids=demonstrated_ids,
            missing_indicator_ids=missing_ids,
            evidence_confidence=confidence,
            next_question=next_question,
            coaching_tip=turn.coaching_tip if turn else None,
            answer_score=turn.answer_score if turn else None,
            better_answer=turn.better_answer if turn else None,
            correct=turn.correct if turn else None,
            terms=turn.terms if turn else [],
            questions_asked=session.questions_asked,
            question_budget=session.question_budget,
        )

    def complete_interview(self, session_id: str) -> InterviewSession:
        session = self.store.get_session(session_id)
        if not session:
            raise KeyError(f"Interview session '{session_id}' not found.")

        session.status = SessionStatus.COMPLETE
        session.completion_reason = CompletionReason.MANUAL_TERMINATION
        self.store.save_session(session)
        return session

    def compute_evaluation(self, session_id: str) -> CompletedEvaluation:
        session = self.store.get_session(session_id)
        if not session:
            raise KeyError(f"Interview session '{session_id}' not found.")

        pack = self.get_pack(session.framework_id)
        if session.plan:
            # A drill is rated answer by answer: no evidence dimensions to show.
            return CompletedEvaluation(
                session_id=session.session_id,
                framework_id=session.framework_id,
                overall_score=0.0,
                evidence_confidence=1.0,
                dimensions=[],
                coaching_summary=CoachingSummary(
                    key_strength=f"You worked through {sum(1 for t in session.turns if t.response)} question(s).",
                    next_improvement="Read the stronger answers and key terms below, then retake this interview "
                    "to see how much you improve.",
                ),
            )
        demonstrated_map: dict[str, list[EvidenceItem]] = {}
        for ev in session.evidence:
            if ev.demonstrated:
                demonstrated_map.setdefault(ev.indicator_id, []).append(ev)

        # Build a flat indicator lookup: id -> Indicator object
        indicator_lookup: dict[str, object] = {
            ind.id: ind
            for dim in pack.dimensions
            for ind in dim.indicators
        }

        dimension_evaluations: list[DimensionEvaluation] = []
        overall_score = 0.0
        total_indicators_count = sum(len(dim.indicators) for dim in pack.dimensions)
        total_demonstrated_count = len(demonstrated_map)

        for dim in pack.dimensions:
            dim_eval = self._evaluate_dimension(dim, demonstrated_map, indicator_lookup)
            dimension_evaluations.append(dim_eval)
            overall_score += dim.weight * dim_eval.score

        overall_score = round(min(max(overall_score, 0.0), 1.0), 2)
        overall_confidence = round(
            total_demonstrated_count / total_indicators_count if total_indicators_count > 0 else 0.0,
            2,
        )

        coaching_summary = self._generate_coaching_summary(dimension_evaluations, pack)

        return CompletedEvaluation(
            session_id=session.session_id,
            framework_id=session.framework_id,
            overall_score=overall_score,
            evidence_confidence=overall_confidence,
            dimensions=dimension_evaluations,
            coaching_summary=coaching_summary,
        )

    async def compute_evaluation_async(self, session_id: str) -> CompletedEvaluation:
        """The evaluation with a model-written summary, every answer next to a stronger example, and an overall
        score based on the per-answer ratings (falls back to the templated report if the model is unavailable)."""
        evaluation = self.compute_evaluation(session_id)
        session = self.store.get_session(session_id)
        if not session:
            return evaluation
        answered = [t for t in session.turns if t.response]
        if not answered:
            return evaluation

        # Hard limits first: a non-answer gets its low score even where the model never rated it.
        for turn in answered:
            if turn.answer_score is None:
                turn.answer_score = guard_score(turn.response or "", None)

        cached = session.coaching_summary
        if cached:
            evaluation.coaching_summary = CoachingSummary(
                key_strength=cached["key_strength"], next_improvement=cached["next_improvement"]
            )
        else:
            try:
                summary = await self.provider.generate_coaching_summary(
                    answered, session.participant_context
                )
            except Exception:  # noqa: BLE001 - the report must always load
                summary = None
            if summary:
                last = answered[-1]
                if last.answer_score is None and summary.score:
                    last.answer_score = guard_score(last.response or "", summary.score)
                if last.better_answer is None:
                    last.better_answer = summary.better
                if last.correct is None:
                    last.correct = summary.correct
                if not last.terms:
                    last.terms = summary.terms
                evaluation.coaching_summary = CoachingSummary(
                    key_strength=summary.strength, next_improvement=summary.step
                )
                session.coaching_summary = evaluation.coaching_summary.model_dump()
            self.store.save_session(session)

        rated = [t.answer_score for t in answered if t.answer_score]
        if rated:
            evaluation.overall_score = round(min(max(sum(rated) / len(rated) / 10, 0.0), 1.0), 2)
        evaluation.answers = [
            AnswerReview(
                question=t.question,
                answer=t.response or "",
                score=t.answer_score,
                tip=t.coaching_tip,
                better_answer=t.better_answer,
                correct=t.correct,
                terms=t.terms,
                probe=t.probe,
            )
            for t in answered
        ]
        return evaluation

    def _select_target_indicator(
        self,
        pack: CompetencyPack,
        demonstrated_ids: set[str],
        missing_required: list[Indicator],
        all_missing: list[Indicator],
    ) -> Indicator:
        """
        Selects the most contextually natural missing indicator to probe next.

        Conversational Progression Rules:
        1. Action step (AC-01) demonstrated but Outcome (RS-01) or Rationale (AC-02) missing → probe Outcome or Rationale first!
        2. Outcome (RS-01) demonstrated but Action step (AC-01) missing → probe Action step!
        3. Action (AC-01) & Outcome (RS-01) demonstrated but Situation (ST-01/ST-02) missing → probe Situation context.
        4. Default: fallback to highest-weighted missing required indicator.
        """
        missing_map = {ind.id: ind for ind in (missing_required or all_missing)}

        # Rule 1: Actions demonstrated, probe Result (RS-01) or Rationale (AC-02)
        if "AC-01" in demonstrated_ids:
            if "RS-01" in missing_map:
                return missing_map["RS-01"]
            if "AC-02" in missing_map:
                return missing_map["AC-02"]

        # Rule 2: Result demonstrated, probe Action steps (AC-01)
        if "RS-01" in demonstrated_ids and "AC-01" in missing_map:
            return missing_map["AC-01"]

        # Rule 3: Actions & Result demonstrated, probe Situation framing (ST-01 or ST-02)
        if "AC-01" in demonstrated_ids and "RS-01" in demonstrated_ids:
            if "ST-01" in missing_map:
                return missing_map["ST-01"]
            if "ST-02" in missing_map:
                return missing_map["ST-02"]

        # Rule 4: Default to first missing required indicator (or overall missing)
        return missing_required[0] if missing_required else all_missing[0]

    def _evaluate_dimension(
        self,
        dim: Dimension,
        demonstrated_map: dict[str, list[EvidenceItem]],
        indicator_lookup: dict[str, object] | None = None,
    ) -> DimensionEvaluation:
        demonstrated_ids: list[str] = []
        missing_ids: list[str] = []
        evidence_items: list[EvidenceItem] = []

        total_points = 0.0
        max_points = 0.0

        for ind in dim.indicators:
            ind_weight = 1.0 if ind.required else 0.5
            max_points += ind_weight

            if ind.id in demonstrated_map:
                demonstrated_ids.append(ind.id)
                total_points += ind_weight
                # Stamp human-readable description onto each evidence item
                for ev in demonstrated_map[ind.id]:
                    ev.indicator_description = ind.description
                evidence_items.extend(demonstrated_map[ind.id])
            else:
                missing_ids.append(ind.id)

        dim_score = round(total_points / max_points if max_points > 0 else 0.0, 2)
        dim_confidence = round(len(demonstrated_ids) / len(dim.indicators), 2)

        return DimensionEvaluation(
            dimension_id=dim.id,
            name=dim.name,
            weight=dim.weight,
            score=dim_score,
            confidence=dim_confidence,
            demonstrated_indicators=demonstrated_ids,
            missing_indicators=missing_ids,
            evidence=evidence_items,
        )

    def _generate_coaching_summary(
        self,
        dimensions: list[DimensionEvaluation],
        pack: CompetencyPack | None = None,
    ) -> CoachingSummary:
        # Build a lookup: indicator_id -> description, from the pack if available
        indicator_desc: dict[str, str] = {}
        if pack:
            for dim in pack.dimensions:
                for ind in dim.indicators:
                    indicator_desc[ind.id] = ind.description

        # ── Key strength: highest weighted-score dimension with evidence quote ──
        scored = [d for d in dimensions if d.score > 0.0]
        sorted_by_score = sorted(scored, key=lambda d: d.weight * d.score, reverse=True)
        top_dim = sorted_by_score[0] if sorted_by_score else None

        if top_dim and top_dim.evidence:
            # Surface the first verbatim quote as proof
            first_quote = top_dim.evidence[0].quote
            key_strength = (
                f"You demonstrated clear competence in *{top_dim.name}* "
                f"(score {top_dim.score:.0%}). "
                f"For example, you said: \"{first_quote}\". "
                f"This directly evidenced {len(top_dim.demonstrated_indicators)} "
                f"of {len(top_dim.demonstrated_indicators) + len(top_dim.missing_indicators)} "
                f"expected indicators."
            )
        elif top_dim:
            key_strength = (
                f"You showed engagement with *{top_dim.name}* (score {top_dim.score:.0%}), "
                f"though more concrete detail would strengthen the evidence."
            )
        else:
            key_strength = (
                "You engaged with the question, which is the starting point. "
                "Providing specific, concrete examples in future responses will help "
                "surface your full capability."
            )

        # ── Next improvement: dimension with highest weighted gap ──────────────
        def gap_priority(d: DimensionEvaluation) -> float:
            total = len(d.demonstrated_indicators) + len(d.missing_indicators)
            if total == 0:
                return 0.0
            return d.weight * (len(d.missing_indicators) / total)

        sorted_by_gap = sorted(dimensions, key=gap_priority, reverse=True)
        improve_dim = sorted_by_gap[0] if sorted_by_gap and sorted_by_gap[0].missing_indicators else None

        if improve_dim:
            # Resolve indicator IDs to human-readable descriptions
            missing_descriptions = [
                indicator_desc.get(ind_id, ind_id)
                for ind_id in improve_dim.missing_indicators
            ]
            missing_text = "; ".join(f'"{desc}"' for desc in missing_descriptions)

            next_improvement = (
                f"Your biggest growth opportunity is *{improve_dim.name}* "
                f"(currently {improve_dim.score:.0%}, weight {improve_dim.weight:.0%} of total score). "
                f"The interview didn't capture evidence for: {missing_text}. "
                f"In your next practice, aim to describe a specific example that shows "
                f"{'that behaviour' if len(missing_descriptions) == 1 else 'those behaviours'} "
                f"with a clear action you took and what resulted."
            )
        else:
            next_improvement = (
                "Excellent — all required indicators were demonstrated. "
                "Continue developing optional depth indicators such as post-incident reflection "
                "and preventive learning to further elevate your evaluation."
            )

        return CoachingSummary(
            key_strength=key_strength,
            next_improvement=next_improvement,
        )

