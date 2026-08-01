"""Core Competence Evaluation Engine and State Machine logic."""

import uuid

from competence_engine.providers.base import LLMProvider
from competence_engine.schemas.evaluation import (
    CoachingSummary,
    CompletedEvaluation,
    DimensionEvaluation,
)
from competence_engine.schemas.evidence import EvidenceItem
from competence_engine.schemas.framework import CompetencyPack, Dimension
from competence_engine.schemas.interview import (
    CompletionReason,
    InterviewSession,
    SessionStatus,
    Turn,
)
from competence_engine.schemas.responses import TurnFeedback
from competence_engine.storage.sqlite import SQLiteSessionStore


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
    ) -> InterviewSession:
        pack = self.get_pack(framework_id)
        session_id = str(uuid.uuid4())

        initial_turn = Turn(
            turn_id="turn_1",
            question=pack.opening_question,
            response=None,
        )

        session = InterviewSession(
            session_id=session_id,
            framework_id=framework_id,
            participant_id=participant_id,
            status=SessionStatus.ASK,
            current_turn=1,
            questions_asked=1,
            question_budget=pack.max_question_budget,
            turns=[initial_turn],
            evidence=[],
            completion_reason=None,
        )

        self.store.save_session(session)
        return session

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

        # ── Select follow-up target: required gaps first ──────────────────
        target_indicator = missing_required[0] if missing_required else all_missing[0]
        followup_question = await self.provider.generate_followup(
            pack, session.turns, target_indicator
        )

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
        )

    # ── Internal helpers ──────────────────────────────────────────────────

    def _build_feedback(
        self,
        session: InterviewSession,
        turn_id: str,
        extracted_this_turn: list[EvidenceItem],
        next_question: str | None,
        all_indicators_count: int,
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
        demonstrated_map: dict[str, list[EvidenceItem]] = {}
        for ev in session.evidence:
            if ev.demonstrated:
                demonstrated_map.setdefault(ev.indicator_id, []).append(ev)

        dimension_evaluations: list[DimensionEvaluation] = []
        overall_score = 0.0
        total_indicators_count = sum(len(dim.indicators) for dim in pack.dimensions)
        total_demonstrated_count = len(demonstrated_map)

        for dim in pack.dimensions:
            dim_eval = self._evaluate_dimension(dim, demonstrated_map)
            dimension_evaluations.append(dim_eval)
            overall_score += dim.weight * dim_eval.score

        overall_score = round(min(max(overall_score, 0.0), 1.0), 2)
        overall_confidence = round(
            total_demonstrated_count / total_indicators_count if total_indicators_count > 0 else 0.0,
            2,
        )

        coaching_summary = self._generate_coaching_summary(dimension_evaluations)

        return CompletedEvaluation(
            session_id=session.session_id,
            framework_id=session.framework_id,
            overall_score=overall_score,
            evidence_confidence=overall_confidence,
            dimensions=dimension_evaluations,
            coaching_summary=coaching_summary,
        )

    def _evaluate_dimension(
        self,
        dim: Dimension,
        demonstrated_map: dict[str, list[EvidenceItem]],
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
    ) -> CoachingSummary:
        # Find highest scoring dimension for strength
        sorted_by_score = sorted(dimensions, key=lambda d: d.score, reverse=True)
        top_dim = sorted_by_score[0] if sorted_by_score else None

        if top_dim and top_dim.score > 0.0:
            key_strength = (
                f"Strong performance in {top_dim.name} (score: {top_dim.score:.0%}). "
                f"Demonstrated {len(top_dim.demonstrated_indicators)} indicator(s)."
            )
        else:
            key_strength = "Initial engagement demonstrated willingness to discuss technical problem-solving."

        # Find dimension with most missing indicators or lowest score for improvement
        sorted_by_missing = sorted(dimensions, key=lambda d: len(d.missing_indicators), reverse=True)
        improve_dim = sorted_by_missing[0] if sorted_by_missing else None

        if improve_dim and improve_dim.missing_indicators:
            next_improvement = (
                f"Focus on strengthening {improve_dim.name} by providing explicit evidence "
                f"for missing indicators: {', '.join(improve_dim.missing_indicators)}."
            )
        else:
            next_improvement = "Continue practicing thorough technical framing and reflecting on post-incident learnings."

        return CoachingSummary(
            key_strength=key_strength,
            next_improvement=next_improvement,
        )
