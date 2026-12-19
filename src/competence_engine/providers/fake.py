"""Deterministic Fake LLM Provider — keyword-based extraction with context-aware follow-ups."""

from competence_engine.providers.base import LLMProvider
from competence_engine.schemas.evidence import EvidenceItem, ExtractionResult
from competence_engine.schemas.framework import CompetencyPack, Indicator
from competence_engine.schemas.interview import PlanItem, Turn

# Maps every indicator ID to: (keywords, default follow-up question)
#
# Keyword design principles:
# - AC-01 uses PAST-TENSE execution verbs only ("diagnosed", "debugged") so that
#   intent statements like "my task was to investigate and fix it" do NOT trigger it.
# - RS-01 no longer includes "fixed" — that word is ambiguous and was causing vague
#   one-liners ("I fixed the problem") to incorrectly match both AC-01 and RS-01.
# - ST-01 covers incident/outage nouns but NOT action verbs.
_INDICATOR_TEMPLATES: dict[str, tuple[list[str], str]] = {
    "ST-01": (
        ["situation", "background", "problem", "incident", "context", "scenario", "outage", "event"],
        "To make sure I understand the full picture — could you briefly describe the situation "
        "or context that led to this challenge?",
    ),
    "ST-02": (
        ["task", "objective", "goal", "responsibility", "assigned", "role", "owned", "accountable"],
        "What specifically was *your* responsibility in that situation? "
        "What were you personally trying to achieve?",
    ),
    "AC-01": (
        [
            "diagnosed", "investigated", "troubleshot", "debugged", "checked",
            "inspected", "deployed", "implemented", "captured", "analyzed",
            "configured", "patched", "monitored", "queried", "profiled",
            "traced", "restarted", "rolled back", "thread dump",
        ],
        "Walk me through the specific steps you took to investigate or address that — "
        "what did you actually do first, second, and so on?",
    ),
    "AC-02": (
        ["rationale", "trade-off", "decided", "reason", "chose", "because", "opted", "approach"],
        "What specific technical approach or fix did you decide on, "
        "and why did you choose that option over alternatives?",
    ),
    "RS-01": (
        [
            "result", "outcome", "resolved", "impact", "metrics", "improved", "reduced",
            "achieved", "eliminated", "restored", "latency", "downtime", "zero downtime",
            "successfully", "percentage", "%",
        ],
        "What was the end result? How did things look after you finished — "
        "any metrics or concrete impact you can share?",
    ),
    "RS-02": (
        [
            "learning", "post-mortem", "future", "prevent", "reflection",
            "retrospective", "takeaway", "lesson", "next time",
        ],
        "Looking back, what did you learn from this, and how has it changed "
        "how you approach similar problems?",
    ),
}

# Cross-dimension bridging templates.
# Used when the engine's _select_target_indicator routes to a dimension the participant
# has NOT addressed yet, but they DID address a different dimension — so the question
# should acknowledge what they said and bridge naturally to the gap.
_CROSS_DIM_TEMPLATES: dict[str, str] = {
    # Engine wants Result — participant just described Actions
    "RS-01": (
        "You've described the steps you took — what was the final outcome or measurable impact "
        "after you completed that work?"
    ),
    # Engine wants Action — participant jumped straight to the Result
    "AC-01": (
        "That's a strong result. What specific technical steps did you take "
        "to achieve that outcome?"
    ),
    # Engine wants Situation — participant gave Actions + Result without context
    "ST-01": (
        "Just to frame the full story — could you briefly describe the incident or situation "
        "that required you to take those actions in the first place?"
    ),
    # Engine wants Responsibility — participant gave Actions + Result without ownership
    "ST-02": (
        "And what was *your* specific role in that effort? "
        "Were you the primary owner, or were you supporting the team?"
    ),
    # Engine wants Rationale — participant described Actions but not why
    "AC-02": (
        "You walked through the steps you took — why did you choose that particular approach "
        "over other options you might have considered?"
    ),
    # Engine wants Learning — participant described Result but not reflection
    "RS-02": (
        "Looking back on how it was resolved, what key learning or process change "
        "came out of this experience for you or your team?"
    ),
}

# Phrases that signal the participant is deflecting or refusing to engage
_DEFLECTION_SIGNALS = [
    "skip", "next question", "move on", "don't know", "not sure", "no idea",
    "pass", "can we move", "i'd rather", "i prefer not",
]


class DeterministicFakeProvider(LLMProvider):
    """
    Deterministic LLM provider for fast, reproducible tests.

    Evidence extraction
    -------------------
    - Only inspects the *current* response text (cross-turn deduplication is
      handled by the engine via demonstrated_ids in session state).
    - Past-tense execution verbs prevent vague intent phrases from triggering
      action-execution indicators prematurely.

    Follow-up generation
    --------------------
    Priority order:
    1. Deflection detected  → graceful re-anchor (non-punitive)
    2. Cross-dimension gap  → bridging question that acknowledges what was said
    3. Per-indicator default → targeted probe from _INDICATOR_TEMPLATES
    4. Final fallback       → generic open probe using indicator description
    """

    def __init__(self, keyword_mapping: dict[str, list[str]] | None = None) -> None:
        if keyword_mapping is not None:
            self.keyword_mapping = keyword_mapping
        else:
            self.keyword_mapping = {
                ind_id: keywords
                for ind_id, (keywords, _) in _INDICATOR_TEMPLATES.items()
            }

    async def extract_evidence(
        self,
        pack: CompetencyPack,
        turns: list[Turn],
        current_turn: Turn,
    ) -> ExtractionResult:
        response_text = (current_turn.response or "").lower()

        # Indicators already proven in prior turns — skip to avoid double-counting
        already_demonstrated: set[str] = set()
        for turn in turns:
            if turn.turn_id == current_turn.turn_id:
                continue
            for item in turn.evidence_extracted:
                if item.demonstrated:
                    already_demonstrated.add(item.indicator_id)

        all_indicators = [ind for dim in pack.dimensions for ind in dim.indicators]
        extracted: list[EvidenceItem] = []
        demonstrated_this_turn: set[str] = set()

        for ind in all_indicators:
            if ind.id in already_demonstrated:
                continue
            keywords = self.keyword_mapping.get(ind.id, [ind.id.lower()])
            matching_kw = [kw for kw in keywords if kw in response_text]
            if matching_kw:
                sentences = [
                    s.strip()
                    for s in response_text.replace(".", ". ").split(". ")
                    if any(kw in s for kw in matching_kw)
                ]
                quote = sentences[0] if sentences else f"({', '.join(matching_kw)})"
                extracted.append(
                    EvidenceItem(
                        indicator_id=ind.id,
                        source_turn_id=current_turn.turn_id,
                        quote=quote,
                        explanation=(
                            f"Keyword(s) [{', '.join(matching_kw)}] observed in response — "
                            f"supports indicator: {ind.description}"
                        ),
                        demonstrated=True,
                    )
                )
                demonstrated_this_turn.add(ind.id)

        all_demonstrated = already_demonstrated | demonstrated_this_turn
        missing = [ind.id for ind in all_indicators if ind.id not in all_demonstrated]

        return ExtractionResult(
            evidence_items=extracted,
            missing_indicator_ids=missing,
        )

    async def generate_followup(
        self,
        pack: CompetencyPack,
        turns: list[Turn],
        target_indicator: Indicator,
        context: str = "",
    ) -> str:
        del context
        # ── 1. Deflection detection ────────────────────────────────────────
        last_response = ""
        for turn in reversed(turns):
            if turn.response:
                last_response = turn.response.lower()
                break
        if any(signal in last_response for signal in _DEFLECTION_SIGNALS):
            return (
                "No problem at all — if a specific incident doesn't come to mind straight away, "
                "feel free to draw on any technical project or challenge you've worked on recently, "
                "even from earlier in your career."
            )

        # ── 2. Cross-dimension bridging ────────────────────────────────────
        # Use the bridging template when the participant evidenced a different
        # dimension than the one we're now probing (so we can acknowledge what
        # they said before pivoting to the gap).
        if target_indicator.id in _CROSS_DIM_TEMPLATES:
            # Collect indicators extracted in the most recent evidence-bearing turn
            last_turn_indicators: set[str] = set()
            for turn in reversed(turns):
                if turn.evidence_extracted:
                    for ev in turn.evidence_extracted:
                        if ev.demonstrated:
                            last_turn_indicators.add(ev.indicator_id)
                    break

            ind_to_dim: dict[str, str] = {
                ind.id: dim.id
                for dim in pack.dimensions
                for ind in dim.indicators
            }
            target_dim = ind_to_dim.get(target_indicator.id, "")
            last_turn_dims = {ind_to_dim.get(i, "") for i in last_turn_indicators}

            if last_turn_dims and target_dim not in last_turn_dims:
                return _CROSS_DIM_TEMPLATES[target_indicator.id]

        # ── 3. Per-indicator default template ──────────────────────────────
        if target_indicator.id in _INDICATOR_TEMPLATES:
            return _INDICATOR_TEMPLATES[target_indicator.id][1]

        # ── 4. Final fallback ──────────────────────────────────────────────
        return f"Could you tell me more about {target_indicator.description.lower()}?"

    async def generate_plan(
        self, context: str, count: int, questions: list[str] | None = None
    ) -> list[PlanItem]:
        if questions:
            return [PlanItem(question=q, covers=[f"note {i}"]) for i, q in enumerate(questions, 1)]
        subject = context.strip().split(".")[0] or "your field"
        return [
            PlanItem(question=f"Question {i} about {subject}?", covers=[f"point {i}a", f"point {i}b"])
            for i in range(1, count + 1)
        ]
