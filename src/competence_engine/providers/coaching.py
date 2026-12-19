"""Shared prompts and parsing for the spoken conversation coach.

The coach must LISTEN: every question is built from what the person just said and what they told us about
themselves, and every turn carries one short tip for giving a better answer.
"""

import re

from competence_engine.providers.base import Review, Summary
from competence_engine.schemas.framework import CompetencyPack, Indicator
from competence_engine.schemas.interview import PlanItem, Term, Turn

OPENING_SYSTEM = (
    "You are a warm, sharp conversation coach running a spoken practice session. The person has told you "
    "who they are and what they are preparing for. Write the FIRST question of the session.\n"
    "Rules:\n"
    "1. Tailor it to their field and goal, using their own words (their subject, exam, role).\n"
    "2. Ask them to explain or walk through something concrete from their world, out loud.\n"
    "3. One question, at most two short sentences, natural spoken English.\n"
    "4. Output only the question."
)

def _head(with_question: bool) -> str:
    lines = [
        "You are a warm, sharp conversation coach running a spoken practice session. You listen closely to the "
        "person and help them give better answers.",
        "Reply in EXACTLY this format, {n} lines:",
        "ON_TOPIC: <yes, partly or no: did their LAST answer address the question asked?>",
        "SPECIFIC: <yes, partly or no: concrete details, names, numbers or steps, not generalities?>",
        "REASONED: <yes, partly or no: did they explain WHY, the logic behind it?>",
        "EXAMPLE: <yes, partly or no: did they give a real, specific example or evidence?>",
        "CORRECT: <yes, no or unsure: are the facts and claims in their last answer right?>",
        "TIP: <one short sentence of specific advice that would make their last answer stronger>",
        "BETTER: <a model answer to the question they were just asked, in the first person, 1-3 sentences, in "
        "their own field, showing what a strong answer sounds like>",
        "TERMS: <1-3 key terms the question is about, each as: term = one-line plain definition, separated by "
        "semicolons>",
    ]
    if with_question:
        lines.append("QUESTION: <one natural spoken follow-up question>")
    lines[1] = lines[1].format(n=len(lines) - 2)
    return "\n".join(lines) + "\nRules:\n"


def _rules(items: list[str]) -> str:
    return "".join(f"{i}. {text}\n" for i, text in enumerate(items, 1))


_R_BUILD = "The QUESTION must build on a specific detail in their LAST answer, in their own subject and words."
_R_NOREPEAT = "Never repeat or rephrase a question already asked. Never fall back to generic wording."
_R_STEER = (
    "Gently steer toward the missing area named below, but express it in terms of THEIR field, "
    "not as a generic workplace or IT scenario."
)
_R_ONLY_LAST = (
    "Rate and teach ONLY the last question and the answer given to it. Every line, including BETTER, TIP and "
    "TERMS, is about that question alone. Never answer, mention or hint at any other question."
)
_R_TIP = (
    "The TIP is about how they answered (structure, concrete example, reasoning, result, clarity), "
    "and refers to what they actually said. If they steered toward their own strength without answering the "
    "question asked, the TIP is: answer the question in one sentence first, then bridge to the strength."
)
_R_LEN = "Keep the QUESTION under 30 words, as if speaking. No preamble, no indicator names or IDs."
_R_STRICT = (
    "Judge the four checks honestly and tell answers apart: \"yes\" only when it is clearly and fully true "
    "(a yes for EXAMPLE needs a real case with who, what or a number); \"partly\" when it is there but thin or "
    "vague; \"no\" only when it is missing. Real answers are usually a mix, so do not answer all \"no\" or all "
    "\"yes\". If they said they don't know, couldn't think of anything, or dodged the question, all four are "
    "\"no\", CORRECT is \"unsure\", the TIP says how to handle not knowing (say what they do know, reason it out "
    "loud, or name the first step), and BETTER shows exactly that."
)
_R_CORRECT = (
    "CORRECT is \"no\" ONLY when you are confident something they said is factually wrong (use the private "
    "notes below if given). If you cannot tell, or they made no factual claim, it is \"unsure\". When it is \"no\" "
    "or they did not know, BETTER must state the correct fact plainly, and TERMS must define the concept they "
    "missed. TERMS are plain definitions of the ideas the question is about, never about the person."
)

FOLLOWUP_SYSTEM = _head(True) + _rules([_R_BUILD, _R_NOREPEAT, _R_STEER, _R_TIP, _R_LEN, _R_STRICT, _R_CORRECT])

# Drill: the next question was written when the session started and is added by the engine. The model never sees
# it (a small model answers it instead of the question just asked) and only rates, checks and teaches.
DRILL_SYSTEM = _head(False) + _rules([_R_ONLY_LAST, _R_TIP, _R_STRICT, _R_CORRECT])

PLAN_SYSTEM = (
    "You write the question list for a spoken screening-interview practice session. You are given what the "
    "person said about themselves, possibly with a job description.\n"
    "Write {count} questions as {topics} topics. Each topic is an opener followed by a harder follow-up that adds "
    "a twist: a constraint, a concrete number, or a trap with a hidden flaw.\n"
    "Mix the topics: explain a concept to a non-expert, a scenario with a flaw to spot, a short fundamentals check "
    "from the job's field, and one real experience (\"tell me about a time...\").\n"
    "Every question is one or two spoken sentences, concrete, in the person's own field and the job's "
    "requirements. A question never contains its own answer.\n"
    "After each question write a COVERS line: 2-3 short points a good answer includes, separated by semicolons. "
    "These are private notes for the judge: only things you are certain are true.\n"
    "Format exactly, nothing else:\n"
    "Q1: <question>\nCOVERS: <point>; <point>\nQ2: <question>\nCOVERS: <point>; <point>"
)

PLAN_FIXED_SYSTEM = (
    "You write private judge notes for a spoken screening-interview practice session. The questions are fixed.\n"
    "For each question, copy it exactly, then write a COVERS line: 2-3 short points a good answer includes, "
    "separated by semicolons. Only things you are certain are true.\n"
    "Format exactly, nothing else:\n"
    "Q1: <the question>\nCOVERS: <point>; <point>\nQ2: <the question>\nCOVERS: <point>; <point>"
)


def opening_messages(context: str, pack: CompetencyPack) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": OPENING_SYSTEM},
        {
            "role": "user",
            "content": (
                f"About the person: {context.strip()}\n\n"
                f"Practice area (for background only): {pack.description}\n\n"
                "Write the first question:"
            ),
        },
    ]


def _covers_block(turn: Turn | None) -> str:
    if turn is None or not turn.covers:
        return ""
    points = "; ".join(turn.covers)
    return (
        "Private notes on what a good answer to the question they just answered covers (to judge CORRECT and "
        f"write BETTER; never read them out as a list): {points}\n\n"
    )


def followup_messages(
    turns: list[Turn],
    target: Indicator | None,
    context: str,
    planned_next: str | None = None,
    probe: bool = False,
) -> list[dict[str, str]]:
    """`planned_next` only switches to the drill format; the planned question itself is never shown to the model."""
    transcript = "\n".join(
        f"Coach: {t.question}\nPerson: {t.response or '(no answer)'}" for t in turns
    )
    asked = "\n".join(f"- {t.question}" for t in turns)
    about = context.strip() or "(they did not say)"
    last = turns[-1] if turns else None
    if planned_next:
        steer = ""
        ending = "Now write the four checks, CORRECT, TIP, BETTER and TERMS, about the LAST question and answer only:"
        focus = (
            f"The question to judge (the last one asked): {last.question}\n"
            f"Their answer to it: {last.response or '(no answer)'}\n\n"
            if last
            else ""
        )
    else:
        ending = "Now write the four checks, CORRECT, TIP, BETTER, TERMS and QUESTION:"
        focus = ""
        if probe:
            steer = (
                "Depth probe: write ONE question that follows a specific claim or area they just raised and tests "
                "how deep their knowledge goes: the mechanism, a number, a failure case or a trade-off. Stay "
                "inside the subject of the question they just answered; if they bridged to a strength outside "
                "it, ask how that strength applies to that question.\n\n"
            )
        else:
            steer = f"Missing area to steer toward: {target.description if target else '(none)'}\n\n"
    return [
        {"role": "system", "content": DRILL_SYSTEM if planned_next else FOLLOWUP_SYSTEM},
        {
            "role": "user",
            "content": (
                f"About the person: {about}\n\n"
                f"Conversation so far:\n{transcript}\n\n"
                f"Questions already asked (do not repeat):\n{asked}\n\n"
                f"{_covers_block(last)}"
                f"{steer}"
                f"{focus}"
                f"{ending}"
            ),
        },
    ]


def plan_messages(context: str, count: int, questions: list[str] | None = None) -> list[dict[str, str]]:
    about = context.strip()[:3000] or "(they did not say; use broadly useful professional questions)"
    if questions:
        listed = "\n".join(f"Q{i}: {q}" for i, q in enumerate(questions, 1))
        return [
            {"role": "system", "content": PLAN_FIXED_SYSTEM},
            {"role": "user", "content": f"About the person: {about}\n\nThe questions:\n{listed}\n\nWrite the notes:"},
        ]
    return [
        {"role": "system", "content": PLAN_SYSTEM.format(count=count, topics=max(count // 2, 1))},
        {"role": "user", "content": f"About the person: {about}\n\nWrite the {count} questions:"},
    ]


_FLAG_RE = {
    name: re.compile(rf"(?i)\b{name}\s*[:\-]\s*\**\s*(yes|partly|no)\b")
    for name in ("on_topic", "specific", "reasoned", "example")
}
_LABEL_RE = re.compile(r"(?im)^\s*\**\s*(?:on_topic|specific|reasoned|example|correct|tip|better|terms)\s*[:\-]")
_CORRECT_RE = re.compile(r"(?i)\bcorrect\s*[:\-]\s*\**\s*(yes|no|unsure)\b")
_SCORE_RE = re.compile(r"(?i)\bscore\s*[:\-]\s*\**\s*(\d{1,2})")
_QUESTION_RE = re.compile(r"(?is)\bquestion\s*[:\-]\s*(.+)$")
_TIP_RE = re.compile(r"(?is)\btip\s*[:\-]\s*(.+?)(?=\n\s*\**\s*(?:better|terms|question)\s*[:\-]|\Z)")
_BETTER_RE = re.compile(r"(?is)\bbetter\s*[:\-]\s*(.+?)(?=\n\s*\**\s*(?:terms|question)\s*[:\-]|\Z)")
_TERMS_RE = re.compile(r"(?is)\bterms\s*[:\-]\s*(.+?)(?=\n\s*\**\s*question\s*[:\-]|\Z)")

# A confident "that's wrong" caps the rating: a polished wrong answer must not look good.
WRONG_ANSWER_CAP = 4
# A 9 or 10 needs the facts confirmed right, not just "no wrong claim spotted".
UNCONFIRMED_CAP = 8
# An answer judged off the question can't score well, but one wrong flag shouldn't flatten everything to 1.
OFF_TOPIC_CAP = 2

_POINTS = {"yes": 2, "partly": 1, "no": 0}


def _clean(text: str) -> str:
    return text.strip().strip("*").strip().strip('"“”').strip()


_TERM_SPLIT_RE = re.compile(r"^\**([^=:–—]{2,48}?)\**\s*(?:=|:|—|–|\s-\s)\s*(.+)$")
_BULLET_RE = re.compile(r"^\s*(?:[-•*]|\d+[.)])\s+")


def parse_terms(text: str | None, limit: int = 3) -> list[Term]:
    """"peeking = stopping a test the first time it looks significant; leakage = ..." -> [Term, ...]."""
    terms: list[Term] = []
    seen: set[str] = set()
    for part in re.split(r"[;\n]", text or ""):
        match = _TERM_SPLIT_RE.match(_BULLET_RE.sub("", part).strip())
        if not match:
            continue
        term, definition = _clean(match.group(1)), _clean(match.group(2))
        if not term or len(definition) < 8 or term.lower() in seen:
            continue
        seen.add(term.lower())
        terms.append(Term(term=term, definition=definition[:240]))
        if len(terms) == limit:
            break
    return terms


def score_from_checks(text: str, words: int) -> int | None:
    """Score from the four checks, computed here instead of trusting a model's own number.

    Each check is worth 2 (yes), 1 (partly) or 0 (no), plus 1 at 40 words and 1 at 80 (a real answer takes some
    saying). Judged off the question caps it at 2. Typical spoken answers land 3-7; 9+ needs all of it."""
    points: dict[str, int] = {}
    for name, pattern in _FLAG_RE.items():
        match = pattern.search(text)
        if not match:
            return None
        points[name] = _POINTS[match.group(1).lower()]
    score = sum(points.values()) + (words >= 40) + (words >= 80)
    if points["on_topic"] == 0:
        score = min(score, OFF_TOPIC_CAP)
    return max(1, min(10, score))


def _correct_flag(text: str) -> str | None:
    match = _CORRECT_RE.search(text)
    return match.group(1).lower() if match else None


def _apply_correctness(score: int | None, correct: str | None) -> int | None:
    if not score:
        return score
    if correct == "no":
        return min(score, WRONG_ANSWER_CAP)
    return score if correct == "yes" else min(score, UNCONFIRMED_CAP)


def parse_review(raw: str, answer: str = "", planned_next: str | None = None) -> Review:
    """Split "ON_TOPIC … CORRECT … TIP … BETTER … TERMS … QUESTION …" into a Review.

    With `planned_next` (drill) there is no QUESTION line: the planned question is the next question.
    If the model ignored the format, the whole reply is the question."""
    text = raw.strip()
    if planned_next:
        head, question = text, planned_next
    else:
        question_match = _QUESTION_RE.search(text)
        if question_match:
            question = _clean(question_match.group(1))
            head = text[: question_match.start()]
        elif _LABEL_RE.search(text):
            head, question = text, ""  # the checks without a question: the provider supplies a safe one
        else:
            return Review(question=_clean(text))
    score = score_from_checks(head, len(answer.split()))
    if score is None:
        score_match = _SCORE_RE.search(head)
        # A bare model number is unreliable (small models say 8 to everything): never trust it above 6.
        score = min(max(int(score_match.group(1)), 1), 6) if score_match else None
    correct = _correct_flag(head)
    tip_match = _TIP_RE.search(head + "\nQUESTION:")
    better_match = _BETTER_RE.search(head + "\nQUESTION:")
    terms_match = _TERMS_RE.search(head + "\nQUESTION:")
    return Review(
        question=question,
        score=_apply_correctness(score, correct),
        tip=(_clean(tip_match.group(1)) if tip_match else None) or None,
        better=(_clean(better_match.group(1)) if better_match else None) or None,
        correct=correct,
        terms=parse_terms(terms_match.group(1)) if terms_match else [],
    )


SUMMARY_SYSTEM = (
    "You are a warm, sharp conversation coach writing the end-of-session feedback for a spoken practice session. "
    "Speak directly to the person (\"you\"). Use their field and their own words; never mention frameworks, "
    "indicators, STAR, technical incidents or troubleshooting unless that is genuinely their field.\n"
    "Be honest: if they mostly said they didn't know or gave vague answers, say so kindly and do NOT invent "
    "strengths; name the one real positive if there is one. If an answer got a fact wrong, say which fact and "
    "give the correct one.\n"
    "Reply in EXACTLY this format:\n"
    "STRENGTH: <2-3 sentences on what they did well, quoting a short phrase they actually said>\n"
    "NEXT STEP: <2-3 sentences: the single most useful change, with a concrete example of how they could say it "
    "better in their own field>\n"
    "LAST CHECKS: <four words, each yes, partly or no, comma-separated, for their FINAL answer: addressed the "
    "question, was specific, explained why, gave a real example. Tell answers apart: use partly for thin ones>\n"
    "LAST CORRECT: <yes, no or unsure: are the facts in their FINAL answer right? \"no\" only if you are confident>\n"
    "LAST TERMS: <1-3 key terms the final question is about, each as: term = one-line plain definition, separated "
    "by semicolons>\n"
    "LAST BETTER: <a model answer to the final question, first person, 1-3 sentences, in their field>"
)


def summary_messages(turns: list[Turn], context: str) -> list[dict[str, str]]:
    transcript = "\n".join(
        f"Coach: {t.question}\nPerson: {t.response or '(no answer)'}"
        + (f"\n(Rated {t.answer_score}/10)" if t.answer_score else "")
        for t in turns
    )
    return [
        {"role": "system", "content": SUMMARY_SYSTEM},
        {
            "role": "user",
            "content": (
                f"About the person: {context.strip() or '(they did not say)'}\n\n"
                f"Session:\n{transcript}\n\n"
                f"{_covers_block(turns[-1] if turns else None)}"
                "Write the STRENGTH and NEXT STEP:"
            ),
        },
    ]


_NEXT_RE = re.compile(r"(?is)\bnext\s*step\s*[:\-]\s*(.+?)(?=\n\s*\**\s*last\s*checks\s*[:\-]|\Z)")
_LAST_CHECKS_RE = re.compile(
    r"(?i)\blast\s*checks\s*[:\-]\s*\**\s*((?:yes|partly|no)\s*,\s*(?:yes|partly|no)\s*,\s*(?:yes|partly|no)\s*,\s*(?:yes|partly|no))"
)
_LAST_CORRECT_RE = re.compile(r"(?i)\blast\s*correct\s*[:\-]\s*\**\s*(yes|no|unsure)\b")
_LAST_TERMS_RE = re.compile(r"(?is)\blast\s*terms\s*[:\-]\s*(.+?)(?=\n\s*\**\s*last\s*better\s*[:\-]|\Z)")
_LAST_BETTER_RE = re.compile(r"(?is)\blast\s*better\s*[:\-]\s*(.+)$")


_STRENGTH_RE = re.compile(r"(?is)\bstrength\s*[:\-]\s*(.+?)(?=\n\s*\**\s*next\s*step\s*[:\-]|\Z)")


def parse_summary(raw: str, last_answer: str = "") -> Summary | None:
    """The end-of-session feedback; score, model answer, fact check and terms are about the final answer."""
    strength, step = _STRENGTH_RE.search(raw), _NEXT_RE.search(raw)
    if not strength or not step:
        return None
    a, b = _clean(strength.group(1)), _clean(step.group(1))
    if not (a and b):
        return None
    checks_m = _LAST_CHECKS_RE.search(raw)
    better_m = _LAST_BETTER_RE.search(raw)
    correct_m = _LAST_CORRECT_RE.search(raw)
    terms_m = _LAST_TERMS_RE.search(raw)
    correct = correct_m.group(1).lower() if correct_m else None
    score = None
    if checks_m:
        answers = [part.strip().lower() for part in checks_m.group(1).split(",")]
        names = ("on_topic", "specific", "reasoned", "example")
        score = score_from_checks(
            "\n".join(f"{n}: {a}" for n, a in zip(names, answers, strict=True)),
            len(last_answer.split()),
        )
    return Summary(
        strength=a,
        step=b,
        score=_apply_correctness(score, correct),
        better=(_clean(better_m.group(1)) if better_m else None) or None,
        correct=correct,
        terms=parse_terms(terms_m.group(1)) if terms_m else [],
    )


_PLAN_Q_RE = re.compile(r"(?i)^[\s*#>\-]*(?:q|question)\s*(\d{1,2})\s*[:.)\-]\s*\**\s*(.+?)\s*\**\s*$")
_PLAN_COVERS_RE = re.compile(r"(?i)^[\s*#>\-]*covers?\s*[:\-]\s*\**\s*(.+?)\s*\**\s*$")


def parse_plan(raw: str, count: int, questions: list[str] | None = None) -> list[PlanItem]:
    """"Q1: … / COVERS: a; b" pairs -> PlanItems. With fixed `questions` only the notes are taken from the model.

    Returns [] when nothing usable came back for a free plan (fewer than two real questions)."""
    asked: list[str] = []
    covers: list[list[str]] = []
    for line in raw.splitlines():
        q = _PLAN_Q_RE.match(line)
        c = _PLAN_COVERS_RE.match(line)
        if q:
            asked.append(_clean(q.group(2)))
            covers.append([])
        elif c and covers:
            covers[-1] = [p.strip(" .*")[:160] for p in c.group(1).split(";") if len(p.strip(" .*")) > 2][:4]
    if questions:
        return [
            PlanItem(question=q, covers=covers[i] if i < len(covers) else [])
            for i, q in enumerate(questions)
        ]
    items = [PlanItem(question=q, covers=c) for q, c in zip(asked, covers, strict=True) if len(q) >= 12]
    return items[:count] if len(items) >= 2 else []
