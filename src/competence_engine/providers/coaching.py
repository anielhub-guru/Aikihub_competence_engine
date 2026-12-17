"""Shared prompts and parsing for the spoken conversation coach.

The coach must LISTEN: every question is built from what the person just said and what they told us about
themselves, and every turn carries one short tip for giving a better answer.
"""

import re

from competence_engine.schemas.framework import CompetencyPack, Indicator
from competence_engine.schemas.interview import Turn

OPENING_SYSTEM = (
    "You are a warm, sharp conversation coach running a spoken practice session. The person has told you "
    "who they are and what they are preparing for. Write the FIRST question of the session.\n"
    "Rules:\n"
    "1. Tailor it to their field and goal, using their own words (their subject, exam, role).\n"
    "2. Ask them to explain or walk through something concrete from their world, out loud.\n"
    "3. One question, at most two short sentences, natural spoken English.\n"
    "4. Output only the question."
)

FOLLOWUP_SYSTEM = (
    "You are a warm, sharp conversation coach running a spoken practice session. You listen closely to the "
    "person and help them give better answers.\n"
    "Reply in EXACTLY this format, eight lines:\n"
    "ON_TOPIC: <yes or no: did their LAST answer actually address the question asked?>\n"
    "SPECIFIC: <yes or no: concrete details, names, numbers or steps, not generalities?>\n"
    "REASONED: <yes or no: did they explain WHY, the logic behind it?>\n"
    "EXAMPLE: <yes or no: did they give a real example or evidence?>\n"
    "TIP: <one short sentence of specific advice that would make their last answer stronger>\n"
    "BETTER: <a model answer to the question they were just asked, in the first person, 1-3 sentences, in "
    "their own field, showing what a strong answer sounds like>\n"
    "QUESTION: <one natural spoken follow-up question>\n"
    "Rules:\n"
    "1. The QUESTION must build on a specific detail in their LAST answer, in their own subject and words.\n"
    "2. Never repeat or rephrase a question already asked. Never fall back to generic wording.\n"
    "3. Gently steer toward the missing area named below, but express it in terms of THEIR field, "
    "not as a generic workplace or IT scenario.\n"
    "4. The TIP is about how they answered (structure, concrete example, reasoning, result, clarity), "
    "and refers to what they actually said.\n"
    "5. Keep the QUESTION under 30 words, as if speaking. No preamble, no indicator names or IDs.\n"
    "6. Be a strict judge for the four yes/no lines: answer \"yes\" only when it is clearly true. Most spoken "
    "answers are not specific, not reasoned and have no example. If they said they don't know, couldn't think "
    "of anything, or dodged the question, all four are \"no\", the TIP says how to handle not knowing (say what "
    "they do know, reason it out loud, or name the first step), and BETTER shows exactly that."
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


def followup_messages(
    turns: list[Turn], target: Indicator, context: str
) -> list[dict[str, str]]:
    transcript = "\n".join(
        f"Coach: {t.question}\nPerson: {t.response or '(no answer)'}" for t in turns
    )
    asked = "\n".join(f"- {t.question}" for t in turns)
    about = context.strip() or "(they did not say)"
    return [
        {"role": "system", "content": FOLLOWUP_SYSTEM},
        {
            "role": "user",
            "content": (
                f"About the person: {about}\n\n"
                f"Conversation so far:\n{transcript}\n\n"
                f"Questions already asked (do not repeat):\n{asked}\n\n"
                f"Missing area to steer toward: {target.description}\n\n"
                "Now write the four checks, TIP, BETTER and QUESTION:"
            ),
        },
    ]


_FLAG_RE = {
    name: re.compile(rf"(?i)\b{name}\s*[:\-]\s*\**\s*(yes|no)\b")
    for name in ("on_topic", "specific", "reasoned", "example")
}
_SCORE_RE = re.compile(r"(?i)\bscore\s*[:\-]\s*\**\s*(\d{1,2})")
_QUESTION_RE = re.compile(r"(?is)\bquestion\s*[:\-]\s*(.+)$")
_TIP_RE = re.compile(r"(?is)\btip\s*[:\-]\s*(.+?)(?=\n\s*\**\s*(?:better|question)\s*[:\-]|\Z)")
_BETTER_RE = re.compile(r"(?is)\bbetter\s*[:\-]\s*(.+?)(?=\n\s*\**\s*question\s*[:\-]|\Z)")


def _clean(text: str) -> str:
    return text.strip().strip("*").strip().strip('"“”').strip()


def score_from_checks(text: str, words: int) -> int | None:
    """Score from the four yes/no checks, computed here instead of trusting a model's own number.

    Off-topic = 1. Otherwise 2 for answering, +2 each for specifics, reasoning and an example, +1 at 40 words and
    +1 at 80 (a real answer takes some saying). Typical spoken answers land 2-6; 8+ needs all of it."""
    flags = {}
    for name, pattern in _FLAG_RE.items():
        match = pattern.search(text)
        if not match:
            return None
        flags[name] = match.group(1).lower() == "yes"
    if not flags["on_topic"]:
        return 1
    return min(
        10,
        2 + 2 * flags["specific"] + 2 * flags["reasoned"] + 2 * flags["example"] + (words >= 40) + (words >= 80),
    )


def parse_reply(raw: str, answer: str = "") -> tuple[int | None, str | None, str | None, str]:
    """Split "SCORE … TIP … BETTER … QUESTION …" into (score, tip, better answer, question).

    If the model ignored the format, the whole reply is the question."""
    text = raw.strip()
    question_match = _QUESTION_RE.search(text)
    if not question_match:
        return None, None, None, _clean(text)
    question = _clean(question_match.group(1))
    head = text[: question_match.start()]
    score = score_from_checks(head, len(answer.split()))
    if score is None:
        score_match = _SCORE_RE.search(head)
        # A bare model number is unreliable (small models say 8 to everything): never trust it above 6.
        score = min(max(int(score_match.group(1)), 1), 6) if score_match else None
    tip_match = _TIP_RE.search(head + "\nQUESTION:")
    tip = _clean(tip_match.group(1)) if tip_match else None
    better_match = _BETTER_RE.search(head + "\nQUESTION:")
    better = _clean(better_match.group(1)) if better_match else None
    return score, (tip or None), (better or None), question


def parse_tip_and_question(raw: str) -> tuple[str | None, str]:
    _, tip, _, question = parse_reply(raw)
    return tip, question


SUMMARY_SYSTEM = (
    "You are a warm, sharp conversation coach writing the end-of-session feedback for a spoken practice session. "
    "Speak directly to the person (\"you\"). Use their field and their own words; never mention frameworks, "
    "indicators, STAR, technical incidents or troubleshooting unless that is genuinely their field.\n"
    "Be honest: if they mostly said they didn't know or gave vague answers, say so kindly and do NOT invent "
    "strengths; name the one real positive if there is one.\n"
    "Reply in EXACTLY this format:\n"
    "STRENGTH: <2-3 sentences on what they did well, quoting a short phrase they actually said>\n"
    "NEXT STEP: <2-3 sentences: the single most useful change, with a concrete example of how they could say it "
    "better in their own field>\n"
    "LAST CHECKS: <four words, yes or no, comma-separated, for their FINAL answer: addressed the question, "
    "was specific, explained why, gave an example. Be strict: most answers are no, no, no, no>\n"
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
                f"Session:\n{transcript}\n\nWrite the STRENGTH and NEXT STEP:"
            ),
        },
    ]


_NEXT_RE = re.compile(r"(?is)\bnext\s*step\s*[:\-]\s*(.+?)(?=\n\s*\**\s*last\s*checks\s*[:\-]|\Z)")
_LAST_CHECKS_RE = re.compile(r"(?i)\blast\s*checks\s*[:\-]\s*\**\s*((?:yes|no)\s*,\s*(?:yes|no)\s*,\s*(?:yes|no)\s*,\s*(?:yes|no))")
_LAST_BETTER_RE = re.compile(r"(?is)\blast\s*better\s*[:\-]\s*(.+)$")


_STRENGTH_RE = re.compile(r"(?is)\bstrength\s*[:\-]\s*(.+?)(?=\n\s*\**\s*next\s*step\s*[:\-]|\Z)")


def parse_summary(raw: str, last_answer: str = "") -> tuple[str, str, int | None, str | None] | None:
    """(strength, next step, rating of the final answer, model answer to the final question)."""
    strength, step = _STRENGTH_RE.search(raw), _NEXT_RE.search(raw)
    if not strength or not step:
        return None
    a, b = _clean(strength.group(1)), _clean(step.group(1))
    if not (a and b):
        return None
    checks_m = _LAST_CHECKS_RE.search(raw)
    better_m = _LAST_BETTER_RE.search(raw)
    score = None
    if checks_m:
        yes_no = [part.strip().lower() == "yes" for part in checks_m.group(1).split(",")]
        names = ("on_topic", "specific", "reasoned", "example")
        score = score_from_checks(
            "\n".join(f"{n}: {'yes' if v else 'no'}" for n, v in zip(names, yes_no, strict=True)),
            len(last_answer.split()),
        )
    return a, b, score, (_clean(better_m.group(1)) if better_m else None) or None
