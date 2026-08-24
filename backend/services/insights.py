from __future__ import annotations

import re


ACTION_PATTERN = re.compile(
    r"\b(will|need to|needs to|should|must|follow up|next step|action item|assigned|"
    r"responsible|deadline|due|by (monday|tuesday|wednesday|thursday|friday|"
    r"saturday|sunday|tomorrow|next week|\d{1,2}))\b",
    re.IGNORECASE,
)
DECISION_PATTERN = re.compile(
    r"\b(agreed|decided|approved|confirmed|will proceed|chosen|signed off)\b",
    re.IGNORECASE,
)
RISK_PATTERN = re.compile(
    r"\b(risk|blocker|blocked|issue|concern|dependency|delay|problem|challenge)\b",
    re.IGNORECASE,
)


def _sentences(transcript: str) -> list[str]:
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", transcript)
        if sentence.strip()
    ]


def _matching_sentences(sentences: list[str], pattern: re.Pattern[str], limit: int = 6) -> list[str]:
    """Return verbatim evidence from the meeting; never fabricate an insight."""
    matches: list[str] = []
    for sentence in sentences:
        if pattern.search(sentence) and sentence not in matches:
            matches.append(sentence)
        if len(matches) == limit:
            break
    return matches


def extract_actionable_insights(transcript: str) -> dict[str, list[str]]:
    """Find explicitly stated meeting follow-ups, decisions, and risks.

    This lightweight extractive layer complements BART and is deliberately
    conservative: every item is a sentence from the original transcript.
    """
    sentences = _sentences(transcript)
    return {
        "action_items": _matching_sentences(sentences, ACTION_PATTERN),
        "decisions": _matching_sentences(sentences, DECISION_PATTERN),
        "risks_and_blockers": _matching_sentences(sentences, RISK_PATTERN),
    }
