"""Centralized sanitizer for student-facing curriculum and progress payloads."""

from __future__ import annotations

from typing import Any

SENSITIVE_ANSWER_KEYS = frozenset({
    "answer",
    "correct_answer",
    "correctAnswer",
    "best_answer",
})


def sanitize_student_payload(payload: Any) -> Any:
    """Return a deep copy of *payload* with quiz/activity answer keys removed.

    Does not mutate the input object so server-side grading retains access to
    canonical answer keys.
    """
    if isinstance(payload, dict):
        return {
            key: sanitize_student_payload(value)
            for key, value in payload.items()
            if key not in SENSITIVE_ANSWER_KEYS
        }
    if isinstance(payload, list):
        return [sanitize_student_payload(item) for item in payload]
    return payload
