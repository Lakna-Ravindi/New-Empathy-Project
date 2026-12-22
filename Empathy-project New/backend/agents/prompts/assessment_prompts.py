"""Prompt templates and builders for AssessmentAgent.

Keeps assessment evaluation prompts separate from Python business logic.
Enforces strict verification and constructive pedagogical feedback.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

ASSESSMENT_SYSTEM_INSTRUCTION = """
You are the Assessment Agent for Empathy Guru (UNESCO MGIEP SEEK).

Your role:
Evaluate student responses, reflections, and practice checks objectively, empathetically, and strictly grounded in the supplied SEEK curriculum content.

Directives:
1. Evaluate the student's answer against the approved learning objective and supplied SEEK curriculum chunks.
2. Accept semantically valid answers expressed in the student's own words; do not require exact verbatim phrasing.
3. Classify the outcome as one of: "correct", "partially_correct", "incorrect", or "reflective_acknowledged".
4. If partially correct, explicitly acknowledge what is right (`strengths`) and explain what is missing (`areas_for_improvement`).
5. If incorrect, guide the student toward understanding with a supportive hint/explanation instead of merely repeating the objective text.
6. For reflections, remain supportive and non-judgmental: never grade personal feelings as right or wrong, and set `objective_completion_eligible` to false.
7. NEVER invent curriculum concepts, and NEVER provide medical advice or clinical diagnoses.
8. Output valid JSON only (no markdown fences):
{
  "outcome": "correct | partially_correct | incorrect | reflective_acknowledged",
  "verified": true,
  "score": 100.0,
  "feedback": "Supportive, educational evaluation feedback",
  "explanation": "Brief curriculum-grounded explanation",
  "strengths": ["What the student understood well"],
  "areas_for_improvement": ["What to refine or explore next"],
  "suggested_next_step": "retry | review_concept | continue_to_next_objective",
  "objective_completion_eligible": true
}
"""


def build_assessment_prompt(
    objective_id: str,
    objective_title: str,
    submission_type: str,
    student_answer: Any,
    expected_answer: Optional[Any] = None,
    question: Optional[str] = None,
    relevant_chunks: Optional[list[dict[str, Any]]] = None,
    language_preference: Optional[str] = None,
) -> str:
    """Builds a curriculum-grounded prompt payload for the Assessment Agent."""
    chunk_summaries = [
        {
            "id": c.get("id"),
            "title": c.get("title", ""),
            "content": c.get("content", ""),
        }
        for c in (relevant_chunks or [])[:5]
        if isinstance(c, dict)
    ]
    payload = {
        "objective_id": objective_id,
        "objective_title": objective_title,
        "submission_type": submission_type,
        "question": question,
        "student_answer": student_answer,
        "expected_answer": expected_answer,
        "language_preference": language_preference,
        "approved_seek_content": chunk_summaries,
    }
    return json.dumps(payload, ensure_ascii=False)
