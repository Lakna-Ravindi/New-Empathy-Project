"""Evaluation and interaction persistence tools.

Guarantees:
- Reuses LearningStore.get_interaction and LearningStore.save_interaction.
- Enforces authenticated student identity checks.
- evaluate_student_response is read-only (verification without mutation).
- save_learning_interaction safely commits interactions and learning events.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

from agents.prompts.assessment_prompts import (
    ASSESSMENT_SYSTEM_INSTRUCTION,
    build_assessment_prompt,
)
from agents.state import (
    ALL_CANONICAL_OBJECTIVE_IDS,
    UnauthorizedAccessError,
)
from agents.tools.curriculum_tools import (
    get_content_skills,
    get_progress_structure,
    retrieve_approved_seek_content,
)
from agents.tools.progress_tools import (
    _assert_identity,
    get_default_learning_store,
    get_default_progress_service,
)
from agents.tools.registry import ToolValidationError
from learning.interaction_store import LearningStore
from learning.progress_service import ProgressService

try:
    from google import genai
    from google.genai import types
except ImportError:  # pragma: no cover
    genai = None
    types = None

logger = logging.getLogger(__name__)

_EVAL_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "how", "i", "if", "in", "is", "it", "its", "me", "my",
    "of", "on", "or", "that", "the", "their", "them", "they", "this", "to",
    "us", "was", "we", "what", "when", "where", "which", "who", "why", "with",
    "you", "your", "true", "false", "yes", "no",
}


def _semantic_tokens(text: str) -> set[str]:
    return {
        tok for tok in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(tok) > 2 and tok not in _EVAL_STOP_WORDS
    }


def _objective_title_for(skill_id: Optional[str], objective_id: str) -> str:
    try:
        for skill in get_content_skills():
            if skill_id and skill.get("skill_id") != skill_id:
                continue
            for obj in skill.get("objectives", []):
                if obj.get("objective_id") == objective_id:
                    return str(obj.get("objective_title") or "")
    except Exception:
        pass
    return ""


def _try_gemini_semantic_evaluation(
    objective_id: str,
    objective_title: str,
    submission_type: str,
    student_answer: Any,
    expected_answer: Any,
    question: Optional[str],
    relevant_chunks: List[Dict[str, Any]],
    language_preference: Optional[str],
) -> Optional[Dict[str, Any]]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or genai is None or types is None:
        return None
    try:
        model_name = os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"
        timeout_ms = int(os.getenv("GEMINI_TIMEOUT_MS", "12000"))
        http_options = (
            types.HttpOptions(timeout=timeout_ms)
            if hasattr(types, "HttpOptions")
            else None
        )
        client = (
            genai.Client(api_key=api_key, http_options=http_options)
            if http_options is not None
            else genai.Client(api_key=api_key)
        )
        prompt_str = build_assessment_prompt(
            objective_id=objective_id,
            objective_title=objective_title,
            submission_type=submission_type,
            student_answer=student_answer,
            expected_answer=expected_answer,
            question=question,
            relevant_chunks=relevant_chunks,
            language_preference=language_preference,
        )
        response = client.models.generate_content(
            model=model_name,
            contents=prompt_str,
            config=types.GenerateContentConfig(
                system_instruction=ASSESSMENT_SYSTEM_INSTRUCTION,
                max_output_tokens=768,
                response_mime_type="application/json",
            ),
        )
        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            return None
        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict) or "outcome" not in parsed:
            return None
        return parsed
    except Exception as err:
        logger.debug("Gemini semantic evaluation unavailable, using deterministic fallback: %s", type(err).__name__)
        return None


def _deterministic_semantic_quick_check(
    student_answer_str: str,
    correct_answer: Any,
    objective_title: str,
    relevant_chunks: List[Dict[str, Any]],
) -> Dict[str, Any]:
    ans_tokens = _semantic_tokens(student_answer_str)
    if not ans_tokens:
        return {
            "outcome": "incorrect",
            "verified": False,
            "score": 0.0,
            "feedback": "Please share a complete answer so I can check your understanding.",
            "explanation": "An empty or unclear response cannot be verified against the learning objective.",
            "strengths": [],
            "areas_for_improvement": ["Provide a clear response connected to the concept."],
            "suggested_next_step": "retry",
            "objective_completion_eligible": False,
        }

    ref_text_parts = [str(correct_answer or ""), objective_title]
    for c in relevant_chunks[:3]:
        if isinstance(c, dict):
            ref_text_parts.append(str(c.get("content") or ""))
    ref_tokens = _semantic_tokens(" ".join(ref_text_parts))
    expected_tokens = _semantic_tokens(str(correct_answer or ""))

    overlap = ans_tokens & ref_tokens
    exp_overlap = ans_tokens & expected_tokens if expected_tokens else set()

    if expected_tokens and len(exp_overlap) / max(len(expected_tokens), 1) >= 0.6:
        return {
            "outcome": "correct",
            "verified": True,
            "score": 95.0,
            "feedback": "Well done! Your answer captures the core SEEK concept accurately in your own words.",
            "explanation": f"Your response aligns with the key idea of {objective_title or 'this objective'}.",
            "strengths": ["Expressed the core concept accurately in your own words."],
            "areas_for_improvement": [],
            "suggested_next_step": "continue_to_next_objective",
            "objective_completion_eligible": True,
        }

    if len(overlap) >= 2:
        return {
            "outcome": "partially_correct",
            "verified": False,
            "score": 60.0,
            "feedback": "You're on the right track! You touched on a relevant idea, though there's a bit more to refine.",
            "explanation": f"Consider how {objective_title or 'this SEEK skill'} applies in full before trying again.",
            "strengths": [f"Connected relevant concepts ({', '.join(sorted(overlap)[:3])})."],
            "areas_for_improvement": ["Expand or refine your answer to address the specific question directly."],
            "suggested_next_step": "retry",
            "objective_completion_eligible": False,
        }

    return {
        "outcome": "incorrect",
        "verified": False,
        "score": 0.0,
        "feedback": "Not quite yet—let's think through this together. Look at the key idea behind the question and try again.",
        "explanation": f"Try connecting your answer to {objective_title or 'the SEEK concept we just explored'}.",
        "strengths": [],
        "areas_for_improvement": ["Revisit the core concept and try expressing it step by step."],
        "suggested_next_step": "retry",
        "objective_completion_eligible": False,
    }


def evaluate_student_response(
    student_id: str,
    authenticated_student_id: str,
    objective_id: str,
    submission_type: str,
    student_answer: Any,
    skill_id: Optional[str] = None,
    interaction_id: Optional[str] = None,
    item_id: Optional[str] = None,
    question: Optional[str] = None,
    expected_answer: Optional[Any] = None,
    relevant_chunks: Optional[List[Dict[str, Any]]] = None,
    language_preference: Optional[str] = None,
    learning_store: Optional[LearningStore] = None,
    progress_service: Optional[ProgressService] = None,
) -> Dict[str, Any]:
    """Tool 6: Evaluates student answers, reflections, or practice checks.

    Reuses LearningStore.get_interaction and server-side practice check verification.
    Read-only: does not modify student progress directly.
    """
    _assert_identity(student_id, authenticated_student_id)

    if not objective_id or not isinstance(objective_id, str):
        raise ToolValidationError("objective_id must be a non-empty string.")

    norm_obj = objective_id.strip()
    if norm_obj not in ALL_CANONICAL_OBJECTIVE_IDS:
        raise ToolValidationError(f"Invalid objective_id '{objective_id}'. Must be a canonical SEEK objective.")

    norm_sub_type = (submission_type or "").strip().lower()
    if norm_sub_type not in {"quick_check", "reflection", "quiz"}:
        raise ToolValidationError(
            f"submission_type '{submission_type}' is invalid. Must be 'quick_check', 'reflection', or 'quiz'."
        )

    store = learning_store or get_default_learning_store()

    # 1. Quick Check Evaluation
    if norm_sub_type == "quick_check":
        if student_answer is None or (isinstance(student_answer, str) and not student_answer.strip()):
            return {
                "verified": False,
                "correct": False,
                "outcome": "incorrect",
                "feedback": "Please enter an answer before submitting.",
                "explanation": "No answer was provided to evaluate.",
                "strengths": [],
                "areas_for_improvement": ["Provide an answer to the practice question."],
                "suggested_next_step": "retry",
                "objective_completion_eligible": False,
                "score": 0.0,
                "objective_id": norm_obj,
                "interaction_id": interaction_id,
                "submission_type": "quick_check",
            }

        practice_check: Optional[Dict[str, Any]] = None
        if interaction_id:
            interaction = store.get_interaction(student_id, interaction_id)
            if not interaction:
                return {
                    "verified": False,
                    "correct": False,
                    "outcome": "incorrect",
                    "feedback": "Original learning interaction was not found.",
                    "explanation": "Could not locate the referenced practice question.",
                    "strengths": [],
                    "areas_for_improvement": ["Start a practice check from the current lesson."],
                    "suggested_next_step": "review_concept",
                    "objective_completion_eligible": False,
                    "score": 0.0,
                    "objective_id": norm_obj,
                    "submission_type": "quick_check",
                }

            learning_context = interaction.get("learning_context") or {}
            selected_skill = interaction.get("selected_skill") or learning_context.get("skill") or {}
            interaction_objective = (
                interaction.get("learning_objective")
                or learning_context.get("learning_objective")
                or {}
            )
            interaction_skill_id = (
                selected_skill.get("id")
                or selected_skill.get("skill_id")
                or selected_skill.get("chapter_id")
            )
            interaction_objective_id = (
                interaction_objective.get("id")
                or interaction_objective.get("objective_id")
            )

            # Validate skill_id against interaction context when available
            if skill_id and interaction_skill_id and str(interaction_skill_id).strip() != skill_id.strip():
                return {
                    "verified": False,
                    "correct": False,
                    "outcome": "incorrect",
                    "feedback": f"Interaction skill '{interaction_skill_id}' does not match requested skill '{skill_id}'.",
                    "explanation": "Skill context mismatch.",
                    "strengths": [],
                    "areas_for_improvement": [],
                    "suggested_next_step": "review_concept",
                    "objective_completion_eligible": False,
                    "score": 0.0,
                    "objective_id": norm_obj,
                    "interaction_id": interaction_id,
                    "submission_type": "quick_check",
                }

            # Validate objective_id against interaction context when available
            if interaction_objective_id and str(interaction_objective_id).strip() != norm_obj:
                return {
                    "verified": False,
                    "correct": False,
                    "outcome": "incorrect",
                    "feedback": f"Interaction objective '{interaction_objective_id}' does not match requested objective '{norm_obj}'.",
                    "explanation": "Objective context mismatch.",
                    "strengths": [],
                    "areas_for_improvement": [],
                    "suggested_next_step": "review_concept",
                    "objective_completion_eligible": False,
                    "score": 0.0,
                    "objective_id": norm_obj,
                    "interaction_id": interaction_id,
                    "submission_type": "quick_check",
                }

            learning_steps = interaction.get("learning_steps") or []
            practice_check = next(
                (s for s in learning_steps if isinstance(s, dict) and s.get("type") == "practice_check"),
                None,
            )
            if not practice_check:
                return {
                    "verified": False,
                    "correct": False,
                    "outcome": "incorrect",
                    "feedback": "No practice check found in the referenced interaction.",
                    "explanation": "The referenced turn did not include a practice check.",
                    "strengths": [],
                    "areas_for_improvement": [],
                    "suggested_next_step": "review_concept",
                    "objective_completion_eligible": False,
                    "score": 0.0,
                    "objective_id": norm_obj,
                    "interaction_id": interaction_id,
                    "submission_type": "quick_check",
                }

        correct_answer = (practice_check or {}).get("correct_answer", expected_answer)
        effective_question = (practice_check or {}).get("question") or question

        # Strict exact match for boolean or exact-string answers (also coerce string true/false/yes/no when expected is bool)
        is_exact_match = False
        if isinstance(correct_answer, bool) and isinstance(student_answer, bool):
            is_exact_match = student_answer is correct_answer
        elif isinstance(correct_answer, bool) and isinstance(student_answer, str):
            norm_bool_str = student_answer.strip().casefold()
            if norm_bool_str in {"true", "yes"}:
                is_exact_match = correct_answer is True
            elif norm_bool_str in {"false", "no"}:
                is_exact_match = correct_answer is False
        elif isinstance(correct_answer, str) and isinstance(student_answer, str):
            is_exact_match = student_answer.strip().casefold() == correct_answer.strip().casefold()

        objective_title = _objective_title_for(skill_id, norm_obj)
        if is_exact_match:
            return {
                "verified": True,
                "correct": True,
                "outcome": "correct",
                "feedback": "Great job! Your answer is correct.",
                "explanation": f"You accurately demonstrated understanding of {objective_title or norm_obj}.",
                "strengths": ["Selected the accurate concept answer."],
                "areas_for_improvement": [],
                "suggested_next_step": "continue_to_next_objective",
                "objective_completion_eligible": True,
                "score": 100.0,
                "objective_id": norm_obj,
                "interaction_id": interaction_id,
                "submission_type": "quick_check",
            }

        # For free-text / differently-worded answers, evaluate semantically against SEEK curriculum
        chunks = list(relevant_chunks or [])
        if not chunks and skill_id:
            try:
                chunks = retrieve_approved_seek_content(
                    query=str(effective_question or student_answer),
                    skill_id=skill_id,
                    objective_id=norm_obj,
                    limit=4,
                )
            except Exception:
                chunks = []

        if isinstance(student_answer, str) and len(student_answer.strip().split()) >= 2:
            gemini_eval = _try_gemini_semantic_evaluation(
                objective_id=norm_obj,
                objective_title=objective_title,
                submission_type="quick_check",
                student_answer=student_answer,
                expected_answer=correct_answer,
                question=effective_question,
                relevant_chunks=chunks,
                language_preference=language_preference,
            )
            if gemini_eval:
                outcome = str(gemini_eval.get("outcome") or "incorrect")
                verified = bool(gemini_eval.get("verified")) and outcome == "correct"
                return {
                    "verified": verified,
                    "correct": verified,
                    "outcome": outcome,
                    "feedback": str(gemini_eval.get("feedback") or ""),
                    "explanation": str(gemini_eval.get("explanation") or ""),
                    "strengths": list(gemini_eval.get("strengths") or []),
                    "areas_for_improvement": list(gemini_eval.get("areas_for_improvement") or []),
                    "suggested_next_step": str(gemini_eval.get("suggested_next_step") or ("continue_to_next_objective" if verified else "retry")),
                    "objective_completion_eligible": bool(gemini_eval.get("objective_completion_eligible", verified)),
                    "score": float(gemini_eval.get("score") if gemini_eval.get("score") is not None else (100.0 if verified else 0.0)),
                    "objective_id": norm_obj,
                    "interaction_id": interaction_id,
                    "submission_type": "quick_check",
                }

            det_eval = _deterministic_semantic_quick_check(
                student_answer_str=student_answer,
                correct_answer=correct_answer,
                objective_title=objective_title,
                relevant_chunks=chunks,
            )
            return {
                **det_eval,
                "correct": det_eval["verified"],
                "objective_id": norm_obj,
                "interaction_id": interaction_id,
                "submission_type": "quick_check",
            }

        return {
            "verified": False,
            "correct": False,
            "outcome": "incorrect",
            "feedback": "That answer is not quite right. Review the guidance and try again.",
            "explanation": f"Revisit the key idea for {objective_title or 'this objective'} and try another answer.",
            "strengths": [],
            "areas_for_improvement": ["Re-read the concept explanation and try again."],
            "suggested_next_step": "retry",
            "objective_completion_eligible": False,
            "score": 0.0,
            "objective_id": norm_obj,
            "interaction_id": interaction_id,
            "submission_type": "quick_check",
        }

    # 2. Reflection Evaluation
    elif norm_sub_type == "reflection":
        text = str(student_answer or "").strip()
        word_count = len(text.split())

        if word_count < 3:
            return {
                "verified": False,
                "correct": False,
                "outcome": "incorrect",
                "feedback": "Please share a more detailed reflection describing your thoughts or feelings.",
                "explanation": "A brief reflection of a few words helps connect the concept to your experience.",
                "strengths": [],
                "areas_for_improvement": ["Share a sentence or two about what you noticed."],
                "suggested_next_step": "retry",
                "objective_id": norm_obj,
                "submission_type": "reflection",
                "can_complete_objective": False,
                "objective_completion_eligible": False,
                "score": 30.0,
            }

        # Substantive reflection passed qualitative activity check,
        # but reflections alone can never verify objective completion.
        return {
            "verified": True,
            "correct": True,
            "outcome": "reflective_acknowledged",
            "feedback": "Thank you for reflecting thoughtfully on this concept. Your personal perspective is valid and appreciated.",
            "explanation": "Reflections help build personal awareness alongside the SEEK learning objective.",
            "strengths": ["Shared an authentic personal reflection."],
            "areas_for_improvement": [],
            "suggested_next_step": "continue_to_practice_check",
            "score": 100.0,
            "objective_id": norm_obj,
            "submission_type": "reflection",
            "can_complete_objective": False,
            "objective_completion_eligible": False,
        }

    # 3. Quiz evaluation
    else:
        score = (
            float(student_answer)
            if isinstance(student_answer, (int, float)) and not isinstance(student_answer, bool)
            else 0.0
        )
        passed = score >= ProgressService.DEFAULT_QUIZ_PASSING_SCORE
        return {
            "verified": passed,
            "correct": passed,
            "outcome": "correct" if passed else "incorrect",
            "feedback": f"Quiz scored {score}%. Passing threshold is {ProgressService.DEFAULT_QUIZ_PASSING_SCORE}%.",
            "explanation": "Quiz evaluation uses the canonical passing threshold.",
            "strengths": ["Completed the quiz."] if passed else [],
            "areas_for_improvement": [] if passed else [f"Aim for at least {ProgressService.DEFAULT_QUIZ_PASSING_SCORE}%."],
            "suggested_next_step": "continue_to_next_objective" if passed else "review_concept",
            "objective_completion_eligible": passed,
            "score": score,
            "objective_id": norm_obj,
            "submission_type": "quiz",
        }


def save_learning_interaction(
    student_id: str,
    authenticated_student_id: str,
    question: str,
    response_payload: Dict[str, Any],
    learning_context: Dict[str, Any],
    learning_steps: Optional[List[Dict[str, Any]]] = None,
    learning_store: Optional[LearningStore] = None,
) -> str:
    """Tool 8: Persists an educational learning interaction and associated events.

    Reuses LearningStore.save_interaction and LearningStore.record_learning_event.
    Strictly asserts authenticated student identity.
    """
    _assert_identity(student_id, authenticated_student_id)

    if not question or not isinstance(question, str):
        raise ToolValidationError("question must be a non-empty string.")
    if not isinstance(response_payload, dict):
        raise ToolValidationError("response_payload must be a dictionary.")
    if not isinstance(learning_context, dict):
        raise ToolValidationError("learning_context must be a dictionary.")

    store = learning_store or get_default_learning_store()

    educational_response = response_payload.get(
        "educational_response",
        response_payload.get("answer", ""),
    )
    steps = learning_steps if learning_steps is not None else response_payload.get("steps")

    interaction_id = store.save_interaction(
        student_id=student_id,
        learning_context=learning_context,
        educational_response=educational_response,
        learning_steps=steps,
    )

    # If activity is recommended, record learning event
    rec_activity = learning_context.get("recommended_activity") or {}
    progress_item_id = rec_activity.get("progress_item_id")
    skill_info = learning_context.get("skill") or {}
    skill_id = skill_info.get("id") or skill_info.get("skill_id")

    if progress_item_id and skill_id:
        try:
            store.record_learning_event(
                student_id=student_id,
                skill_id=skill_id,
                item_id=progress_item_id,
                objective_id=rec_activity.get("progress_objective_id"),
                source="chatbot",
                status="introduced",
            )
        except Exception as err:
            logger.warning("Could not record learning event during interaction save: %s", err)

    return str(interaction_id)
