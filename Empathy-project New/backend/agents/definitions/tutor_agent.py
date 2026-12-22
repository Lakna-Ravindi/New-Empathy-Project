"""TutorAgent implementation for Empathy Guru.

Answers questions using approved SEEK Knowledge Base content, connects concepts
to everyday student-life examples, and enforces the single-step (direct_answer) contract.
Never invents curriculum content.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agents.definitions.base_agent import AgentExecutionError, BaseAgent
from agents.prompts.tutor_prompts import (
    PERSONAL_PRACTICE_FEEDBACK_INSTRUCTION,
    TUTOR_SYSTEM_INSTRUCTION,
    build_personal_practice_feedback_prompt,
    build_tutor_prompt,
)
from agents.state import AgentState, LearningStage, StateValidationError
from agents.tools.registry import ToolRegistry
from learning.gemini_responder import (
    _deduplicate_content,
    _fallback_response,
    _parse_response,
    _valid_activity_metadata,
)

try:
    from google import genai
    from google.genai import types
    from google.genai.errors import ClientError, ServerError
except ImportError:  # pragma: no cover
    genai = None
    types = None
    ClientError = Exception
    ServerError = Exception

logger = logging.getLogger(__name__)


@dataclass
class TutorInput:
    """Structured input for TutorAgent."""
    student_id: str
    authenticated_student_id: str
    student_question: str
    skill_id: str
    objective_id: str
    activity: Optional[Dict[str, Any]] = None
    relevant_chunks: Optional[List[Dict[str, Any]]] = None
    answer_style: str = "short"  # "short" | "long"
    support_intro: Optional[str] = None
    conversation_history: Optional[List[Dict[str, Any]]] = None
    language_preference: Optional[str] = None
    detected_emotion: Optional[str] = None
    needs_empathetic_opening: bool = False


@dataclass
class TutorOutput:
    """Structured output for TutorAgent adhering to the single-step (direct_answer) contract."""
    answer: str
    suggested_questions: List[str]
    steps: List[Dict[str, Any]]
    skill_id: str
    objective_id: str
    is_fallback: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "suggested_questions": self.suggested_questions,
            "steps": self.steps,
            "skill_id": self.skill_id,
            "objective_id": self.objective_id,
            "is_fallback": self.is_fallback,
            "metadata": self.metadata,
        }


def _already_contains_acknowledgment(target_text: str, intro: str) -> bool:
    """Checks whether the target text already incorporates the empathetic acknowledgment."""
    if not target_text or not intro:
        return False
    clean_target = " ".join(re.sub(r"[^\w\s]", " ", target_text.lower()).split())
    clean_intro = " ".join(re.sub(r"[^\w\s]", " ", intro.lower()).split())
    if clean_intro in clean_target:
        return True
    intro_words = [w for w in clean_intro.split() if len(w) > 3]
    if not intro_words:
        return False
    first_target_sentence = clean_target.split(".")[0] if "." in target_text else clean_target[:180]
    overlap = sum(1 for w in intro_words if w in first_target_sentence)
    return (overlap / len(intro_words)) >= 0.6


class TutorAgent(BaseAgent):
    """Specialized instructional agent synthesizing approved SEEK content."""

    def __init__(
        self,
        tool_registry: Optional[ToolRegistry] = None,
        timeout_seconds: float = 15.0,
    ):
        super().__init__(
            role="tutor_agent",
            tool_registry=tool_registry,
            timeout_seconds=timeout_seconds,
        )

    def execute(
        self,
        input_data: TutorInput,
        state: Optional[AgentState] = None,
    ) -> TutorOutput:
        """Executes grounded tutorial generation."""
        if not isinstance(input_data, TutorInput):
            raise AgentExecutionError("input_data must be an instance of TutorInput.")

        if input_data.student_id != input_data.authenticated_student_id:
            raise AgentExecutionError("Security violation: student_id does not match authenticated identity.")

        if not input_data.student_question.strip():
            raise AgentExecutionError("student_question cannot be empty.")

        # Update state stage if provided
        if state:
            try:
                state.transition_to(LearningStage.TUTORING, reason="TutorAgent generating instruction")
            except Exception:
                state.current_learning_stage = LearningStage.TUTORING

        # 1. Fetch relevant SEEK chunks through controlled tool if not provided
        relevant_chunks = input_data.relevant_chunks
        if not relevant_chunks:
            try:
                relevant_chunks = self.call_tool(
                    "retrieve_approved_seek_content",
                    query=input_data.student_question,
                    skill_id=input_data.skill_id,
                    objective_id=input_data.objective_id,
                    limit=5,
                )
            except Exception as err:
                logger.warning("Controlled content retrieval failed: %s", err)
                relevant_chunks = []

        # 2. Fetch approved activity through controlled tool if not provided
        activity = input_data.activity
        if not activity:
            try:
                activity = self.call_tool(
                    "get_learning_activity",
                    skill_id=input_data.skill_id,
                    objective_id=input_data.objective_id,
                )
            except Exception as err:
                logger.debug("No specific activity retrieved via tool: %s", err)
                activity = None

        # Build learning context required for Gemini responder
        learning_context = {
            "student_question": input_data.student_question,
            "status": "learning_path_selected",
            "skill": {"id": input_data.skill_id},
            "learning_objective": {"id": input_data.objective_id, "objective_id": input_data.objective_id},
            "recommended_activity": activity,
            "question_relevant_content": relevant_chunks,
        }

        # 3. Call Gemini API using existing integration or fallback
        api_key = os.getenv("GEMINI_API_KEY")
        parsed_payload: Optional[Dict[str, Any]] = None
        is_fallback = False

        effective_history = input_data.conversation_history
        if effective_history is None and state is not None:
            effective_history = state.conversation_history[-10:]
        effective_language = input_data.language_preference
        if effective_language is None and state is not None:
            effective_language = getattr(state, "language_preference", None)

        if api_key and genai is not None:
            model_name = os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"
            prompt_str = build_tutor_prompt(
                student_question=input_data.student_question,
                selected_skill=learning_context["skill"],
                selected_objective=learning_context["learning_objective"],
                selected_activity=activity,
                relevant_chunks=relevant_chunks,
                answer_style=input_data.answer_style,
                support_intro=input_data.support_intro,
                conversation_history=effective_history,
                language_preference=effective_language,
                detected_emotion=input_data.detected_emotion,
                needs_empathetic_opening=input_data.needs_empathetic_opening,
            )

            timeout_ms = int(os.getenv("GEMINI_TIMEOUT_MS", str(int(self.timeout_seconds * 1000))))
            http_options = (
                types.HttpOptions(timeout=timeout_ms)
                if types is not None and hasattr(types, "HttpOptions")
                else None
            )
            try:
                client = (
                    genai.Client(api_key=api_key, http_options=http_options)
                    if http_options is not None
                    else genai.Client(api_key=api_key)
                )
            except Exception as err:
                logger.warning("Gemini client initialization failed: %s", type(err).__name__)
                client = None
            max_tokens = 4096 if input_data.answer_style == "long" else 1024
            for attempt in range(2 if client is not None else 0):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt_str,
                        config=types.GenerateContentConfig(
                            system_instruction=TUTOR_SYSTEM_INSTRUCTION,
                            max_output_tokens=max_tokens,
                            response_mime_type="application/json",
                        ),
                    )
                    if response and response.text:
                        parsed_payload = _parse_response(
                            response.text,
                            selected_activity=activity,
                            allow_empty_suggestions=True,
                        )
                        break
                except Exception as err:
                    logger.warning("Gemini generation attempt %d failed: %s", attempt + 1, type(err).__name__)
                    if attempt == 0:
                        time.sleep(0.5)

        # 4. If Gemini failed or was unavailable, use deterministic fallback engine
        if not parsed_payload:
            logger.info("Using deterministic educational fallback response.")
            parsed_payload = _fallback_response(learning_context, input_data.answer_style)
            is_fallback = True

        # Preserve emotional support introduction for dual-intent routes without duplication
        effective_intro = input_data.support_intro
        if is_fallback and input_data.needs_empathetic_opening and not effective_intro:
            effective_intro = "It's completely natural to feel overwhelmed right now, and we can take this one step at a time."

        if effective_intro and isinstance(effective_intro, str):
            intro = effective_intro.strip()
            if intro:
                current_answer = str(parsed_payload.get("answer") or "").strip()
                if not _already_contains_acknowledgment(current_answer, intro):
                    parsed_payload["answer"] = f"{intro} {current_answer}" if current_answer else intro

                steps = parsed_payload.get("steps") or []
                if steps and isinstance(steps, list) and isinstance(steps[0], dict):
                    step_content = str(steps[0].get("content") or "").strip()
                    if not _already_contains_acknowledgment(step_content, intro):
                        steps[0]["content"] = f"{intro} {step_content}" if step_content else intro

        output = TutorOutput(
            answer=parsed_payload["answer"],
            suggested_questions=parsed_payload.get("suggested_questions", []),
            steps=parsed_payload.get("steps", []),
            skill_id=input_data.skill_id,
            objective_id=input_data.objective_id,
            is_fallback=is_fallback,
            metadata={
                "activity_included": activity is not None,
                "chunks_count": len(relevant_chunks),
            },
        )

        if state:
            state.set_response(output.to_dict())

        return output

    def _call_gemini_json(
        self,
        *,
        system_instruction: str,
        prompt_str: str,
        max_output_tokens: int = 2048,
    ) -> Dict[str, Any]:
        """Calls Gemini with JSON output and retries transient errors."""
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or genai is None:
            raise AgentExecutionError("Gemini service is not configured.")

        model_name = os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"
        timeout_ms = max(25000, int(os.getenv("GEMINI_TIMEOUT_MS", str(int(self.timeout_seconds * 1000)))))
        http_options = (
            types.HttpOptions(timeout=timeout_ms)
            if types is not None and hasattr(types, "HttpOptions")
            else None
        )
        try:
            client = (
                genai.Client(api_key=api_key, http_options=http_options)
                if http_options is not None
                else genai.Client(api_key=api_key)
            )
        except Exception as err:
            raise AgentExecutionError(f"Could not initialize Gemini client: {type(err).__name__}") from err

        last_error: Optional[Exception] = None
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt_str,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        max_output_tokens=max_output_tokens,
                        response_mime_type="application/json",
                    ),
                )
                raw_text = (getattr(response, "text", None) or "").strip()
                if not raw_text:
                    raise ValueError("Gemini returned an empty response.")
                cleaned = re.sub(r"^```(?:json)?\s*", "", raw_text, flags=re.IGNORECASE)
                cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
                parsed = json.loads(cleaned)
                if not isinstance(parsed, dict):
                    raise ValueError("Gemini response must be a JSON object.")
                return parsed
            except Exception as err:
                last_error = err
                logger.warning(
                    "Gemini personal practice feedback attempt %d failed (%s): %s",
                    attempt + 1,
                    type(err).__name__,
                    err,
                )
                if attempt < 2:
                    time.sleep(attempt + 1)

        raise AgentExecutionError("Gemini service temporarily unavailable.") from last_error

    def generate_personal_practice_feedback(
        self,
        *,
        student_response: str,
        skill: Dict[str, Any],
        learning_objective: Dict[str, Any],
        practice_title: str = "",
        practice_prompt: str = "",
        answer_style: str = "short",
        language_preference: Optional[str] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Generates Gemini feedback on a student's submitted Personal Practice response."""
        if not (student_response or "").strip():
            raise AgentExecutionError("student_response cannot be empty.")
        prompt_str = build_personal_practice_feedback_prompt(
            student_response=student_response,
            skill=skill,
            learning_objective=learning_objective,
            practice_title=practice_title,
            practice_prompt=practice_prompt,
            answer_style=answer_style,
            language_preference=language_preference,
            conversation_history=conversation_history,
        )
        parsed = self._call_gemini_json(
            system_instruction=PERSONAL_PRACTICE_FEEDBACK_INSTRUCTION,
            prompt_str=prompt_str,
            max_output_tokens=2048 if answer_style == "short" else 4096,
        )
        answer = str(parsed.get("answer") or parsed.get("response") or "").strip()
        if not answer:
            raise AgentExecutionError("Gemini did not return personal practice feedback.")
        return answer
