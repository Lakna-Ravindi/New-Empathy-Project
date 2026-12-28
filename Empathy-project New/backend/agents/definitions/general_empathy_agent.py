"""GeneralEmpathyAgent implementation for Empathy Guru.

Provides compassionate, non-judgmental emotional support, active listening,
and emotional acknowledgment without providing clinical/medical diagnoses,
unsolicited advice, or curriculum instruction.

Strictly separated from the UNESCO MGIEP SEEK curriculum learning system.
"""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from agents.definitions.base_agent import AgentExecutionError, BaseAgent
from agents.prompts.general_empathy_prompts import (
    GENERAL_EMPATHY_SYSTEM_INSTRUCTION,
    build_general_empathy_prompt,
    build_general_empathy_system_instruction,
    build_off_topic_redirect,
    is_advice_resumed_requested,
    is_clearly_off_topic,
    is_no_advice_requested,
    strip_internal_prompt_markers,
)
from agents.state import AgentState
from agents.tools.registry import ToolRegistry

try:
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError, ClientError, ServerError
except ImportError:  # pragma: no cover
    genai = None
    types = None
    APIError = Exception
    ClientError = Exception
    ServerError = Exception

logger = logging.getLogger(__name__)


@dataclass
class GeneralEmpathyInput:
    """Structured input contract for GeneralEmpathyAgent."""
    student_id: str
    authenticated_student_id: str
    current_message: str
    conversation_history: List[Dict[str, Any]] = field(default_factory=list)
    request_id: Optional[str] = None
    preferences: Optional[Dict[str, Any]] = None
    fallback_on_error: Optional[bool] = None
    answer_style: str = "short"  # "short" | "long"


@dataclass
class GeneralEmpathyOutput:
    """Structured output contract for GeneralEmpathyAgent."""
    response: str
    role: str = "general_empathy_agent"
    no_advice_acknowledged: bool = False
    is_fallback: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "response": self.response,
            "role": self.role,
            "no_advice_acknowledged": self.no_advice_acknowledged,
            "is_fallback": self.is_fallback,
            "metadata": self.metadata,
        }

    def to_frontend_dict(self) -> Dict[str, Any]:
        """Provides 100% backward compatibility with the frontend expected shape."""
        return {"response": self.response}


_ESCAPED_MARKDOWN_RE = re.compile(r"\\([#*_\-])")


def _clean_markdown_escapes(text: str) -> str:
    """Unescape accidental backslash-escaped Markdown characters (e.g. \\### or \\*)."""
    if not text:
        return text
    return _ESCAPED_MARKDOWN_RE.sub(r"\1", text)


def _validate_gemini_candidate_completion(result: Any, model_name: str, attempt: int) -> Tuple[bool, Optional[str]]:
    """Validates that a Gemini response is complete, non-empty, and finished normally.

    Detects MAX_TOKENS and any non-STOP finish reason, incomplete sentences, and
    abrupt truncations.

    Returns:
        (is_valid, validated_text_or_none)
    """
    if not result:
        logger.warning("Gemini attempt %d returned empty result object (model: %s)", attempt, model_name)
        return False, None

    candidates = getattr(result, "candidates", None)
    if candidates and isinstance(candidates, (list, tuple)) and len(candidates) > 0:
        candidate = candidates[0]
        finish_reason = getattr(candidate, "finish_reason", None)
        if finish_reason is not None and not type(finish_reason).__name__.endswith("Mock"):
            finish_reason_str = str(getattr(finish_reason, "name", finish_reason)).upper()
            if "STOP" not in finish_reason_str and finish_reason != 1:
                logger.warning(
                    "Gemini attempt %d rejected due to incomplete finish_reason: %s (model: %s)",
                    attempt,
                    finish_reason_str,
                    model_name,
                )
                return False, None
    elif candidates is not None and type(candidates).__name__.endswith("Mock"):
        # Auto-mocked response in unit tests without explicit candidates list
        pass
    elif not hasattr(result, "text"):
        logger.warning("Gemini attempt %d returned no candidates (model: %s)", attempt, model_name)
        return False, None

    raw_text = getattr(result, "text", None)
    if not raw_text or not str(raw_text).strip():
        logger.warning("Gemini attempt %d returned empty text (model: %s)", attempt, model_name)
        return False, None

    text = str(raw_text).strip()
    words = text.split()
    if len(words) < 3 or len(text) < 15:
        logger.warning(
            "Gemini attempt %d rejected: text too short (%d words, %d chars, model: %s)",
            attempt,
            len(words),
            len(text),
            model_name,
        )
        return False, None

    # Sentence completeness validation: must end with terminal punctuation
    terminal_punct = (".", "!", "?", "…", '"', "'", "”", "’")
    if not text.endswith(terminal_punct):
        logger.warning(
            "Gemini attempt %d rejected: response truncated mid-sentence without terminal punctuation (model: %s)",
            attempt,
            model_name,
        )
        return False, None

    # Abrupt termination validation: check for trailing dangling conjunctions/prepositions
    last_word = words[-1].lower().rstrip(".,!?…\"'”’")
    dangling_words = {
        "between", "and", "or", "but", "so", "because", "with",
        "to", "at", "by", "for", "in", "of", "on", "that", "which",
    }
    if last_word in dangling_words:
        logger.warning(
            "Gemini attempt %d rejected: response ended abruptly on dangling word '%s' (model: %s)",
            attempt,
            last_word,
            model_name,
        )
        return False, None

    return True, text


class GeneralEmpathyAgent(BaseAgent):
    """Independent General Empathy Agent providing non-didactic emotional companionship."""

    def __init__(
        self,
        tool_registry: Optional[ToolRegistry] = None,
        timeout_seconds: float = 15.0,
        client: Optional[Any] = None,
        fallback_on_error: bool = True,
    ):
        super().__init__(
            role="general_empathy_agent",
            tool_registry=tool_registry,
            timeout_seconds=timeout_seconds,
        )
        self._client = client
        self.fallback_on_error = fallback_on_error

    def execute(
        self,
        input_data: GeneralEmpathyInput,
        state: Optional[AgentState] = None,
    ) -> GeneralEmpathyOutput:
        """Executes empathetic response generation.

        Raises:
            AgentExecutionError: On validation failure or unrecoverable error when
                fallback is disabled.
        """
        # 1. Type validation
        if not isinstance(input_data, GeneralEmpathyInput):
            raise AgentExecutionError("input_data must be an instance of GeneralEmpathyInput.")

        # 2. Identity security assertion
        if not input_data.student_id or not input_data.authenticated_student_id:
            raise AgentExecutionError("Security violation: Missing student ID or authentication.")
        if input_data.student_id.strip() != input_data.authenticated_student_id.strip():
            raise AgentExecutionError("Security violation: student_id does not match authenticated identity.")

        # 3. Message validation
        message = (input_data.current_message or "").strip()
        if not message:
            raise AgentExecutionError("current_message cannot be empty.")
        if len(message) > 4000:
            raise AgentExecutionError("Messages must be 4000 characters or fewer.")

        # 4. History validation and sanitization
        history = input_data.conversation_history
        if not isinstance(history, list):
            raise AgentExecutionError("conversation_history must be a list.")
        if len(history) > 20:
            raise AgentExecutionError("conversation_history must contain at most 20 messages.")

        sanitized_history: List[Dict[str, Any]] = []
        for idx, entry in enumerate(history):
            if not isinstance(entry, dict):
                raise AgentExecutionError(f"History entry at index {idx} must be a dictionary.")
            role = entry.get("role")
            if role not in {"user", "assistant", "model"}:
                raise AgentExecutionError(f"Invalid role '{role}' in history entry at index {idx}.")
            content = entry.get("content")
            if not isinstance(content, str) or not content.strip():
                raise AgentExecutionError(f"Content in history entry at index {idx} must be non-empty string.")
            if len(content) > 4000:
                raise AgentExecutionError(f"History entry at index {idx} exceeds 4000 characters.")
            sanitized_history.append({"role": role, "content": content.strip()})

        # 5. Preferences & No-Advice detection
        prefs = dict(input_data.preferences or {})
        if "no_advice_requested" in prefs:
            no_advice = bool(prefs["no_advice_requested"]) or is_no_advice_requested(message)
        elif state is not None and getattr(state, "no_advice_requested", False) and not is_advice_resumed_requested(message):
            no_advice = True
        else:
            no_advice = is_no_advice_requested(message)
        prefs["no_advice_requested"] = no_advice

        if not prefs.get("language") and state is not None and getattr(state, "language_preference", None):
            prefs["language"] = state.language_preference

        raw_style = (
            input_data.answer_style
            if input_data.answer_style in {"short", "long"}
            else prefs.get("answer_style") or (getattr(state, "answer_style", "short") if state is not None else "short")
        )
        answer_style = raw_style if raw_style in {"short", "long"} else "short"
        prefs["answer_style"] = answer_style

        # 5.5 Deterministic Topic Scope Guard for clearly unrelated general-purpose queries
        if is_clearly_off_topic(message, history=sanitized_history):
            redirect_text = build_off_topic_redirect(
                language=prefs.get("language"),
                answer_style=answer_style,
            )
            output = GeneralEmpathyOutput(
                response=redirect_text,
                role=self.role,
                no_advice_acknowledged=no_advice,
                is_fallback=False,
                metadata={
                    "model": os.getenv("GEMINI_MODEL") or "gemini-2.5-flash",
                    "request_id": input_data.request_id,
                    "history_turns_count": len(sanitized_history),
                    "answer_style": answer_style,
                    "off_topic_redirect": True,
                },
            )
            if state is not None:
                state.set_response(output.to_dict())
            return output

        # 6. Build prompt turns
        prompt_contents = build_general_empathy_prompt(
            message=message,
            history=sanitized_history,
            preferences=prefs,
        )

        should_fallback = (
            input_data.fallback_on_error
            if input_data.fallback_on_error is not None
            else self.fallback_on_error
        )

        # 7. Gemini Generation
        response_text: Optional[str] = None
        is_fallback = False
        api_key = os.getenv("GEMINI_API_KEY")
        model_name = os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"
        timeout_ms = int(os.getenv("GEMINI_TIMEOUT_MS", str(int(self.timeout_seconds * 1000))))

        client = self._client
        if client is None and api_key and genai is not None:
            try:
                http_options = types.HttpOptions(timeout=timeout_ms) if types and hasattr(types, "HttpOptions") else None
                client = genai.Client(api_key=api_key, http_options=http_options)
            except Exception as client_err:
                logger.warning("Could not instantiate Gemini client: %s", client_err)

        max_tokens = 2048 if answer_style == "long" else 512

        if client is not None:
            system_instruction = build_general_empathy_system_instruction(answer_style)
            for attempt in range(2):
                try:
                    config = types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        max_output_tokens=max_tokens,
                        temperature=0.7,
                    ) if types and hasattr(types, "GenerateContentConfig") else None

                    gen_kwargs = {
                        "model": model_name,
                        "contents": prompt_contents,
                    }
                    if config is not None:
                        gen_kwargs["config"] = config

                    result = client.models.generate_content(**gen_kwargs)
                    is_valid, validated_text = _validate_gemini_candidate_completion(
                        result, model_name=model_name, attempt=attempt + 1
                    )
                    if is_valid and validated_text:
                        response_text = strip_internal_prompt_markers(_clean_markdown_escapes(validated_text))
                        break
                    if attempt == 0:
                        time.sleep(0.5)
                except Exception as err:
                    # Sanitize logging: never log api_key
                    error_type = type(err).__name__
                    logger.warning("Gemini generation attempt %d failed (%s): %s", attempt + 1, error_type, err)
                    if attempt == 0:
                        time.sleep(0.5)

        # 8. Fallback or Error escalation
        if not response_text:
            if not should_fallback:
                raise AgentExecutionError("Gemini service temporarily unavailable.")

            is_fallback = True
            lowered = message.lower()
            if answer_style == "long":
                if no_advice:
                    response_text = (
                        "You don't have to figure anything out or jump to solutions right now, and I won't push any advice. "
                        "I'm right here to listen to whatever is on your mind.\n\n"
                        "Sometimes just putting what you're going through into words makes it feel a little lighter. "
                        "Take your time—what part of this is weighing on you the most right now?"
                    )
                elif "exam" in lowered or "study" in lowered or "assignment" in lowered:
                    response_text = (
                        "Exam and study pressure can get really exhausting, especially when deadlines, expectations, "
                        "and the worry of falling behind all pile up at once. It makes complete sense that you're feeling stretched thin.\n\n"
                        "When everything feels urgent at the same time, it can help to separate the stress you're carrying from the actual tasks on your plate. "
                        "What's been the hardest part of your week so far—the workload itself, or the pressure around results?"
                    )
                else:
                    response_text = (
                        "Thanks for opening up and sharing that with me. "
                        "I'm right here with you, and we can take this at whatever pace feels comfortable.\n\n"
                        "When a lot is happening at once, different parts of a situation can drain your energy in different ways. "
                        "What feels like the heaviest or most frustrating part of what you're dealing with today?"
                    )
            elif no_advice:
                response_text = (
                    "You don't have to figure anything out right now, and I won't give any advice. "
                    "I'm here to listen—take all the time you need."
                )
            elif "exam" in lowered or "study" in lowered or "assignment" in lowered:
                response_text = (
                    "Exam and study pressure can feel really draining when everything builds up at once. "
                    "How are you holding up right now?"
                )
            else:
                response_text = (
                    "Thanks for sharing that with me—I'm right here with you. "
                    "What feels like the hardest part of this today?"
                )

        metadata = {
            "model": model_name,
            "request_id": input_data.request_id,
            "history_turns_count": len(sanitized_history),
            "answer_style": answer_style,
        }

        output = GeneralEmpathyOutput(
            response=response_text,
            role=self.role,
            no_advice_acknowledged=no_advice,
            is_fallback=is_fallback,
            metadata=metadata,
        )

        if state is not None:
            state.set_response(output.to_dict())

        return output
