"""EmpathyOrchestrator: Central coordinator for the UNESCO MGIEP SEEK multi-agent system.

Coordinates:
- AgentRouter: Intent and emotion classification
- AgentStateManager: Isolated session and turn memory
- Domain Agents: EmotionalSupportAgent, LearningPlannerAgent, TutorAgent, AssessmentAgent
- ResponseValidator: Contract and schema enforcement
- Persistence: Seamless reuse of existing LearningStore and collections
- Guaranteed Fallback: Invokes deterministic pedagogical fallback when Gemini is unavailable
"""

from __future__ import annotations

import hashlib
import logging
import os
from contextlib import nullcontext
from copy import deepcopy
from typing import Any, Callable, Dict, List, Optional, Tuple
from uuid import uuid4

from pymongo.errors import PyMongoError

from agents.definitions import (
    AssessmentAgent,
    AssessmentInput,
    AssessmentOutput,
    EmotionalSupportAgent,
    EmotionalSupportInput,
    EmotionalSupportOutput,
    GeneralEmpathyAgent,
    GeneralEmpathyInput,
    GeneralEmpathyOutput,
    LearningPlannerAgent,
    LearningPlannerInput,
    LearningPlannerOutput,
    TutorAgent,
    TutorInput,
    TutorOutput,
)
from agents.definitions.base_agent import AgentExecutionError
from agents.definitions.tutor_agent import _already_contains_acknowledgment
from agents.prompts.general_empathy_prompts import (
    detect_language_signals,
    is_advice_resumed_requested,
    is_no_advice_requested,
)
from agents.router import AgentRouter, StudentIntent
from agents.tools.curriculum_tools import get_content_skills
from agents.state import (
    AgentState,
    AgentStateManager,
    LearningStage,
    UnauthorizedAccessError,
)
from agents.tools import ToolRegistry, get_default_tool_registry
from agents.validator import AgentResponseValidator
from learning.interaction_store import LearningStore
from learning.learning_recommendation_service import recommend_objective_suggestions
from learning.pedagogical_controller import answer_student_question
from learning.progress_service import ProgressService

logger = logging.getLogger(__name__)


class EmpathyOrchestrator:
    """Coordinates execution across specialized domain agents while preserving existing contracts."""

    def __init__(
        self,
        learning_store: Optional[LearningStore] = None,
        progress_service: Optional[ProgressService] = None,
        tool_registry: Optional[ToolRegistry] = None,
        state_manager: Optional[AgentStateManager] = None,
        attach_metadata_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
        fallback_answer_fn: Optional[Callable] = None,
        override_check_fn: Optional[Callable[[], bool]] = None,
        learning_store_getter: Optional[Callable[[], Any]] = None,
        progress_service_getter: Optional[Callable[[], Any]] = None,
        knowledge_base: Optional[Any] = None,
        keyword_skill_map: Optional[Any] = None,
        general_empathy_agent: Optional[GeneralEmpathyAgent] = None,
    ):
        self._learning_store = learning_store or LearningStore()
        self._progress_service = progress_service or ProgressService()
        self.tool_registry = tool_registry or get_default_tool_registry()
        self.state_manager = state_manager or AgentStateManager()
        self.attach_metadata_fn = attach_metadata_fn
        self.fallback_answer_fn = fallback_answer_fn or answer_student_question
        self.override_check_fn = override_check_fn
        self.learning_store_getter = learning_store_getter
        self.progress_service_getter = progress_service_getter
        self.knowledge_base = knowledge_base
        self.keyword_skill_map = keyword_skill_map

        # Initialize domain agents
        self.tutor_agent = TutorAgent(tool_registry=self.tool_registry)
        self.support_agent = EmotionalSupportAgent(tool_registry=self.tool_registry)
        self.general_empathy_agent = general_empathy_agent or GeneralEmpathyAgent(
            tool_registry=self.tool_registry,
            fallback_on_error=True,
        )
        self.planner_agent = LearningPlannerAgent(tool_registry=self.tool_registry)
        self.assessment_agent = AssessmentAgent(tool_registry=self.tool_registry)

        # Ensure agent tools share the same LearningStore and ProgressService instances
        from agents.tools.progress_tools import (
            set_default_learning_store,
            set_default_progress_service,
        )
        set_default_learning_store(lambda: self.learning_store)
        set_default_progress_service(lambda: self.progress_service)

    def _build_objective_suggestions(
        self,
        student_id: str,
        current_skill_id: Optional[str] = None,
        current_objective_id: Optional[str] = None,
    ) -> List[str]:
        """Compute deterministic Next Objective + Another Incomplete Objective suggestions."""
        try:
            return recommend_objective_suggestions(
                student_id=student_id,
                current_skill_id=current_skill_id,
                current_objective_id=current_objective_id,
                learning_store=self.learning_store,
                progress_service=self.progress_service,
            )
        except Exception as err:
            logger.warning("Could not compute objective suggestions: %s", err)
            return []

    @staticmethod
    def _get_canonical_learning_content(skill_id: str, objective_id: str) -> List[Dict[str, Any]]:
        """Return canonical learning_content items for the selected skill and objective."""
        if not skill_id or not objective_id:
            return []
        try:
            skills = get_content_skills()
        except Exception as err:
            logger.warning("Could not load content_skills for learning_content: %s", err)
            return []

        skill_entry = next(
            (s for s in skills if (s.get("skill_id") or s.get("id")) == skill_id),
            None,
        )
        if not isinstance(skill_entry, dict):
            return []

        obj_entry = next(
            (
                o for o in (skill_entry.get("objectives") or [])
                if isinstance(o, dict) and (o.get("objective_id") or o.get("id")) == objective_id
            ),
            None,
        )
        if not isinstance(obj_entry, dict):
            return []

        items = obj_entry.get("learning_content") or []
        result: List[Dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            item_id = item.get("item_id") or item.get("id")
            if not item_id:
                continue
            policy = ProgressService.completion_evidence_policy(
                {**item, "type": item.get("type") or "text"}
            )
            enriched = dict(item)
            enriched.setdefault("item_id", item_id)
            enriched["skill_id"] = skill_id
            enriched["objective_id"] = objective_id
            enriched["progress_item_id"] = item_id
            enriched["progress_item_type"] = item.get("type") or "text"
            enriched["completion_policy"] = policy
            enriched["completion_evidence_version"] = ProgressService.COMPLETION_EVIDENCE_VERSION
            result.append(enriched)
        return result

    @staticmethod
    def _sanitize_client_activity(payload: Dict[str, Any]) -> None:
        """Remove server-only best_answer before returning activity payloads to the client."""
        if not isinstance(payload, dict):
            return
        lc = payload.get("learning_context")
        if isinstance(lc, dict) and isinstance(lc.get("recommended_activity"), dict):
            lc["recommended_activity"] = {
                k: v for k, v in lc["recommended_activity"].items() if k != "best_answer"
            }
        steps = payload.get("steps")
        if isinstance(steps, list):
            for step in steps:
                if isinstance(step, dict) and isinstance(step.get("activity"), dict):
                    step["activity"] = {
                        k: v for k, v in step["activity"].items() if k != "best_answer"
                    }

    @property
    def learning_store(self) -> Any:
        if self.learning_store_getter:
            return self.learning_store_getter()
        return self._learning_store

    @property
    def progress_service(self) -> Any:
        if self.progress_service_getter:
            return self.progress_service_getter()
        return self._progress_service

    def orchestrate_turn(
        self,
        student_id: str,
        authenticated_student_id: str,
        message: str,
        answer_style: str = "short",
        conversation_id: str = "default",
        request_id: Optional[str] = None,
        history: Optional[List[Dict[str, Any]]] = None,
        personal_practice_context: Optional[Dict[str, Any]] = None,
        ui_language: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], int]:
        """Orchestrates an educational or emotional dialogue turn.

        Returns:
            Tuple of (response_payload: Dict[str, Any], status_code: int)
        """
        # 1. Identity assertion
        if not student_id or not authenticated_student_id or student_id.strip() != authenticated_student_id.strip():
            return {
                "error": "Security violation: Authenticated student ID does not match request ID."
            }, 403

        question = (message or "").strip()
        if not question:
            return {"error": "Please enter a question."}, 400

        if answer_style not in {"short", "long"}:
            return {"error": "Invalid answer style."}, 400

        # Check for explicit mock override
        if self.override_check_fn and self.override_check_fn():
            return self._execute_fallback(student_id, question, answer_style)

        # 2. Get or create isolated state (serialized per student & conversation)
        normalized_conversation_id = (conversation_id or "default").strip() or "default"
        trace_id = (request_id or "").strip() if isinstance(request_id, str) and request_id.strip() else uuid4().hex[:12]
        q_preview = question if len(question) <= 80 else f"{question[:80]}..."
        turn_lock = (
            self.state_manager.get_turn_lock(authenticated_student_id, normalized_conversation_id)
            if hasattr(self.state_manager, "get_turn_lock")
            else nullcontext()
        )
        with turn_lock:
            return self._orchestrate_turn_locked(
                student_id=student_id,
                authenticated_student_id=authenticated_student_id,
                question=question,
                answer_style=answer_style,
                normalized_conversation_id=normalized_conversation_id,
                trace_id=trace_id,
                q_preview=q_preview,
                request_id=request_id,
                history=history,
                personal_practice_context=personal_practice_context,
            )

    def _persist_conversation_state(self, state: AgentState) -> None:
        """Persist updated conversation_state (including pending assessments) if supported by the store."""
        if self.learning_store is not None and hasattr(self.learning_store, "update_conversation_state"):
            self.learning_store.update_conversation_state(
                state.student_id,
                state.conversation_id,
                state.to_persisted_conversation_state(),
            )

    def _orchestrate_turn_locked(
        self,
        student_id: str,
        authenticated_student_id: str,
        question: str,
        answer_style: str,
        normalized_conversation_id: str,
        trace_id: str,
        q_preview: str,
        request_id: Optional[str] = None,
        history: Optional[List[Dict[str, Any]]] = None,
        personal_practice_context: Optional[Dict[str, Any]] = None,
        ui_language: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], int]:
        state = self.state_manager.get_or_create_state(
            authenticated_student_id=authenticated_student_id,
            conversation_id=normalized_conversation_id,
            answer_style=answer_style,
        )
        state.current_message = question
        logger.debug(
            "[CHATBOT_TRACE] REQUEST_RECEIVED trace_id=%s conversation_id=%s answer_style=%s stage=%s message=%r",
            trace_id,
            normalized_conversation_id,
            answer_style,
            state.current_learning_stage.value,
            q_preview,
        )

        # Always hydrate conversation-level preferences on cold state (including when frontend
        # sends `history` or when `conversation_id == "default"`), without leaking legacy history.
        if not state.metadata.get("_preferences_hydrated") and self.learning_store is not None:
            self.state_manager.hydrate_conversation_preferences(state, self.learning_store)

        # Always apply the current request's answer_style so switching Short <-> Long
        # takes effect immediately and is never overridden by stale/unrelated history.
        state.answer_style = answer_style

        # Hydrate strictly from this conversation_id in LearningStore first so active
        # skill/objective/stage context is preserved across restarts; fall back to
        # request history only if LearningStore has no saved turns for this conversation.
        if not state.conversation_history and normalized_conversation_id != "default" and self.learning_store is not None:
            try:
                self.state_manager.hydrate_from_learning_store(
                    state,
                    self.learning_store,
                    interaction_limit=20,
                )
            except Exception as hydrate_err:
                logger.warning("Could not hydrate conversation %s: %s", normalized_conversation_id, hydrate_err)

        if history and isinstance(history, list) and not state.conversation_history:
            for item in history:
                if isinstance(item, dict):
                    role = item.get("role") or item.get("sender") or ("user" if item.get("isUser") else "assistant")
                    content = (
                        item.get("content")
                        or item.get("message")
                        or item.get("response")
                        or item.get("text")
                        or ""
                    )
                    if str(content).strip():
                        state.add_turn_to_history(str(role).lower(), str(content).strip())

        # Record user turn into unified conversational history (avoiding duplicate user turns)
        if not state.conversation_history or not (
            state.conversation_history[-1].get("role") == "user"
            and state.conversation_history[-1].get("content") == question
        ):
            state.add_turn_to_history("user", question)

        # Update persisted conversation preferences (no-advice & language)
        if is_no_advice_requested(question):
            state.no_advice_requested = True
        elif is_advice_resumed_requested(question):
            state.no_advice_requested = False

        explicit_lang, detected_lang = detect_language_signals(question)
        state.update_language_preference(
            detected_language=detected_lang,
            explicit_language=explicit_lang,
            ui_language=ui_language,
        )

        # Reset completed stage only if a previous learning objective was formally completed
        if state.current_learning_stage == LearningStage.COMPLETED:
            try:
                state.transition_to(LearningStage.INITIALIZED, reason="New turn started")
            except Exception:
                state.current_learning_stage = LearningStage.INITIALIZED

        if (
            isinstance(personal_practice_context, dict)
            and personal_practice_context.get("phase") == "feedback"
        ):
            return self._execute_personal_practice_feedback(
                student_id=student_id,
                question=question,
                answer_style=answer_style,
                state=state,
                practice_context=personal_practice_context,
                trace_id=trace_id,
            )

        if (
            isinstance(personal_practice_context, dict)
            and personal_practice_context.get("phase") == "reflection_assess"
        ):
            pp_skill_id = str(personal_practice_context.get("skill_id") or state.current_skill_id or "").strip()
            pp_obj_id = str(personal_practice_context.get("objective_id") or state.current_objective_id or "").strip()
            pp_item_id = str(personal_practice_context.get("item_id") or "").strip()
            if pp_skill_id:
                state.current_skill_id = pp_skill_id
            if pp_obj_id:
                state.current_objective_id = pp_obj_id
            if pp_skill_id and pp_obj_id and pp_item_id:
                state.metadata["pending_reflection"] = {
                    "skill_id": pp_skill_id,
                    "objective_id": pp_obj_id,
                    "activity_id": pp_item_id,
                    "prompt": str(
                        personal_practice_context.get("practice_prompt")
                        or personal_practice_context.get("practice_title")
                        or ""
                    ).strip(),
                }

        # 3. Intent Classification
        routing_decision = AgentRouter.classify_intent(question, state=state, trace_id=trace_id)
        intent = routing_decision["intent"]
        detected_emotion = routing_decision["detected_emotion"]
        route_target = routing_decision["route_target"]
        state.detected_intent = intent

        # Branch A: Greeting
        if intent == StudentIntent.GREETING.value:
            logger.debug(
                "[CHATBOT_TRACE] ORCHESTRATOR_DECISION trace_id=%s branch=greeting route_target=%s planner_executed=False support_agent=False tutor_agent=False general_empathy_agent=False reason=greeting_detected",
                trace_id,
                route_target,
            )
            logger.debug("[CHATBOT_TRACE] AGENT_SELECTED trace_id=%s agent=system", trace_id)
            greeting_text = (
                "Hey! 👋 I'm here to help you explore empathy and build your skills. "
                "What would you like to learn about today?"
            )
            # Greeting must not erase active preferences, skill/objective context, or mark learning completed.
            if state.current_learning_stage == LearningStage.COMPLETED:
                state.current_learning_stage = LearningStage.INITIALIZED

            greeting_payload = {
                "educational_response": greeting_text,
                "answer": greeting_text,
                "response": greeting_text,
                "active_agent": "system",
                "role": "system",
                "conversation_id": state.conversation_id,
                "learning_context": {
                    "message": greeting_text,
                    "student_question": question,
                    "detected_emotion": "calm",
                    "status": "greeting",
                    "skill": None,
                    "topic": None,
                    "answer_style": answer_style,
                },
                "steps": [],
                "suggested_questions": [],
            }
            if not state.conversation_history or not (
                state.conversation_history[-1].get("role") == "assistant"
                and state.conversation_history[-1].get("content") == greeting_text
            ):
                state.add_turn_to_history("assistant", greeting_text, extra={"active_agent": "system"})
            logger.debug("[CHATBOT_TRACE] AGENT_COMPLETED trace_id=%s agent=system status=greeting", trace_id)
            logger.debug("[CHATBOT_TRACE] REQUEST_COMPLETED trace_id=%s status_code=200 final_agent=system", trace_id)
            return greeting_payload, 200

        # Branch A.5: Explicit 8 SEEK skills overview query
        if routing_decision.get("is_eight_skills_query"):
            return self._execute_eight_skills_branch(
                student_id=student_id,
                question=question,
                answer_style=answer_style,
                detected_emotion=detected_emotion,
                state=state,
                trace_id=trace_id,
            )

        # Branch B: Pure Emotional Distress / Venting / General Empathy
        if route_target == "emotional_support_agent":
            logger.debug(
                "[CHATBOT_TRACE] ORCHESTRATOR_DECISION trace_id=%s branch=emotional_support route_target=%s planner_executed=False support_agent=fallback_only tutor_agent=False general_empathy_agent=True reason=route_target_emotional_support",
                trace_id,
                route_target,
            )
            empathy_result = self._execute_general_empathy_branch(
                student_id=student_id,
                authenticated_student_id=authenticated_student_id,
                question=question,
                answer_style=answer_style,
                detected_emotion=detected_emotion,
                request_id=request_id,
                state=state,
                trace_id=trace_id,
            )
            if empathy_result is not None:
                return empathy_result
            logger.debug("[CHATBOT_TRACE] REQUEST_COMPLETED trace_id=%s status_code=503 final_agent=none reason=general_empathy_branch_none", trace_id)
            return {"error": "The empathy-support service is currently unavailable."}, 503

        # Branch B.5: Practice Check / Reflection Assessment
        if intent in {StudentIntent.PRACTICE_CHECK.value, StudentIntent.REFLECTION.value}:
            logger.debug(
                "[CHATBOT_TRACE] ORCHESTRATOR_DECISION trace_id=%s branch=assessment intent=%s route_target=%s",
                trace_id,
                intent,
                route_target,
            )
            return self._execute_assessment_branch(
                student_id=student_id,
                authenticated_student_id=authenticated_student_id,
                question=question,
                intent=intent,
                answer_style=answer_style,
                detected_emotion=detected_emotion,
                state=state,
                trace_id=trace_id,
            )

        # Branch C: Curriculum Planning & Tutoring Instruction
        support_intro: Optional[str] = None
        try:
            # 4a. Planning
            planner_out: LearningPlannerOutput = self.planner_agent.execute(
                LearningPlannerInput(
                    student_id=student_id,
                    authenticated_student_id=authenticated_student_id,
                    student_question=question,
                    current_skill_id=state.current_skill_id,
                ),
                state=state,
                trace_id=trace_id,
            )

            planner_status = getattr(planner_out, "status", "learning_path_selected")
            if planner_status == "clarification_needed":
                clarification_text = (
                    (planner_out.metadata or {}).get("clarification_question")
                    or "Could you clarify which SEEK empathy skill or topic you'd like to explore?"
                )
                # Clarification keeps planning state active without marking the learning journey completed.
                clarify_payload = {
                    "educational_response": clarification_text,
                    "answer": clarification_text,
                    "response": clarification_text,
                    "active_agent": "learning_planner_agent",
                    "role": "learning_planner_agent",
                    "conversation_id": state.conversation_id,
                    "learning_context": {
                        "message": clarification_text,
                        "student_question": question,
                        "detected_emotion": planner_out.detected_emotion or detected_emotion,
                        "status": "clarification_needed",
                        "skill": None,
                        "topic": None,
                        "alternative_skill_ids": (planner_out.metadata or {}).get("alternative_skill_ids", []),
                        "answer_style": answer_style,
                    },
                    "steps": [],
                    "suggested_questions": [],
                }
                if not state.conversation_history or not (
                    state.conversation_history[-1].get("role") == "assistant"
                    and state.conversation_history[-1].get("content") == clarification_text
                ):
                    state.add_turn_to_history("assistant", clarification_text, extra={"active_agent": "learning_planner_agent"})
                return clarify_payload, 200

            if (
                planner_status == "no_match"
                or not (planner_out.skill or {}).get("id")
                or not (planner_out.learning_objective or {}).get("id")
            ):
                logger.debug(
                    "[CHATBOT_TRACE] ORCHESTRATOR_DECISION trace_id=%s branch=general_empathy_on_no_match route_target=%s support_then_tutor=%s planner_executed=True planner_status=%s support_agent=skipped tutor_agent=skipped general_empathy_agent=True reason=planner_no_match",
                    trace_id,
                    route_target,
                    route_target == "support_then_tutor",
                    planner_status,
                )
                empathy_result = self._execute_general_empathy_branch(
                    student_id=student_id,
                    authenticated_student_id=authenticated_student_id,
                    question=question,
                    answer_style=answer_style,
                    detected_emotion=planner_out.detected_emotion or detected_emotion,
                    request_id=request_id,
                    state=state,
                    trace_id=trace_id,
                )
                if empathy_result is not None:
                    return empathy_result
                logger.debug("[CHATBOT_TRACE] REQUEST_COMPLETED trace_id=%s status_code=503 final_agent=none reason=general_empathy_branch_none", trace_id)
                return {"error": "The empathy-support service is currently unavailable."}, 503

            logger.debug(
                "[CHATBOT_TRACE] ORCHESTRATOR_DECISION trace_id=%s branch=curriculum_tutoring route_target=%s support_then_tutor=%s planner_executed=True planner_status=%s skill_id=%s objective_id=%s support_agent=%s tutor_agent=True general_empathy_agent=False reason=valid_seek_path",
                trace_id,
                route_target,
                route_target == "support_then_tutor",
                planner_status,
                planner_out.skill["id"],
                planner_out.learning_objective["id"],
                route_target == "support_then_tutor",
            )

            # Pass empathetic opening, history, and language preference directly to TutorAgent
            # so dual-intent (support_then_tutor) does not require a duplicate EmotionalSupportAgent Gemini call.
            needs_empathetic_opening = route_target == "support_then_tutor"
            tutor_history = self._filter_tutor_history(
                state.conversation_history[-10:],
                needs_empathetic_opening=needs_empathetic_opening,
            )

            # 4b. Tutoring
            logger.debug(
                "[CHATBOT_TRACE] AGENT_SELECTED trace_id=%s agent=TutorAgent skill_id=%s objective_id=%s",
                trace_id,
                planner_out.skill["id"],
                planner_out.learning_objective["id"],
            )
            tutor_out: TutorOutput = self.tutor_agent.execute(
                TutorInput(
                    student_id=student_id,
                    authenticated_student_id=authenticated_student_id,
                    student_question=question,
                    skill_id=planner_out.skill["id"],
                    objective_id=planner_out.learning_objective["id"],
                    activity=planner_out.recommended_activity,
                    relevant_chunks=planner_out.relevant_chunks,
                    answer_style=answer_style,
                    support_intro=support_intro,
                    conversation_history=tutor_history,
                    language_preference=state.language_preference,
                    detected_emotion=planner_out.detected_emotion or detected_emotion,
                    needs_empathetic_opening=needs_empathetic_opening,
                ),
                state=state,
            )
            logger.debug(
                "[CHATBOT_TRACE] AGENT_COMPLETED trace_id=%s agent=TutorAgent skill_id=%s objective_id=%s is_fallback=%s",
                trace_id,
                tutor_out.skill_id,
                tutor_out.objective_id,
                tutor_out.is_fallback,
            )

            if planner_out.skill and planner_out.skill.get("id"):
                if state.current_skill_id and state.current_skill_id != planner_out.skill["id"]:
                    state.metadata.pop("recommended_activity", None)
                    state.recommended_next_action = None
                state.current_skill_id = planner_out.skill["id"]
            if planner_out.learning_objective and (
                planner_out.learning_objective.get("id") or planner_out.learning_objective.get("objective_id")
            ):
                state.current_objective_id = (
                    planner_out.learning_objective.get("id")
                    or planner_out.learning_objective.get("objective_id")
                )
            state.interaction_mode = "mixed" if route_target == "support_then_tutor" else "seek_learning"
            state.selected_agent = "tutor_agent"
            state.active_topic = (planner_out.skill or {}).get("title") or state.active_topic

            # 4c. Response formatting and validation
            response_payload = tutor_out.to_dict()
            rec_activity = planner_out.recommended_activity or {}

            planner_meta = planner_out.metadata or {}
            canonical_learning_content = self._get_canonical_learning_content(
                planner_out.skill["id"],
                planner_out.learning_objective["id"],
            )
            learning_objective_payload = (
                {**planner_out.learning_objective, "learning_content": canonical_learning_content}
                if isinstance(planner_out.learning_objective, dict)
                else planner_out.learning_objective
            )
            learning_context = {
                "student_question": question,
                "detected_emotion": planner_out.detected_emotion,
                "detected_terms": list(state.metadata.get("detected_terms", [])),
                "status": "learning_path_selected",
                "skill": planner_out.skill,
                "learning_objective": learning_objective_payload,
                "learning_content": canonical_learning_content,
                "recommended_activity": rec_activity,
                "followup_activity": planner_meta.get("followup_activity"),
                "personal_practice_completed": bool(planner_meta.get("personal_practice_completed")),
                "answer_style": answer_style,
            }

            # Attach progress metadata
            if self.attach_metadata_fn:
                self.attach_metadata_fn(learning_context)
            AgentResponseValidator.attach_progress_metadata(response_payload, learning_context.get("recommended_activity"))

            response_payload["learning_context"] = learning_context
            response_payload["educational_response"] = response_payload.get("answer", "")
            response_payload["response"] = response_payload["educational_response"]
            response_payload["active_agent"] = "tutor_agent"
            response_payload["role"] = "tutor_agent"
            response_payload["conversation_id"] = state.conversation_id
            response_payload["suggested_questions"] = self._build_objective_suggestions(
                student_id=student_id,
                current_skill_id=planner_out.skill["id"],
                current_objective_id=planner_out.learning_objective["id"],
            )

            # 4d. Persist interaction to MongoDB
            try:
                try:
                    interaction_id = self.learning_store.save_interaction(
                        student_id=student_id,
                        learning_context=learning_context,
                        educational_response=response_payload["educational_response"],
                        learning_steps=response_payload.get("steps", []),
                        conversation_id=state.conversation_id,
                        conversation_state=state.to_persisted_conversation_state(),
                    )
                except TypeError:
                    try:
                        interaction_id = self.learning_store.save_interaction(
                            student_id=student_id,
                            learning_context=learning_context,
                            educational_response=response_payload["educational_response"],
                            learning_steps=response_payload.get("steps", []),
                            conversation_id=state.conversation_id,
                        )
                    except TypeError:
                        interaction_id = self.learning_store.save_interaction(
                            student_id=student_id,
                            learning_context=learning_context,
                            educational_response=response_payload["educational_response"],
                            learning_steps=response_payload.get("steps", []),
                        )
                response_payload["interaction_id"] = interaction_id

                # Track pending practice check & reflection for multi-turn assessment evaluation
                prev_pending_pc = deepcopy(state.metadata.get("pending_practice_check"))
                prev_pending_refl = deepcopy(state.metadata.get("pending_reflection"))
                prev_last_completed = deepcopy(state.metadata.get("last_completed_assessment"))
                final_rec_activity = learning_context.get("recommended_activity") or {}
                practice_step = next(
                    (
                        s for s in (response_payload.get("steps") or [])
                        if isinstance(s, dict) and s.get("type") == "practice_check"
                    ),
                    None,
                )
                if practice_step:
                    state.metadata.pop("last_completed_assessment", None)
                    state.metadata["pending_practice_check"] = {
                        "interaction_id": interaction_id,
                        "skill_id": planner_out.skill["id"],
                        "objective_id": planner_out.learning_objective["id"],
                        "activity_id": final_rec_activity.get("progress_item_id") or final_rec_activity.get("id"),
                        "question": practice_step.get("question"),
                        "options": practice_step.get("options"),
                        "correct_answer": practice_step.get("correct_answer"),
                    }

                followup_activity = learning_context.get("followup_activity") or {}
                is_rec_reflective = (
                    str(final_rec_activity.get("type") or "").lower() == "reflection"
                    and str(final_rec_activity.get("category") or "").lower() != "grounding_practice"
                )
                is_followup_reflective = (
                    isinstance(followup_activity, dict)
                    and str(followup_activity.get("type") or "").lower() == "reflection"
                    and str(followup_activity.get("category") or "").lower() != "grounding_practice"
                )
                reflective_target = (
                    final_rec_activity
                    if is_rec_reflective
                    else (followup_activity if is_followup_reflective else None)
                )
                if reflective_target:
                    state.metadata.pop("last_completed_assessment", None)
                    state.metadata["pending_reflection"] = {
                        "interaction_id": interaction_id,
                        "skill_id": planner_out.skill["id"],
                        "objective_id": planner_out.learning_objective["id"],
                        "activity_id": reflective_target.get("progress_item_id") or reflective_target.get("id"),
                        "prompt": reflective_target.get("content") or reflective_target.get("title"),
                    }
                elif not routing_decision.get("is_learning_followup"):
                    state.metadata.pop("pending_reflection", None)

                try:
                    self._persist_conversation_state(state)
                except Exception:
                    for key, prev_val in (
                        ("pending_practice_check", prev_pending_pc),
                        ("pending_reflection", prev_pending_refl),
                        ("last_completed_assessment", prev_last_completed),
                    ):
                        if prev_val is not None:
                            state.metadata[key] = prev_val
                        else:
                            state.metadata.pop(key, None)
                    raise

                # Record learning event if activity present
                progress_item_id = final_rec_activity.get("progress_item_id")
                if progress_item_id and planner_out.skill.get("id"):
                    self.learning_store.record_learning_event(
                        student_id=student_id,
                        skill_id=planner_out.skill["id"],
                        item_id=progress_item_id,
                        objective_id=final_rec_activity.get("progress_objective_id"),
                        source="chatbot",
                        status="introduced",
                    )
            except PyMongoError:
                return {"error": "Could not save the learning interaction."}, 503
            except Exception as store_err:
                logger.error("Could not persist learning interaction: %s", store_err)
                return {"error": "Could not save the learning interaction."}, 503

            assistant_content = str(response_payload.get("educational_response", ""))
            if not state.conversation_history or not (
                state.conversation_history[-1].get("role") == "assistant"
                and state.conversation_history[-1].get("content") == assistant_content
            ):
                state.add_turn_to_history(
                    "assistant",
                    assistant_content,
                    extra={"active_agent": "tutor_agent"},
                )
            logger.debug(
                "[CHATBOT_TRACE] REQUEST_COMPLETED trace_id=%s status_code=200 final_agent=TutorAgent skill_id=%s objective_id=%s",
                trace_id,
                planner_out.skill["id"],
                planner_out.learning_objective["id"],
            )
            self._sanitize_client_activity(response_payload)
            return response_payload, 200

        except Exception as err:
            logger.error("Agent orchestration encountered error, executing fallback: %s", err, exc_info=True)
            logger.debug(
                "[CHATBOT_TRACE] ORCHESTRATOR_DECISION trace_id=%s branch=fallback reason=orchestration_exception error=%s",
                trace_id,
                type(err).__name__,
            )
            logger.debug("[CHATBOT_TRACE] AGENT_SELECTED trace_id=%s agent=PedagogicalFallback", trace_id)
            fallback_payload, fallback_status = self._execute_fallback(
                student_id,
                question,
                answer_style,
                support_intro=support_intro,
                conversation_id=state.conversation_id,
            )
            logger.debug(
                "[CHATBOT_TRACE] REQUEST_COMPLETED trace_id=%s status_code=%s final_agent=PedagogicalFallback",
                trace_id,
                fallback_status,
            )
            return fallback_payload, fallback_status

    @staticmethod
    def _filter_tutor_history(
        history: List[Dict[str, Any]],
        needs_empathetic_opening: bool,
    ) -> List[Dict[str, Any]]:
        """Retain learning context while excluding unrelated emotional-support turns on direct learning queries."""
        if needs_empathetic_opening or not history:
            return list(history or [])
        filtered: List[Dict[str, Any]] = []
        empathy_agents = {"general_empathy_agent", "emotional_support_agent"}
        for idx, turn in enumerate(history):
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or "").lower()
            agent = turn.get("active_agent")
            if role == "assistant" and agent in empathy_agents:
                continue
            if role == "user" and idx + 1 < len(history):
                next_turn = history[idx + 1]
                if (
                    isinstance(next_turn, dict)
                    and str(next_turn.get("role") or "").lower() == "assistant"
                    and next_turn.get("active_agent") in empathy_agents
                ):
                    continue
            filtered.append(turn)
        return filtered

    def _execute_assessment_branch(
        self,
        student_id: str,
        authenticated_student_id: str,
        question: str,
        intent: str,
        answer_style: str,
        detected_emotion: str,
        state: AgentState,
        trace_id: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], int]:
        """Evaluates student practice answers and reflections via AssessmentAgent."""
        is_reflection = intent == StudentIntent.REFLECTION.value
        submission_type = "reflection" if is_reflection else "quick_check"
        cleaned_answer = question.strip()
        for prefix in ("reflection:", "my reflection:", "answer:", "my answer is:", "my answer:"):
            if cleaned_answer.lower().startswith(prefix):
                cleaned_answer = cleaned_answer[len(prefix):].strip()
                break

        answer_fingerprint = hashlib.sha256(
            " ".join(cleaned_answer.casefold().split()).encode("utf-8")
        ).hexdigest()
        metadata = state.metadata or {}
        pending = (
            metadata.get("pending_reflection")
            if is_reflection
            else metadata.get("pending_practice_check")
        )

        if not isinstance(pending, dict) or not pending:
            last_assessment = metadata.get("last_completed_assessment")
            if (
                isinstance(last_assessment, dict)
                and last_assessment.get("submission_type") == submission_type
                and last_assessment.get("answer_fingerprint") == answer_fingerprint
                and isinstance(last_assessment.get("payload"), dict)
            ):
                payload = deepcopy(last_assessment["payload"])
                payload["duplicate_submission"] = True
                state.add_turn_to_history(
                    "assistant",
                    payload.get("educational_response", ""),
                    extra={"active_agent": "assessment_agent"},
                )
                return payload, 200

            has_learning_context = bool(state.current_skill_id or state.current_objective_id)
            status = "assessment_not_pending" if has_learning_context else "assessment_context_missing"
            message = (
                "There isn't an active assessment to submit right now. Continue the current learning activity "
                "to start a new check."
                if has_learning_context
                else "I'd love to check your understanding, but I don't have an active learning objective yet. "
                "Which SEEK skill or question would you like to work on?"
            )
            payload = {
                "educational_response": message,
                "answer": message,
                "response": message,
                "active_agent": "assessment_agent",
                "role": "assessment_agent",
                "conversation_id": state.conversation_id,
                "assessment_submission_type": submission_type,
                "assessment_status": status,
                "learning_context": {
                    "student_question": question,
                    "detected_emotion": detected_emotion or "calm",
                    "status": status,
                    "skill": None,
                    "learning_objective": None,
                    "answer_style": answer_style,
                },
                "steps": [],
                "suggested_questions": [],
            }
            state.add_turn_to_history("assistant", message, extra={"active_agent": "assessment_agent"})
            return payload, 200

        skill_id = pending.get("skill_id")
        objective_id = pending.get("objective_id")
        interaction_id = pending.get("interaction_id")
        item_id = pending.get("activity_id")

        if not skill_id or not objective_id:
            clarify = (
                "I'd love to check your understanding, but I don't have an active learning objective yet. "
                "Which SEEK skill or question would you like to work on?"
            )
            payload = {
                "educational_response": clarify,
                "answer": clarify,
                "response": clarify,
                "active_agent": "assessment_agent",
                "role": "assessment_agent",
                "conversation_id": state.conversation_id,
                "assessment_submission_type": submission_type,
                "assessment_status": "assessment_context_missing",
                "learning_context": {
                    "student_question": question,
                    "detected_emotion": detected_emotion or "calm",
                    "status": "assessment_context_missing",
                    "skill": None,
                    "learning_objective": None,
                    "answer_style": answer_style,
                },
                "steps": [],
                "suggested_questions": [],
            }
            state.add_turn_to_history("assistant", clarify, extra={"active_agent": "assessment_agent"})
            return payload, 200

        enable_agent_completion = (
            os.getenv("ENABLE_AGENT_OBJECTIVE_COMPLETION", "false").lower() in {"true", "1", "yes"}
        )
        commit_progress = bool(
            enable_agent_completion and not is_reflection and interaction_id
        )

        assessment_out = self.assessment_agent.execute(
            AssessmentInput(
                student_id=student_id,
                authenticated_student_id=authenticated_student_id,
                submission_type=submission_type,
                student_answer=cleaned_answer,
                objective_id=objective_id,
                skill_id=skill_id,
                item_id=item_id if is_reflection else None,
                interaction_id=interaction_id,
                commit_progress=commit_progress,
                question=pending.get("prompt") if is_reflection else pending.get("question"),
                expected_answer=None if is_reflection else pending.get("correct_answer"),
                language_preference=state.language_preference,
            ),
            state=state,
        )

        prev_pending_pc = deepcopy(state.metadata.get("pending_practice_check"))
        prev_pending_refl = deepcopy(state.metadata.get("pending_reflection"))
        prev_last_completed = deepcopy(state.metadata.get("last_completed_assessment"))

        if assessment_out.verified and assessment_out.outcome == "correct" and not is_reflection:
            state.metadata.pop("pending_practice_check", None)

        feedback_parts = [assessment_out.feedback]
        if assessment_out.explanation and assessment_out.explanation not in assessment_out.feedback:
            feedback_parts.append(assessment_out.explanation)
        if assessment_out.areas_for_improvement and assessment_out.outcome != "correct":
            feedback_parts.append("Next tip: " + " ".join(assessment_out.areas_for_improvement))
        educational_response = "\n\n".join(p for p in feedback_parts if p).strip()
        assessment_result = assessment_out.to_dict()
        assessment_metadata = dict(assessment_result.get("metadata") or {})
        assessment_metadata["submission_type"] = submission_type
        if is_reflection:
            assessment_metadata.update({
                "skill_id": skill_id,
                "answer_fingerprint": answer_fingerprint,
            })
        assessment_result["metadata"] = assessment_metadata

        learning_context = {
            "student_question": question,
            "detected_emotion": detected_emotion or "calm",
            "status": "assessment_evaluated",
            "skill": {"id": skill_id, "skill_id": skill_id},
            "learning_objective": {"id": objective_id, "objective_id": objective_id},
            "answer_style": answer_style,
            "assessment_outcome": assessment_out.outcome,
        }
        persisted_learning_context = dict(learning_context)
        if is_reflection and assessment_out.verified:
            persisted_learning_context["_assessment_result"] = assessment_result
        payload: Dict[str, Any] = {
            "educational_response": educational_response,
            "answer": educational_response,
            "response": educational_response,
            "active_agent": "assessment_agent",
            "role": "assessment_agent",
            "conversation_id": state.conversation_id,
            "assessment_submission_type": submission_type,
            "assessment_status": "assessment_evaluated",
            "skill_id": skill_id,
            "objective_id": objective_id,
            "assessment": assessment_result,
            "learning_context": learning_context,
            "steps": [],
            "suggested_questions": (
                self._build_objective_suggestions(
                    student_id=student_id,
                    current_skill_id=skill_id,
                    current_objective_id=objective_id,
                )
                if assessment_out.outcome == "correct"
                else ["Explain this concept in simpler words", "Give me another example"]
            ),
        }

        assessment_completed = (
            (not is_reflection and assessment_out.verified and assessment_out.outcome == "correct")
            or (is_reflection and assessment_out.verified)
        )
        if assessment_completed:
            if is_reflection:
                state.metadata.pop("pending_reflection", None)
            state.metadata["last_completed_assessment"] = {
                "submission_type": submission_type,
                "answer_fingerprint": answer_fingerprint,
                "payload": deepcopy(payload),
            }

        def _restore_assessment_pending_state() -> None:
            for key, prev_val in (
                ("pending_practice_check", prev_pending_pc),
                ("pending_reflection", prev_pending_refl),
                ("last_completed_assessment", prev_last_completed),
            ):
                if prev_val is not None:
                    state.metadata[key] = prev_val
                else:
                    state.metadata.pop(key, None)

        if self.learning_store is not None:
            try:
                saved_id = self.learning_store.save_interaction(
                    student_id=student_id,
                    learning_context=persisted_learning_context,
                    educational_response=educational_response,
                    learning_steps=[],
                    conversation_id=state.conversation_id,
                    conversation_state=state.to_persisted_conversation_state(),
                )
                if is_reflection and assessment_out.verified and not saved_id:
                    _restore_assessment_pending_state()
                    logger.error("Verified reflection result was not persisted for student %s", student_id)
                    return {"error": "The reflection assessment could not be saved. Please retry."}, 503
                payload["interaction_id"] = saved_id
                if assessment_completed:
                    state.metadata["last_completed_assessment"]["payload"] = deepcopy(payload)
                    self._persist_conversation_state(state)
            except Exception as err:
                if is_reflection and assessment_out.verified:
                    _restore_assessment_pending_state()
                    logger.error("Could not persist verified reflection assessment: %s", err)
                    return {"error": "The reflection assessment could not be saved. Please retry."}, 503
                logger.warning("Could not persist assessment interaction: %s", err)
        elif is_reflection and assessment_out.verified:
            _restore_assessment_pending_state()
            logger.error("Verified reflection result has no learning store for student %s", student_id)
            return {"error": "The reflection assessment could not be saved. Please retry."}, 503

        state.add_turn_to_history("assistant", educational_response, extra={"active_agent": "assessment_agent"})
        logger.debug(
            "[CHATBOT_TRACE] REQUEST_COMPLETED trace_id=%s status_code=200 final_agent=AssessmentAgent outcome=%s",
            trace_id or "-",
            assessment_out.outcome,
        )
        return payload, 200

    def _execute_personal_practice_feedback(
        self,
        student_id: str,
        question: str,
        answer_style: str,
        state: AgentState,
        practice_context: Dict[str, Any],
        trace_id: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], int]:
        """Generate Gemini feedback for a student's submitted Personal Practice response."""
        raw_skill = practice_context.get("skill") if isinstance(practice_context.get("skill"), dict) else {}
        raw_obj = (
            practice_context.get("learning_objective")
            if isinstance(practice_context.get("learning_objective"), dict)
            else (practice_context.get("learningObjective") if isinstance(practice_context.get("learningObjective"), dict) else {})
        )
        skill_id = str(
            practice_context.get("skill_id")
            or raw_skill.get("skill_id")
            or raw_skill.get("id")
            or state.current_skill_id
            or ""
        ).strip()
        objective_id = str(
            practice_context.get("objective_id")
            or raw_obj.get("objective_id")
            or raw_obj.get("id")
            or state.current_objective_id
            or ""
        ).strip()
        skill_entry = {
            "id": skill_id,
            "title": raw_skill.get("skill_title") or raw_skill.get("title") or "",
        }
        obj_entry = {
            "id": objective_id,
            "objective_id": objective_id,
            "title": raw_obj.get("objective_title") or raw_obj.get("title") or "",
        }
        practice_title = str(practice_context.get("practice_title") or "").strip()
        practice_prompt = str(practice_context.get("practice_prompt") or "").strip()
        student_response = str(practice_context.get("student_response") or question).strip()

        try:
            feedback = self.tutor_agent.generate_personal_practice_feedback(
                student_response=student_response,
                skill=skill_entry,
                learning_objective=obj_entry,
                practice_title=practice_title,
                practice_prompt=practice_prompt,
                answer_style=answer_style,
                language_preference=state.language_preference,
                conversation_history=state.conversation_history[-8:],
            )
        except AgentExecutionError as err:
            logger.error("[CHATBOT_TRACE] PERSONAL_PRACTICE_FEEDBACK_FAILED trace_id=%s err=%s", trace_id or "-", err)
            return {
                "error": "I couldn't connect to Gemini to generate feedback on your response right now. Please try again."
            }, 503

        if skill_id:
            state.current_skill_id = skill_id
        if objective_id:
            state.current_objective_id = objective_id
        state.selected_agent = "tutor_agent"
        state.add_turn_to_history("assistant", feedback, extra={"active_agent": "tutor_agent"})

        learning_context = {
            "student_question": student_response,
            "status": "personal_practice_feedback",
            "skill": skill_entry,
            "learning_objective": obj_entry,
            "answer_style": answer_style,
        }
        interaction_id = None
        if self.learning_store is not None:
            try:
                interaction_id = self.learning_store.save_interaction(
                    student_id=student_id,
                    learning_context=learning_context,
                    educational_response=feedback,
                    learning_steps=[],
                    conversation_id=state.conversation_id,
                    conversation_state=state.to_persisted_conversation_state(),
                )
            except Exception as err:
                logger.warning("Could not persist personal practice feedback interaction: %s", err)
        try:
            self._persist_conversation_state(state)
        except Exception as err:
            logger.warning("Could not persist personal practice feedback state: %s", err)

        return {
            "educational_response": feedback,
            "answer": feedback,
            "response": feedback,
            "active_agent": "tutor_agent",
            "role": "tutor_agent",
            "conversation_id": state.conversation_id,
            "interaction_id": interaction_id,
            "personal_practice_feedback": True,
            "learning_context": learning_context,
            "steps": [],
            "suggested_questions": [],
        }, 200

    def _execute_eight_skills_branch(
        self,
        student_id: str,
        question: str,
        answer_style: str,
        detected_emotion: str,
        state: AgentState,
        trace_id: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], int]:
        """Return the exact approved 8 SEEK skills from the curriculum source."""
        skills = sorted(
            [s for s in get_content_skills() if isinstance(s, dict) and s.get("skill_title")],
            key=lambda s: str(s.get("skill_id") or ""),
        )
        if answer_style == "long":
            skill_lines = []
            for idx, s in enumerate(skills, start=1):
                desc = str(s.get("description") or s.get("summary") or "").strip()
                if desc:
                    skill_lines.append(f"{idx}. {s['skill_title']} — {desc}")
                else:
                    skill_lines.append(f"{idx}. {s['skill_title']}")
            skills_text = (
                "Here are the 8 approved UNESCO SEEK skills in detail:\n\n" + "\n".join(skill_lines)
                if skill_lines
                else "The SEEK curriculum skills are currently unavailable."
            )
        else:
            skill_lines = [f"{idx}. {s['skill_title']}" for idx, s in enumerate(skills, start=1)]
            skills_text = (
                "The 8 approved SEEK skills are:\n" + "\n".join(skill_lines)
                if skill_lines
                else "The SEEK curriculum skills are currently unavailable."
            )
        suggestions = self._build_objective_suggestions(
            student_id=student_id,
            current_skill_id=state.current_skill_id,
            current_objective_id=state.current_objective_id,
        )
        learning_context = {
            "student_question": question,
            "detected_emotion": detected_emotion or "calm",
            "status": "eight_skills_list",
            "skill": None,
            "topic": "SEEK Skills",
            "answer_style": answer_style,
            "message": skills_text,
        }
        payload: Dict[str, Any] = {
            "educational_response": skills_text,
            "answer": skills_text,
            "response": skills_text,
            "active_agent": "tutor_agent",
            "role": "tutor_agent",
            "conversation_id": state.conversation_id,
            "learning_context": learning_context,
            "steps": [],
            "suggested_questions": suggestions,
        }
        try:
            interaction_id = self.learning_store.save_interaction(
                student_id=student_id,
                learning_context=learning_context,
                educational_response=skills_text,
                learning_steps=[],
                conversation_id=state.conversation_id,
                conversation_state=state.to_persisted_conversation_state(),
            )
            payload["interaction_id"] = interaction_id
        except Exception as save_err:
            logger.warning("Could not persist eight skills interaction: %s", save_err)

        if not state.conversation_history or not (
            state.conversation_history[-1].get("role") == "assistant"
            and state.conversation_history[-1].get("content") == skills_text
        ):
            state.add_turn_to_history("assistant", skills_text, extra={"active_agent": "tutor_agent"})

        logger.debug(
            "[CHATBOT_TRACE] REQUEST_COMPLETED trace_id=%s status_code=200 final_agent=tutor_agent branch=eight_skills",
            trace_id or "-",
        )
        return payload, 200

    def _execute_general_empathy_branch(
        self,
        student_id: str,
        authenticated_student_id: str,
        question: str,
        answer_style: str,
        detected_emotion: str,
        request_id: Optional[str],
        state: AgentState,
        trace_id: Optional[str] = None,
    ) -> Optional[Tuple[Dict[str, Any], int]]:
        """Executes the GeneralEmpathyAgent / EmotionalSupportAgent flow and persists the turn."""
        try:
            try:
                if state.current_learning_stage != LearningStage.EMOTIONAL_SUPPORT:
                    state.transition_to(LearningStage.EMOTIONAL_SUPPORT, reason="Emotional support selected")
            except Exception:
                state.current_learning_stage = LearningStage.EMOTIONAL_SUPPORT

            state.interaction_mode = "general"
            support_message = None
            role_name = "general_empathy_agent"
            active_agent = "general_empathy_agent"

            # 1. Execute GeneralEmpathyAgent if available
            if self.general_empathy_agent is not None:
                logger.debug("[CHATBOT_TRACE] AGENT_SELECTED trace_id=%s agent=GeneralEmpathyAgent", trace_id or "-")
                try:
                    prior_history = list(state.conversation_history)
                    if (
                        prior_history
                        and prior_history[-1].get("role") == "user"
                        and str(prior_history[-1].get("content", "")).strip() == question
                    ):
                        prior_history = prior_history[:-1]
                    ge_out: GeneralEmpathyOutput = self.general_empathy_agent.execute(
                        GeneralEmpathyInput(
                            student_id=student_id,
                            authenticated_student_id=authenticated_student_id,
                            current_message=question,
                            conversation_history=prior_history[-20:],
                            request_id=request_id,
                            answer_style=answer_style,
                            preferences={
                                "no_advice_requested": state.no_advice_requested,
                                "language": state.language_preference,
                                "answer_style": answer_style,
                            },
                            fallback_on_error=True,
                        ),
                        state=state,
                    )
                    support_message = ge_out.response
                    role_name = ge_out.role or "general_empathy_agent"
                    logger.debug(
                        "[CHATBOT_TRACE] AGENT_COMPLETED trace_id=%s agent=GeneralEmpathyAgent is_fallback=%s",
                        trace_id or "-",
                        ge_out.is_fallback,
                    )
                except Exception as ge_err:
                    logger.warning(
                        "GeneralEmpathyAgent execution failed, falling back to EmotionalSupportAgent: %s",
                        ge_err,
                    )
                    logger.debug(
                        "[CHATBOT_TRACE] AGENT_FAILED trace_id=%s agent=GeneralEmpathyAgent error=%s fallback=EmotionalSupportAgent",
                        trace_id or "-",
                        type(ge_err).__name__,
                    )

            # 2. Fallback to EmotionalSupportAgent if needed
            if not support_message:
                logger.debug("[CHATBOT_TRACE] AGENT_SELECTED trace_id=%s agent=EmotionalSupportAgent", trace_id or "-")
                support_out: EmotionalSupportOutput = self.support_agent.execute(
                    EmotionalSupportInput(
                        student_id=student_id,
                        authenticated_student_id=authenticated_student_id,
                        current_message=question,
                        conversation_history=state.conversation_history[-20:],
                        emotional_context=state.emotional_context,
                        answer_style=answer_style,
                    ),
                    state=state,
                )
                support_message = support_out.support_message
                role_name = "emotional_support_agent"
                logger.debug(
                    "[CHATBOT_TRACE] AGENT_COMPLETED trace_id=%s agent=EmotionalSupportAgent is_fallback=%s",
                    trace_id or "-",
                    support_out.is_fallback,
                )

            response_dict = {
                "educational_response": support_message,
                "answer": support_message,
                "response": support_message,
                "active_agent": active_agent,
                "role": role_name,
                "conversation_id": state.conversation_id,
                "learning_context": {
                    "student_question": question,
                    "detected_emotion": detected_emotion,
                    "status": "emotional_support",
                    "skill": None,
                    "topic": None,
                    "answer_style": answer_style,
                    "message": support_message,
                },
                "steps": [],
                "suggested_questions": [],
            }
            # Save interaction for conversational continuity (does NOT mutate student_progress)
            try:
                try:
                    interaction_id = self.learning_store.save_interaction(
                        student_id=student_id,
                        learning_context=response_dict["learning_context"],
                        educational_response=support_message,
                        learning_steps=[],
                        conversation_id=state.conversation_id,
                        conversation_state=state.to_persisted_conversation_state(),
                    )
                except TypeError:
                    try:
                        interaction_id = self.learning_store.save_interaction(
                            student_id=student_id,
                            learning_context=response_dict["learning_context"],
                            educational_response=support_message,
                            learning_steps=[],
                            conversation_id=state.conversation_id,
                        )
                    except TypeError:
                        interaction_id = self.learning_store.save_interaction(
                            student_id=student_id,
                            learning_context=response_dict["learning_context"],
                            educational_response=support_message,
                            learning_steps=[],
                        )
                response_dict["interaction_id"] = interaction_id
            except PyMongoError:
                return {"error": "Could not save the learning interaction."}, 503
            except Exception as save_err:
                logger.warning("Could not persist emotional interaction: %s", save_err)

            state.selected_agent = role_name
            if not state.conversation_history or not (
                state.conversation_history[-1].get("role") == "assistant"
                and state.conversation_history[-1].get("content") == support_message
            ):
                state.add_turn_to_history("assistant", support_message, extra={"active_agent": active_agent})
            # Do not transition to LearningStage.COMPLETED after an ordinary emotional support turn;
            # keep current_learning_stage at EMOTIONAL_SUPPORT so multi-turn context is preserved.

            logger.debug(
                "[CHATBOT_TRACE] REQUEST_COMPLETED trace_id=%s status_code=200 final_agent=%s",
                trace_id or "-",
                role_name,
            )
            return response_dict, 200

        except Exception as err:
            logger.error("Emotional support routing error: %s", err, exc_info=True)
            return None

    def _execute_fallback(
        self,
        student_id: str,
        question: str,
        answer_style: str,
        support_intro: Optional[str] = None,
        conversation_id: str = "default",
    ) -> Tuple[Dict[str, Any], int]:
        """Executes the preserved pedagogical fallback engine without failing the request."""
        try:
            progress_docs = self.learning_store.get_all_progress(student_id)
        except PyMongoError:
            progress_docs = None

        kb = self.knowledge_base
        if kb is None:
            try:
                kb = self.tool_registry.get_tool("retrieve_approved_seek_content").__globals__.get("get_knowledge_base", lambda: [])()
            except Exception:
                kb = []

        result = self.fallback_answer_fn(
            question,
            kb,
            self.keyword_skill_map or {},
            answer_style,
            progress_documents=progress_docs,
            progress_structure=self.progress_service.get_structure(),
        )

        learning_context = result.get("learning_context", result)
        if isinstance(learning_context, dict):
            learning_context.setdefault("student_question", question)
            learning_context.setdefault("status", "learning_path_selected")
        result.setdefault("suggested_questions", [])

        if self.attach_metadata_fn:
            self.attach_metadata_fn(learning_context)

        recommended_activity = learning_context.get("recommended_activity") or {}
        AgentResponseValidator.attach_progress_metadata(result, recommended_activity)
        steps = result.get("steps", [])

        educational_response = result.get(
            "educational_response",
            result.get("answer", steps if steps else learning_context.get("message", "")),
        )

        result["active_agent"] = "tutor_agent"
        result["role"] = "tutor_agent"
        result["conversation_id"] = conversation_id
        result["response"] = educational_response if isinstance(educational_response, str) else result.get("answer", "")

        if support_intro and isinstance(support_intro, str):
            intro = support_intro.strip()
            if intro:
                if isinstance(educational_response, str) and not _already_contains_acknowledgment(educational_response, intro):
                    educational_response = f"{intro} {educational_response}" if educational_response else intro
                    result["educational_response"] = educational_response
                    result["answer"] = educational_response
                if steps and isinstance(steps, list) and isinstance(steps[0], dict):
                    step_content = str(steps[0].get("content") or "").strip()
                    if not _already_contains_acknowledgment(step_content, intro):
                        steps[0]["content"] = f"{intro} {step_content}" if step_content else intro

        try:
            try:
                interaction_id = self.learning_store.save_interaction(
                    student_id,
                    learning_context,
                    educational_response,
                    learning_steps=steps,
                    conversation_id=conversation_id,
                )
            except TypeError:
                interaction_id = self.learning_store.save_interaction(
                    student_id,
                    learning_context,
                    educational_response,
                    learning_steps=steps,
                )
            result["interaction_id"] = interaction_id

            progress_item_id = recommended_activity.get("progress_item_id")
            if progress_item_id and learning_context.get("skill"):
                skill_id = learning_context["skill"].get("id") or learning_context["skill"].get("skill_id")
                if skill_id:
                    self.learning_store.record_learning_event(
                        student_id,
                        skill_id,
                        progress_item_id,
                        objective_id=recommended_activity.get("progress_objective_id"),
                        source="chatbot",
                        status="introduced",
                    )
            return result, 200

        except PyMongoError:
            return {"error": "Could not save the learning interaction."}, 503

    def handle_objective_completion(
        self,
        student_id: str,
        authenticated_student_id: str,
        skill_id: str,
        objective_id: str,
        quick_check_answer: Optional[Any] = None,
        interaction_id: Optional[str] = None,
        source: str = "chatbot",
        submission_type: str = "quick_check",
        student_answer: Optional[Any] = None,
        item_id: Optional[str] = None,
        item_type: Optional[str] = None,
        conversation_id: Optional[str] = None,
        commit_progress: bool = True,
    ) -> AssessmentOutput:
        """Handles assessment and objective verification through AssessmentAgent."""
        actual_answer = student_answer if student_answer is not None else quick_check_answer
        state = None
        if conversation_id:
            state = self.state_manager.get_state(authenticated_student_id, conversation_id)
            if state is None and authenticated_student_id and self.learning_store is not None:
                state = self.state_manager.get_or_create_state(
                    authenticated_student_id=authenticated_student_id,
                    conversation_id=conversation_id,
                )
                self.state_manager.hydrate_from_learning_store(state, self.learning_store)

        return self.assessment_agent.execute(
            AssessmentInput(
                student_id=student_id,
                authenticated_student_id=authenticated_student_id,
                submission_type=submission_type,
                student_answer=actual_answer,
                objective_id=objective_id,
                skill_id=skill_id,
                item_id=item_id,
                item_type=item_type,
                interaction_id=interaction_id,
                commit_progress=commit_progress,
            ),
            state=state,
        )

    def complete_objective_http(
        self,
        student_id: Optional[str],
        authenticated_student_id: Optional[str],
        skill_id: Optional[str],
        objective_id: Optional[str],
        body: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], int]:
        """HTTP-compatible entrypoint adapting AssessmentAgent outputs to frontend contract."""
        from agents.completion_adapter import ObjectiveCompletionAdapter

        adapter = ObjectiveCompletionAdapter(
            assessment_agent=self.assessment_agent,
            learning_store=self.learning_store,
            progress_service=self.progress_service,
        )
        return adapter.handle_completion_request(
            student_id=student_id,
            authenticated_student_id=authenticated_student_id,
            skill_id=skill_id,
            objective_id=objective_id,
            body=body,
        )
