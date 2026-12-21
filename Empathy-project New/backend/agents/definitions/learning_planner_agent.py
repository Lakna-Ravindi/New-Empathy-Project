"""LearningPlannerAgent implementation for Empathy Guru.

Reads existing student progress, identifies completed and pending objectives,
selects the next appropriate objective following pedagogical rules, and recommends
the next learning action. Never independently updates progress.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agents.definitions.base_agent import AgentExecutionError, BaseAgent
from agents.tools.curriculum_tools import select_objective_recommendations
from agents.prompts.learning_planner_prompts import (
    LEARNING_PLANNER_SYSTEM_INSTRUCTION,
    build_planner_prompt,
)
from agents.router import (
    is_learning_followup_query,
    is_next_objective_query,
    is_resume_learning_query,
)
from agents.state import (
    ALL_CANONICAL_OBJECTIVE_IDS,
    ALL_CANONICAL_SKILL_IDS,
    AgentState,
    LearningStage,
)
from knowledge.objective_mapper import CANONICAL_OBJECTIVE_IDS
from agents.tools.curriculum_tools import (
    OBJECTIVE_CANONICAL_MAP,
    get_content_skills,
    get_keyword_skill_map,
    get_knowledge_base,
    get_progress_structure,
)
from agents.tools.registry import ToolRegistry
from learning.pedagogical_controller import (
    belongs_to_skill,
    curriculum_skill_id,
    detect_emotion,
    get_terms,
    process_student_question,
)
from learning.semantic_search import semantic_search

logger = logging.getLogger(__name__)


@dataclass
class LearningPlannerInput:
    """Structured input for LearningPlannerAgent."""
    student_id: str
    authenticated_student_id: str
    student_question: str
    current_skill_id: Optional[str] = None
    current_objective_id: Optional[str] = None
    completed_objectives: Optional[List[str]] = None


@dataclass
class LearningPlannerOutput:
    """Structured output for LearningPlannerAgent."""
    skill: Optional[Dict[str, Any]]
    learning_objective: Optional[Dict[str, Any]]
    recommended_activity: Optional[Dict[str, Any]]
    relevant_chunks: List[Dict[str, Any]]
    recommended_next_action: str
    detected_emotion: str
    pending_objectives_count: int
    status: str = "learning_path_selected"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "skill": self.skill,
            "learning_objective": self.learning_objective,
            "recommended_activity": self.recommended_activity,
            "relevant_chunks": self.relevant_chunks,
            "recommended_next_action": self.recommended_next_action,
            "detected_emotion": self.detected_emotion,
            "pending_objectives_count": self.pending_objectives_count,
            "status": self.status,
            "metadata": self.metadata,
        }


class LearningPlannerAgent(BaseAgent):
    """Specialized learning planning and pedagogical sequencing agent."""

    def __init__(
        self,
        tool_registry: Optional[ToolRegistry] = None,
        timeout_seconds: float = 15.0,
    ):
        super().__init__(
            role="learning_planner_agent",
            tool_registry=tool_registry,
            timeout_seconds=timeout_seconds,
        )

    def execute(
        self,
        input_data: LearningPlannerInput,
        state: Optional[AgentState] = None,
        trace_id: Optional[str] = None,
    ) -> LearningPlannerOutput:
        """Executes curriculum planning and objective selection."""
        if not isinstance(input_data, LearningPlannerInput):
            raise AgentExecutionError("input_data must be an instance of LearningPlannerInput.")

        if input_data.student_id != input_data.authenticated_student_id:
            raise AgentExecutionError("Security violation: student_id does not match authenticated identity.")

        question = (input_data.student_question or "").strip()
        if not question:
            raise AgentExecutionError("student_question cannot be empty.")

        q_preview = question if len(question) <= 80 else f"{question[:80]}..."
        logger.debug(
            "[CHATBOT_TRACE] PLANNER_STARTED trace_id=%s current_skill_id=%s question=%r",
            trace_id or "-",
            input_data.current_skill_id,
            q_preview,
        )

        # Update state stage if provided
        if state:
            try:
                state.transition_to(LearningStage.LEARNING_PLANNING, reason="LearningPlannerAgent planning path")
            except Exception:
                state.current_learning_stage = LearningStage.LEARNING_PLANNING

        # 1. Read student progress and pending objectives using controlled tools
        student_progress = self.call_tool(
            "get_student_progress",
            student_id=input_data.student_id,
            authenticated_student_id=input_data.authenticated_student_id,
        )

        pending_objectives = self.call_tool(
            "get_pending_objectives",
            student_id=input_data.student_id,
            authenticated_student_id=input_data.authenticated_student_id,
        )

        active_skill_info = self.call_tool(
            "get_current_skill",
            student_id=input_data.student_id,
            authenticated_student_id=input_data.authenticated_student_id,
        )

        # 2. Inspect student question before selecting a learning objective
        detected_emotion = detect_emotion(question)

        matched_skill_id: Optional[str] = None
        matched_objective_id: Optional[str] = None
        matched_skill_title: Optional[str] = None
        activity: Optional[Dict[str, Any]] = None

        if (
            state is not None
            and (is_learning_followup_query(question, state) or is_resume_learning_query(question))
            and state.current_skill_id in ALL_CANONICAL_SKILL_IDS
            and state.current_objective_id in ALL_CANONICAL_OBJECTIVE_IDS
        ):
            matched_skill_id = state.current_skill_id
            matched_objective_id = state.current_objective_id
            prev_act = (state.metadata or {}).get("recommended_activity")
            if isinstance(prev_act, dict) and (
                prev_act.get("objective_id") == matched_objective_id
                or prev_act.get("objective_id") == OBJECTIVE_CANONICAL_MAP.get(matched_objective_id)
            ):
                activity = prev_act

        if not (matched_skill_id and matched_objective_id) and is_next_objective_query(question):
            anchor_skill = (
                (state.current_skill_id if state and state.current_skill_id in ALL_CANONICAL_SKILL_IDS else None)
                or (input_data.current_skill_id if input_data.current_skill_id in ALL_CANONICAL_SKILL_IDS else None)
                or active_skill_info.get("skill_id")
                or "skill_01"
            )
            anchor_obj = state.current_objective_id if state else input_data.current_objective_id
            pending_in_skill = [o for o in pending_objectives if o.get("skill_id") == anchor_skill]
            if pending_in_skill:
                anchor_idx = next(
                    (i for i, o in enumerate(pending_in_skill) if o.get("objective_id") == anchor_obj),
                    None,
                )
                if anchor_idx is not None and anchor_idx + 1 < len(pending_in_skill):
                    chosen = pending_in_skill[anchor_idx + 1]
                else:
                    chosen = next(
                        (o for o in pending_in_skill if o.get("objective_id") != anchor_obj),
                        pending_in_skill[0],
                    )
                matched_skill_id = chosen.get("skill_id", anchor_skill)
                matched_objective_id = chosen.get("objective_id")
            elif pending_objectives:
                chosen = pending_objectives[0]
                matched_skill_id = chosen.get("skill_id", anchor_skill)
                matched_objective_id = chosen.get("objective_id")

        if not (matched_skill_id and matched_objective_id):
            try:
                kb = get_knowledge_base()
                prog_struct = get_progress_structure()
                decision = process_student_question(
                    question,
                    kb,
                    progress_structure=prog_struct,
                    use_semantic_intent=True,
                )
                if decision and decision.get("status") == "no_match":
                    logger.debug(
                        "[CHATBOT_TRACE] PLANNER_RESULT trace_id=%s status=%s skill_id=%s objective_id=%s next_action=%s",
                        trace_id or "-",
                        "no_match",
                        None,
                        None,
                        "no_match",
                    )
                    return LearningPlannerOutput(
                        skill=None,
                        learning_objective=None,
                        recommended_activity=None,
                        relevant_chunks=[],
                        recommended_next_action="no_match",
                        detected_emotion=detected_emotion,
                        pending_objectives_count=len(pending_objectives),
                        status="no_match",
                        metadata={
                            "overall_completed_percentage": student_progress.get("overall_completed_percentage", 0),
                            "intent_classification": decision.get("intent_classification"),
                        },
                    )
                if decision and decision.get("status") == "clarification_needed":
                    logger.debug(
                        "[CHATBOT_TRACE] PLANNER_RESULT trace_id=%s status=%s skill_id=%s objective_id=%s next_action=%s",
                        trace_id or "-",
                        "clarification_needed",
                        None,
                        None,
                        "clarify_intent",
                    )
                    return LearningPlannerOutput(
                        skill=None,
                        learning_objective=None,
                        recommended_activity=None,
                        relevant_chunks=[],
                        recommended_next_action="clarify_intent",
                        detected_emotion=detected_emotion,
                        pending_objectives_count=len(pending_objectives),
                        status="clarification_needed",
                        metadata={
                            "overall_completed_percentage": student_progress.get("overall_completed_percentage", 0),
                            "clarification_question": decision.get("message"),
                            "alternative_skill_ids": decision.get("alternative_skill_ids", []),
                            "intent_classification": decision.get("intent_classification"),
                        },
                    )
                if decision and decision.get("status") == "learning_path_selected":
                    skill_info = decision.get("skill") or {}
                    obj_info = decision.get("learning_objective") or {}

                    s_id = skill_info.get("skill_id") or skill_info.get("id")
                    o_id = obj_info.get("objective_id") or obj_info.get("id")

                    if s_id and s_id not in ALL_CANONICAL_SKILL_IDS:
                        s_id = skill_info.get("skill_id")
                    if s_id in ALL_CANONICAL_SKILL_IDS:
                        matched_skill_id = s_id
                        matched_skill_title = skill_info.get("title", "")
                    if o_id in ALL_CANONICAL_OBJECTIVE_IDS:
                        matched_objective_id = o_id
                    activity = decision.get("recommended_activity")
            except Exception as proc_err:
                logger.debug("process_student_question in planner encountered an issue: %s", proc_err)

        if not matched_skill_id or not matched_objective_id:
            try:
                kb_chunks = get_knowledge_base()
                evidence = semantic_search(question, kb_chunks, limit=3)
                evidence_skills = [
                    c.get("skill_id") for c in evidence
                    if c.get("skill_id") in ALL_CANONICAL_SKILL_IDS
                ]
                if evidence_skills:
                    cand_skill = evidence_skills[0]
                    cand_obj = next(
                        (
                            c.get("objective_id") for c in evidence
                            if c.get("skill_id") == cand_skill
                            and c.get("objective_id") in ALL_CANONICAL_OBJECTIVE_IDS
                        ),
                        None,
                    )
                    if cand_skill and cand_obj:
                        matched_skill_id = cand_skill
                        matched_objective_id = cand_obj
            except Exception as sem_err:
                logger.debug("Planner semantic evidence check issue: %s", sem_err)

        # 3. Determine target skill and objective
        # If reliable topic match exists, select it for answering the question;
        # otherwise preserve existing progress-based planning behavior.
        if matched_skill_id and matched_objective_id:
            target_skill_id = matched_skill_id
            target_objective_id = matched_objective_id
            target_skill_title = matched_skill_title or ""
        else:
            target_skill_id = (
                (state.current_skill_id if state and state.current_skill_id in ALL_CANONICAL_SKILL_IDS else None)
                or input_data.current_skill_id
                or active_skill_info.get("skill_id", "skill_01")
            )
            target_skill_title = active_skill_info.get("title", "")
            target_objective_id = None
            state_obj = state.current_objective_id if state else input_data.current_objective_id
            if state_obj and state_obj in ALL_CANONICAL_OBJECTIVE_IDS:
                if any(o.get("objective_id") == state_obj and o.get("skill_id") == target_skill_id for o in pending_objectives):
                    target_objective_id = state_obj
            if not target_objective_id and pending_objectives:
                skill_pending = [o for o in pending_objectives if o.get("skill_id") == target_skill_id]
                if skill_pending:
                    target_objective_id = skill_pending[0].get("objective_id")
                else:
                    target_objective_id = pending_objectives[0].get("objective_id")
                    target_skill_id = pending_objectives[0].get("skill_id", target_skill_id)

            if not target_objective_id:
                target_objective_id = "obj_01_01"
                target_skill_id = "skill_01"

        # Ensure target objective belongs canonically to target skill
        if target_skill_id in CANONICAL_OBJECTIVE_IDS:
            valid_objs = set(CANONICAL_OBJECTIVE_IDS[target_skill_id].values())
            if target_objective_id not in valid_objs:
                target_objective_id = next(iter(valid_objs), "obj_01_01")

        target_objective_title = ""
        try:
            for s in get_content_skills():
                if s.get("skill_id") == target_skill_id:
                    if not target_skill_title:
                        target_skill_title = s.get("skill_title", "")
                    for o in s.get("objectives", []):
                        if o.get("objective_id") == target_objective_id:
                            target_objective_title = o.get("objective_title", "")
                            break
                    break
        except Exception:
            pass

        if not target_skill_title:
            target_skill_title = active_skill_info.get("title", "")

        # 4. Retrieve relevant SEEK chunks and approved activity strictly within selected skill & objective
        relevant_chunks = self.call_tool(
            "retrieve_approved_seek_content",
            query=question,
            skill_id=target_skill_id,
            objective_id=target_objective_id,
            limit=5,
        )
        # Validate that all returned chunks belong to target_skill_id
        relevant_chunks = [
            c for c in (relevant_chunks or [])
            if c.get("skill_id") == target_skill_id
        ]

        completed_item_ids = set()
        if isinstance(student_progress, dict):
            for cid in student_progress.get("completed_item_ids") or []:
                if cid:
                    completed_item_ids.add(str(cid))
            for skill_entry in (student_progress.get("skills") or []):
                if isinstance(skill_entry, dict):
                    for cid in skill_entry.get("completed_item_ids") or []:
                        if cid:
                            completed_item_ids.add(str(cid))

        # Ensure activity strictly belongs to target_objective_id (or its canonical mapped parent)
        if isinstance(activity, dict):
            act_obj = activity.get("objective_id")
            allowed_act_objs = {target_objective_id}
            if target_objective_id in OBJECTIVE_CANONICAL_MAP:
                allowed_act_objs.add(OBJECTIVE_CANONICAL_MAP[target_objective_id])
            act_id = str(activity.get("id") or activity.get("progress_item_id") or "")
            if (act_obj and act_obj not in allowed_act_objs) or (act_id and act_id in completed_item_ids):
                activity = None

        followup_activity: Optional[Dict[str, Any]] = None
        personal_practice_completed = False

        if target_skill_id == "skill_04":
            rec_bundle = select_objective_recommendations(
                skill_id=target_skill_id,
                objective_id=target_objective_id,
                query_terms=get_terms(question),
                completed_item_ids=completed_item_ids,
            )
            prev_followup = (state.metadata or {}).get("followup_activity") if state else None
            prev_followup_id = str((prev_followup or {}).get("id") or (prev_followup or {}).get("progress_item_id") or "")
            if isinstance(activity, dict) and str(activity.get("id") or "") not in completed_item_ids:
                if (
                    str(activity.get("type") or "").lower() == "reflection"
                    or str(activity.get("category") or "").lower() == "grounding_practice"
                ):
                    followup_activity = (
                        prev_followup
                        if isinstance(prev_followup, dict)
                        and prev_followup_id
                        and prev_followup_id not in completed_item_ids
                        and prev_followup.get("objective_id") == target_objective_id
                        else rec_bundle.get("followup_activity")
                    )
                    personal_practice_completed = False
                else:
                    followup_activity = None
                    personal_practice_completed = rec_bundle.get("personal_practice_completed", False)
            elif rec_bundle.get("personal_practice") is not None:
                activity = rec_bundle["personal_practice"]
                followup_activity = rec_bundle.get("followup_activity")
                personal_practice_completed = False
            else:
                # Personal Practice is already completed (or absent): skip it and offer follow-up regular activity if uncompleted
                activity = rec_bundle.get("followup_activity")
                followup_activity = None
                personal_practice_completed = bool(rec_bundle.get("personal_practice_completed"))
        elif not activity:
            try:
                activity = self.call_tool(
                    "get_learning_activity",
                    skill_id=target_skill_id,
                    objective_id=target_objective_id,
                    completed_item_ids=sorted(completed_item_ids) if completed_item_ids else None,
                )
            except Exception as err:
                logger.debug("Planner did not locate specific activity: %s", err)
        elif isinstance(activity, dict) and (
            activity.get("scenario") is None
            or activity.get("options") is None
            or activity.get("instructions") is None
        ):
            try:
                enriched = self.call_tool(
                    "get_learning_activity",
                    skill_id=target_skill_id,
                    objective_id=target_objective_id,
                    activity_id=activity.get("id"),
                )
                if isinstance(enriched, dict):
                    activity = {**enriched, **{k: v for k, v in activity.items() if v is not None}}
            except Exception as err:
                logger.debug("Planner could not enrich activity %s: %s", activity.get("id"), err)

        recommended_action = (
            "proceed_to_activity" if activity else "introduce_concept_and_check"
        )

        output = LearningPlannerOutput(
            skill={"id": target_skill_id, "title": target_skill_title},
            learning_objective={
                "id": target_objective_id,
                "objective_id": target_objective_id,
                "title": target_objective_title,
            },
            recommended_activity=activity,
            relevant_chunks=relevant_chunks,
            recommended_next_action=recommended_action,
            detected_emotion=detected_emotion,
            pending_objectives_count=len(pending_objectives),
            metadata={
                "overall_completed_percentage": student_progress.get("overall_completed_percentage", 0),
                "followup_activity": followup_activity,
                "personal_practice_completed": personal_practice_completed,
            },
        )

        if state:
            if state.current_skill_id and state.current_skill_id != target_skill_id:
                state.metadata.pop("recommended_activity", None)
                state.metadata.pop("followup_activity", None)
                state.metadata.pop("personal_practice_completed", None)
                state.recommended_next_action = None
            state.current_skill_id = target_skill_id
            state.current_objective_id = target_objective_id
            state.active_topic = target_skill_title or state.active_topic
            state.recommended_next_action = {"action": recommended_action}
            state.metadata["recommended_activity"] = activity
            if followup_activity is not None:
                state.metadata["followup_activity"] = followup_activity
            else:
                state.metadata.pop("followup_activity", None)
            state.metadata["personal_practice_completed"] = personal_practice_completed
            state.metadata["detected_terms"] = sorted(get_terms(question))

        logger.debug(
            "[CHATBOT_TRACE] PLANNER_RESULT trace_id=%s status=%s skill_id=%s objective_id=%s activity_id=%s chunks=%d next_action=%s",
            trace_id or "-",
            output.status,
            target_skill_id,
            target_objective_id,
            (activity or {}).get("id") if isinstance(activity, dict) else None,
            len(relevant_chunks),
            recommended_action,
        )

        return output
