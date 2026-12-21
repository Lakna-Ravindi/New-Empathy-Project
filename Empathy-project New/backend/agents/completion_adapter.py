"""HTTP adapter for reconciling objective completion from persisted progress.

Preserves:
- Exact HTTP 200 progress document contract.
- Exact HTTP 422 prerequisite failure contract.
- Canonical 400 (invalid input), 401 (unauthenticated), 403 (unauthorized student),
  and 503 (database error) status codes.
- Objective completion is derived only from canonical persisted item and quiz requirements.
"""

from typing import Any, Dict, Optional, Tuple
from pymongo.errors import PyMongoError

from agents.definitions import AssessmentAgent
from agents.tools.curriculum_tools import get_progress_structure
from agents.tools.progress_tools import (
    get_default_learning_store,
    get_default_progress_service,
)
from learning.interaction_store import LearningStore
from learning.progress_service import ProgressService


class ObjectiveCompletionAdapter:
    """Adapts canonical progress state into Flask/REST objective responses."""

    def __init__(
        self,
        assessment_agent: Optional[AssessmentAgent] = None,
        learning_store: Optional[LearningStore] = None,
        progress_service: Optional[ProgressService] = None,
    ):
        self.assessment_agent = assessment_agent
        self.learning_store = learning_store
        self.progress_service = progress_service

    def _get_store(self) -> LearningStore:
        return self.learning_store or get_default_learning_store()

    def _get_service(self) -> ProgressService:
        return self.progress_service or get_default_progress_service()

    def handle_completion_request(
        self,
        student_id: Optional[str],
        authenticated_student_id: Optional[str],
        skill_id: Optional[str],
        objective_id: Optional[str],
        body: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], int]:
        """Translates completion requests into exact HTTP responses expected by frontend.

        Returns:
            Tuple[Dict[str, Any], int]: (response_dict, status_code)
        """
        # 1. Authentication check
        if not authenticated_student_id:
            return {"error": "Missing or invalid authorization token."}, 401

        # 2. Student identity assertion
        if not student_id or str(student_id).strip() != str(authenticated_student_id).strip():
            return {
                "error": "Security violation: Target student_id does not match authenticated identity."
            }, 403

        # 3. Input validation
        body = body or {}
        norm_skill = (skill_id or "").strip()
        norm_obj = (objective_id or "").strip()

        if not norm_skill or not norm_obj:
            return {"error": "A valid skill_id and learning objective are required."}, 400

        service = self._get_service()
        store = self._get_store()
        structure = getattr(service, "structure", None) or get_progress_structure()

        chapter = next(
            (c for c in structure.get("chapters", []) if c.get("chapter_id") == norm_skill),
            None,
        )
        objective_def = next(
            (o for o in (chapter or {}).get("objectives", []) if o.get("objective_id") == norm_obj),
            None,
        )

        if not chapter or not objective_def:
            return {"error": "A valid skill_id and learning objective are required."}, 400

        # 4. Storage operations guarded against PyMongoError
        try:
            current = store.get_progress(student_id, norm_skill)
        except PyMongoError:
            return {"error": "Could not update student progress."}, 503
        except Exception as err:
            if "PyMongoError" in type(err).__name__:
                return {"error": "Could not update student progress."}, 503
            return {"error": "Could not update student progress."}, 503

        # Idempotency check: If objective is already marked complete, preserve existing progress
        if norm_obj in current.get("completed_objective_ids", []):
            return current, 200

        comp_state = ProgressService.completion_state(
            objective_def,
            current.get("completed_item_ids", []),
            current.get("quiz_scores", {}),
        )
        if comp_state["completed"]:
            completed_objective_ids = set(current.get("completed_objective_ids", []))
            completed_objective_ids.add(norm_obj)
            next_objective = next(
                (
                    {
                        "id": objective.get("objective_id"),
                        "title": objective.get("title", ""),
                        "content": objective.get("content", ""),
                    }
                    for objective in chapter.get("objectives", [])
                    if objective.get("objective_id")
                    and objective.get("objective_id") not in completed_objective_ids
                ),
                None,
            )
            objective_record = {
                "id": norm_obj,
                "title": objective_def.get("title", ""),
                "content": objective_def.get("content", ""),
            }
            try:
                store.complete_objective(
                    student_id,
                    norm_skill,
                    objective_record,
                    next_objective,
                )
                return store.get_progress(student_id, norm_skill), 200
            except PyMongoError:
                return {"error": "Could not update student progress."}, 503

        missing_conditions = [
            condition
            for condition, complete in (
                ("activity", comp_state["activity_completed"]),
                ("quiz", comp_state["quiz_passed"]),
            )
            if not complete
        ]
        if body.get("submission_type") == "reflection":
            completion_error = "Objective cannot be marked complete from reflection text alone."
        elif "activity" in missing_conditions:
            completion_error = "Complete the objective's required activities before completing this objective."
        else:
            completion_error = "Pass the required quiz before completing this objective."

        failure_payload = {
            "error": completion_error,
            "completed": False,
            "objective_id": norm_obj,
            "required_item_ids": comp_state["required_item_ids"],
            "completed_item_ids": sorted(
                set(current.get("completed_item_ids", []))
                & set(comp_state["required_item_ids"])
            ),
            "missing_item_ids": comp_state["missing_required_item_ids"],
            "missing_completion_conditions": missing_conditions,
        }
        return failure_payload, 422
