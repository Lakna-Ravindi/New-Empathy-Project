"""Curriculum tools for retrieving approved UNESCO MGIEP SEEK content and activities.

Guarantees:
- Reuses existing semantic_search and knowledge base artifacts.
- Only retrieves approved UNESCO SEEK content.
- Prevents LLM/agent hallucination of non-canonical skills, objectives, or activities.
- Read-only: does not modify any student progress.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from agents.state import (
    ALL_CANONICAL_OBJECTIVE_IDS,
    ALL_CANONICAL_SKILL_IDS,
)
from agents.tools.registry import ToolValidationError
from learning.semantic_search import semantic_search

logger = logging.getLogger(__name__)

# Canonical mapping for supplementary curriculum objectives to their authored parent objectives
OBJECTIVE_CANONICAL_MAP: Dict[str, str] = {
    "obj_01_05": "obj_01_01",  # Sensations vocabulary -> Body literacy
    "obj_01_06": "obj_01_02",  # Recognize out of resilience zone -> Resilient zone
    "obj_02_05": "obj_02_01",  # Ethical mindfulness scenarios -> Ethical mindfulness
    "obj_03_05": "obj_03_01",  # Emotional awareness importance -> Emotional awareness
    "obj_03_06": "obj_03_02",  # Afflictive & beneficial states -> Nature of thoughts
    "obj_04_05": "obj_04_01",  # Self compassion importance -> Self compassion
    "obj_04_06": "obj_04_02",  # Practice self compassion -> Thinking traps & self compassion
    "obj_04_07": "obj_04_01",  # Cultivate compassion steps -> Self compassion
    "obj_05_05": "obj_05_01",  # Practice tools to cultivate impartiality -> Common humanity
    "obj_06_05": "obj_06_02",  # Thinking traps to forgiveness -> Forgiveness strategies
    "obj_06_06": "obj_06_03",  # Strategies to cultivate gratitude -> Gratitude
    "obj_07_05": "obj_07_01",  # Significance of empathic concern -> Empathy
    "obj_07_06": "obj_07_02",  # Empathic distress strategies -> Types of empathy
}

# Base output path
_BASE_OUTPUT_DIR = Path(__file__).resolve().parents[3] / "output"

_CACHED_KNOWLEDGE_BASE: Optional[List[Dict[str, Any]]] = None
_CACHED_CONTENT_SKILLS: Optional[List[Dict[str, Any]]] = None
_CACHED_PROGRESS_STRUCTURE: Optional[Dict[str, Any]] = None


def get_knowledge_base() -> List[Dict[str, Any]]:
    """Loads and caches the authoritative UNESCO SEEK knowledge base."""
    global _CACHED_KNOWLEDGE_BASE
    if _CACHED_KNOWLEDGE_BASE is None:
        kb_path = _BASE_OUTPUT_DIR / "knowledge_base.json"
        if not kb_path.exists():
            raise FileNotFoundError(f"Authoritative knowledge base not found at: {kb_path}")
        with kb_path.open("r", encoding="utf-8") as file:
            _CACHED_KNOWLEDGE_BASE = json.load(file)
    return _CACHED_KNOWLEDGE_BASE


def get_content_skills() -> List[Dict[str, Any]]:
    """Loads and caches the approved SEEK content skills."""
    global _CACHED_CONTENT_SKILLS
    if _CACHED_CONTENT_SKILLS is None:
        skills_path = _BASE_OUTPUT_DIR / "content_skills.json"
        if not skills_path.exists():
            raise FileNotFoundError(f"Content skills file not found at: {skills_path}")
        with skills_path.open("r", encoding="utf-8") as file:
            _CACHED_CONTENT_SKILLS = json.load(file)
    return _CACHED_CONTENT_SKILLS


def get_progress_structure() -> Dict[str, Any]:
    """Loads and caches the canonical progress structure tree."""
    global _CACHED_PROGRESS_STRUCTURE
    if _CACHED_PROGRESS_STRUCTURE is None:
        try:
            from learning.progress_service import ProgressService
            _CACHED_PROGRESS_STRUCTURE = ProgressService().get_structure()
        except Exception:
            prog_path = _BASE_OUTPUT_DIR / "progress_structure.json"
            if not prog_path.exists():
                raise FileNotFoundError(f"Progress structure file not found at: {prog_path}")
            with prog_path.open("r", encoding="utf-8") as file:
                _CACHED_PROGRESS_STRUCTURE = json.load(file)
    return _CACHED_PROGRESS_STRUCTURE


_CACHED_KEYWORD_SKILL_MAP: Optional[List[Dict[str, Any]]] = None


def get_keyword_skill_map() -> List[Dict[str, Any]]:
    """Loads and caches the keyword-to-skill mapping."""
    global _CACHED_KEYWORD_SKILL_MAP
    if _CACHED_KEYWORD_SKILL_MAP is None:
        map_path = _BASE_OUTPUT_DIR / "keyword_skill_map.json"
        if not map_path.exists():
            return []
        with map_path.open("r", encoding="utf-8") as file:
            _CACHED_KEYWORD_SKILL_MAP = json.load(file)
    return _CACHED_KEYWORD_SKILL_MAP


def _bridge_skipped_list_continuations(
    approved_chunks: List[Dict[str, Any]],
    kb: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge a skipped adjacent continuation fragment when both surrounding siblings are selected.

    Only bridges a single skipped node (section_order + 1) that:
    - shares the exact same skill_id, objective_id, and parent_id as both surrounding chunks,
    - is an approved content/activity/practice/reflection/example node, and
    - is a short continuation/list-item fragment (<= 200 chars).
    Preserves chunk count (<= limit) and avoids pulling in unrelated neighboring nodes.
    """
    if len(approved_chunks) < 2 or not kb:
        return approved_chunks

    kb_by_id: Dict[str, Dict[str, Any]] = {}
    kb_by_order: Dict[int, Dict[str, Any]] = {}
    for node in kb:
        if not isinstance(node, dict):
            continue
        nid = node.get("id")
        if nid:
            kb_by_id[nid] = node
        order = node.get("section_order")
        if isinstance(order, int):
            kb_by_order[order] = node

    selected_ids = {c.get("id") for c in approved_chunks if c.get("id")}
    selected_orders: Dict[int, Dict[str, Any]] = {}
    for chunk in approved_chunks:
        node = kb_by_id.get(chunk.get("id") or "")
        if node and isinstance(node.get("section_order"), int):
            selected_orders[node["section_order"]] = chunk

    for order_a, chunk_a in selected_orders.items():
        chunk_b = selected_orders.get(order_a + 2)
        if not chunk_b:
            continue
        node_a = kb_by_id.get(chunk_a.get("id") or "")
        node_b = kb_by_id.get(chunk_b.get("id") or "")
        mid = kb_by_order.get(order_a + 1)
        if not node_a or not node_b or not mid:
            continue
        if mid.get("id") in selected_ids:
            continue
        if mid.get("validation_status", "approved") != "approved":
            continue
        if mid.get("type") not in {"content", "activity", "practice", "reflection", "example"}:
            continue
        if (
            mid.get("skill_id") != chunk_a.get("skill_id")
            or mid.get("objective_id") != chunk_a.get("objective_id")
            or chunk_b.get("skill_id") != chunk_a.get("skill_id")
            or chunk_b.get("objective_id") != chunk_a.get("objective_id")
        ):
            continue
        if node_a.get("parent_id") and (
            mid.get("parent_id") != node_a.get("parent_id")
            or node_b.get("parent_id") != node_a.get("parent_id")
        ):
            continue

        mid_text = str(mid.get("content") or "").strip()
        a_text = str(chunk_a.get("content") or "").strip()
        if not mid_text or len(mid_text) > 200:
            continue
        is_list_or_continuation = bool(
            a_text.endswith((":", ",", "and"))
            or re.match(r"^\s*(\d+[.)]|[-•*])\s+", mid_text)
        )
        if not is_list_or_continuation:
            continue

        chunk_a["content"] = f"{a_text} {mid_text}".strip()
        selected_ids.add(mid.get("id"))

    return approved_chunks


def retrieve_approved_seek_content(
    query: str,
    skill_id: Optional[str] = None,
    objective_id: Optional[str] = None,
    limit: int = 5,
    knowledge_base: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Tool 1: Retrieves approved UNESCO SEEK curriculum content chunks.

    Reuses existing semantic_search and authoritative knowledge_base.json.
    Strictly read-only and restricted to approved UNESCO SEEK nodes.
    When strict objective filtering produces zero results, retries retrieval within
    the same approved skill without the objective restriction.
    """
    if not query or not isinstance(query, str) or not query.strip():
        raise ToolValidationError("query must be a non-empty string.")

    cleaned_query = query.strip()

    if skill_id is not None:
        normalized_skill = skill_id.strip()
        if normalized_skill not in ALL_CANONICAL_SKILL_IDS:
            raise ToolValidationError(
                f"Invalid skill_id '{skill_id}'. Must be an approved SEEK skill (skill_01 to skill_08)."
            )
        skill_id = normalized_skill

    if objective_id is not None:
        normalized_obj = objective_id.strip()
        if normalized_obj not in ALL_CANONICAL_OBJECTIVE_IDS:
            raise ToolValidationError(
                f"Invalid objective_id '{objective_id}'. Must be a canonical SEEK objective."
            )
        objective_id = normalized_obj

    if not isinstance(limit, int) or limit < 1 or limit > 20:
        raise ToolValidationError("limit must be an integer between 1 and 20.")

    kb = knowledge_base if knowledge_base is not None else get_knowledge_base()

    effective_skill_id = skill_id
    if not effective_skill_id and objective_id:
        parts = objective_id.split("_")
        if len(parts) >= 2 and parts[1].isdigit():
            cand_skill = f"skill_{parts[1]}"
            if cand_skill in ALL_CANONICAL_SKILL_IDS:
                effective_skill_id = cand_skill

    search_limit = max(limit * 3, 15) if objective_id else limit
    results = semantic_search(
        cleaned_query,
        kb,
        limit=search_limit,
        skill_id=skill_id or effective_skill_id,
        objective_id=objective_id,
    )

    # Filter and format approved content chunks strictly belonging to skill_id and objective_id
    approved_chunks = []
    for item in results:
        if effective_skill_id and item.get("skill_id") != effective_skill_id:
            continue
        if objective_id and item.get("objective_id") != objective_id:
            continue

        chunk = {
            "id": item.get("id"),
            "title": item.get("title", ""),
            "content": item.get("content", ""),
            "page": item.get("page"),
            "skill_id": item.get("skill_id") or effective_skill_id or skill_id,
            "objective_id": item.get("objective_id") or objective_id,
            "score": round(float(item.get("score", 0.0)), 4),
            "source": item.get("source", "SEEK_Learning.pdf"),
        }
        if item.get("content_subtype"):
            chunk["content_subtype"] = item["content_subtype"]
        if item.get("structured_data") is not None:
            chunk["structured_data"] = item["structured_data"]
        approved_chunks.append(chunk)
        if len(approved_chunks) >= limit:
            break

    approved_chunks = _bridge_skipped_list_continuations(approved_chunks, kb)

    # If KB had no semantic hits for this exact objective, check canonical learning_content in content_skills.json
    # (and for supplementary objectives, its mapped parent objective in OBJECTIVE_CANONICAL_MAP)
    if not approved_chunks and objective_id and (effective_skill_id or skill_id):
        target_sk = effective_skill_id or skill_id
        candidate_objs = [objective_id]
        mapped_parent = OBJECTIVE_CANONICAL_MAP.get(objective_id)
        if mapped_parent and mapped_parent not in candidate_objs:
            candidate_objs.append(mapped_parent)
        try:
            for cand_obj_id in candidate_objs:
                for sk in get_content_skills():
                    if sk.get("skill_id") != target_sk:
                        continue
                    for obj in sk.get("objectives", []) or []:
                        if obj.get("objective_id") != cand_obj_id:
                            continue
                        for lc in obj.get("learning_content", []) or []:
                            if not isinstance(lc, dict) or not lc.get("item_id"):
                                continue
                            approved_chunks.append({
                                "id": lc.get("item_id"),
                                "title": lc.get("title", ""),
                                "content": lc.get("content", ""),
                                "page": lc.get("page"),
                                "skill_id": target_sk,
                                "objective_id": objective_id,
                                "score": 0.5,
                                "source": "SEEK_Learning.pdf",
                            })
                            if len(approved_chunks) >= limit:
                                break
                        break
                    break
                if approved_chunks:
                    break
        except Exception:
            pass

    return approved_chunks


def _normalize_activity_contract(
    matched_item: Dict[str, Any],
    normalized_skill: str,
    objective_id: Optional[str],
) -> Dict[str, Any]:
    """Build the normalized activity/practice/reflection contract from a curriculum item."""
    matched_type = str(matched_item.get("type", "activity")).lower()
    interaction_type = matched_item.get("interaction_type")
    if interaction_type not in {"practical", "reflective", "combined"}:
        interaction_type = "reflective" if matched_type == "reflection" else "practical"

    progress_item_type = "activity" if matched_type in {"activity", "practice"} else matched_type

    result = {
        "id": matched_item.get("item_id"),
        "progress_item_id": matched_item.get("item_id"),
        "progress_item_type": progress_item_type,
        "title": matched_item.get("title", ""),
        "content": matched_item.get("content") or matched_item.get("description") or matched_item.get("question") or "",
        "type": matched_type,
        "interaction_type": interaction_type,
        "skill_id": normalized_skill,
        "objective_id": objective_id,
    }
    for field in (
        "activity_mode",
        "scenario",
        "instructions",
        "options",
        "best_answer",
        "feedback",
        "duration",
        "url",
        "asset_path",
        "description",
        "category",
        "display_category",
        "practice_subtype",
        "activity_subtype",
        "activity_type",
        "buckets",
        "items",
        "self_categorize",
        "body_parts",
        "sensations",
        "categories",
        "example_note",
        "steps",
        "prompts",
        "dialogue_lines",
        "breakdown_rows",
        "components",
        "statements",
        "question",
        "questions",
    ):
        if matched_item.get(field) is not None:
            result[field] = matched_item[field]

    if matched_type == "reflection" or str(matched_item.get("category") or "").lower() == "grounding_practice":
        result.setdefault("display_category", "Personal Practice")
        subtype_value = "Grounding Practice" if str(matched_item.get("category") or "").lower() == "grounding_practice" else "Reflection"
        result.setdefault("practice_subtype", subtype_value)
        result.setdefault("activity_subtype", subtype_value)

    return result


def select_objective_recommendations(
    skill_id: str,
    objective_id: str,
    query_terms: Optional[Any] = None,
    completed_item_ids: Optional[Any] = None,
    progress_structure: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Select Step 3 Personal Practice and Step 4 follow-up regular activity for one objective."""
    if not skill_id or skill_id.strip() not in ALL_CANONICAL_SKILL_IDS:
        return {"personal_practice": None, "personal_practice_completed": False, "followup_activity": None}
    if not objective_id or objective_id.strip() not in ALL_CANONICAL_OBJECTIVE_IDS:
        return {"personal_practice": None, "personal_practice_completed": False, "followup_activity": None}

    normalized_skill = skill_id.strip()
    normalized_obj = objective_id.strip()
    completed_set = {str(cid) for cid in (completed_item_ids or []) if cid}
    removed_ids = {"activity_04_02", "activity_04_03_happiness_tracker"}
    terms = {str(t).lower() for t in (query_terms or []) if t}

    structure = progress_structure if progress_structure is not None else get_progress_structure()
    chapter = next(
        (c for c in structure.get("chapters", []) if c.get("chapter_id") == normalized_skill),
        None,
    )
    if not chapter:
        return {"personal_practice": None, "personal_practice_completed": False, "followup_activity": None}

    obj = next(
        (o for o in chapter.get("objectives", []) if o.get("objective_id") == normalized_obj),
        None,
    )
    if not obj:
        mapped_obj_id = OBJECTIVE_CANONICAL_MAP.get(normalized_obj)
        if mapped_obj_id:
            obj = next(
                (o for o in chapter.get("objectives", []) if o.get("objective_id") == mapped_obj_id),
                None,
            )
    if not obj:
        return {"personal_practice": None, "personal_practice_completed": False, "followup_activity": None}

    def _is_valid(item: Dict[str, Any]) -> bool:
        item_id = str(item.get("item_id") or "")
        if not item_id or item_id in removed_ids:
            return False
        if str(item.get("question") or "").strip().lower() == "how does this objective apply to your personal experience?":
            return False
        return True

    def _is_personal(item: Dict[str, Any]) -> bool:
        return (
            str(item.get("type") or "").lower() == "reflection"
            or str(item.get("category") or "").lower() == "grounding_practice"
        )

    def _is_regular_activity(item: Dict[str, Any]) -> bool:
        return (
            str(item.get("type") or "").lower() == "activity"
            and str(item.get("category") or "").lower() != "grounding_practice"
        )

    def _relevance_score(item: Dict[str, Any]) -> int:
        if not terms:
            return 0
        blob = " ".join(
            str(item.get(k) or "")
            for k in ("title", "content", "description", "instructions", "question")
        ).lower()
        return sum(1 for term in terms if term in blob)

    items = [item for item in obj.get("items", []) if _is_valid(item)]
    all_personal = [item for item in items if _is_personal(item)]
    pending_personal = [item for item in all_personal if item.get("item_id") not in completed_set]
    pending_regular = [item for item in items if _is_regular_activity(item) and item.get("item_id") not in completed_set]

    pending_personal.sort(key=lambda it: (-_relevance_score(it), str(it.get("item_id") or "")))
    pending_regular.sort(key=lambda it: (-_relevance_score(it), str(it.get("item_id") or "")))

    resolved_obj_id = obj.get("objective_id")
    personal_contract = (
        _normalize_activity_contract(pending_personal[0], normalized_skill, resolved_obj_id)
        if pending_personal
        else None
    )
    followup_contract = (
        _normalize_activity_contract(pending_regular[0], normalized_skill, resolved_obj_id)
        if pending_regular
        else None
    )
    personal_completed = bool(all_personal) and len(pending_personal) == 0

    return {
        "personal_practice": personal_contract,
        "personal_practice_completed": personal_completed,
        "followup_activity": followup_contract,
    }


def get_learning_activity(
    skill_id: str,
    objective_id: Optional[str] = None,
    activity_id: Optional[str] = None,
    progress_structure: Optional[Dict[str, Any]] = None,
    completed_item_ids: Optional[Any] = None,
) -> Dict[str, Any]:
    """Tool 5: Retrieves an approved SEEK learning activity.

    Reuses existing progress_structure.json and content_skills.json.
    Prevents agents from inventing unapproved activities. Strictly read-only.
    """
    if not skill_id or not isinstance(skill_id, str):
        raise ToolValidationError("skill_id must be a non-empty string.")

    normalized_skill = skill_id.strip()
    if normalized_skill not in ALL_CANONICAL_SKILL_IDS:
        raise ToolValidationError(
            f"Invalid skill_id '{skill_id}'. Must be a canonical SEEK skill."
        )

    if objective_id is not None:
        normalized_obj = objective_id.strip()
        if normalized_obj not in ALL_CANONICAL_OBJECTIVE_IDS:
            raise ToolValidationError(
                f"Invalid objective_id '{objective_id}'. Must be a canonical SEEK objective."
            )
        objective_id = normalized_obj

    structure = progress_structure if progress_structure is not None else get_progress_structure()
    chapters = structure.get("chapters", [])

    chapter = next((c for c in chapters if c.get("chapter_id") == normalized_skill), None)
    if not chapter:
        raise ToolValidationError(f"Skill chapter '{normalized_skill}' not found in curriculum structure.")

    matched_item = None
    parent_objective = None

    completed_set = {str(cid) for cid in (completed_item_ids or []) if cid}
    removed_ids = {"activity_04_02", "activity_04_03_happiness_tracker"}

    # Search for specific activity_id or approved learning item (activity, practice, reflection, or playable video)
    def _is_selectable_item(item: Dict[str, Any]) -> bool:
        item_id = str(item.get("item_id") or "")
        if not activity_id and item_id in removed_ids:
            return False
        if not activity_id and str(item.get("question") or "").strip().lower() == "how does this objective apply to your personal experience?":
            return False
        item_type = str(item.get("type", "")).lower()
        if item_type in {"activity", "practice", "reflection"}:
            return True
        if item_type == "video":
            url = str(item.get("url") or "").strip()
            return bool(activity_id) or bool(url)
        return False

    def _is_personal_practice(item: Dict[str, Any]) -> bool:
        return (
            str(item.get("type") or "").lower() == "reflection"
            or str(item.get("category") or "").lower() == "grounding_practice"
        )

    def _pick_from_objectives(objectives_list):
        candidates = []
        for obj in objectives_list:
            for item in obj.get("items", []):
                if not _is_selectable_item(item):
                    continue
                if activity_id:
                    if item.get("item_id") == activity_id.strip():
                        return item, obj
                else:
                    if completed_set and item.get("item_id") in completed_set:
                        continue
                    candidates.append((item, obj))
        if not candidates:
            return None, None
        if normalized_skill == "skill_04":
            personal = next(((it, ob) for it, ob in candidates if _is_personal_practice(it)), None)
            if personal:
                return personal
        return candidates[0]

    target_objectives = [
        obj for obj in chapter.get("objectives", [])
        if not objective_id or obj.get("objective_id") == objective_id
    ]
    matched_item, parent_objective = _pick_from_objectives(target_objectives)

    # If no activity was found for a supplementary objective, check its canonical mapped objective
    if not matched_item and objective_id and not activity_id:
        fallback_obj_id = OBJECTIVE_CANONICAL_MAP.get(objective_id)
        if fallback_obj_id:
            fallback_objectives = [
                obj for obj in chapter.get("objectives", [])
                if obj.get("objective_id") == fallback_obj_id
            ]
            matched_item, parent_objective = _pick_from_objectives(fallback_objectives)

    if not matched_item:
        if activity_id:
            raise ToolValidationError(
                f"Activity '{activity_id}' is not an approved activity in {normalized_skill}."
            )
        raise ToolValidationError(
            f"No approved activities found for skill '{normalized_skill}' "
            f"{'and objective ' + objective_id if objective_id else ''}."
        )

    return _normalize_activity_contract(
        matched_item,
        normalized_skill,
        (parent_objective or {}).get("objective_id"),
    )
