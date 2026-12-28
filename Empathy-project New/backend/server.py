# backend/server.py
import hashlib
import json
import logging
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import bcrypt
import fitz
from flask import Flask, g, jsonify, request, send_file
from bson.errors import InvalidId
from pymongo.errors import DuplicateKeyError, PyMongoError
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(Path(__file__).resolve().parent / ".env")

from auth import (
    VALID_AGE_GROUPS,
    VALID_GENDERS,
    create_access_token,
    get_user_store,
    require_auth,
    require_role,
    revoke_current_token,
    validate_jwt_secret,
    is_production_mode,
)
from rate_limiter import rate_limit
from learning.pedagogical_controller import answer_student_question, belongs_to_skill, answer_student_question as _default_answer_student_question
from learning.interaction_store import LearningStore
from learning.progress_service import CompletionEvidenceError, ProgressService
from learning.response_sanitizer import sanitize_student_payload
from learning.learning_recommendation_service import LearningRecommendationService
from agents import (
    AgentExecutionError,
    AssessmentInput,
    EmpathyOrchestrator,
    GeneralEmpathyAgent,
    GeneralEmpathyInput,
)
from agents.tools.registry import ToolError
from registration_assessment import (
    RegistrationAssessmentStore,
    score_pre_skill,
    score_screening,
)
from safety import (
    SafetyGate,
    SafetyStore,
    detect_safety_risk,
    is_access_restricted,
    safety_response,
    status_payload,
    support_payload,
    validate_redflag_configuration,
)

from flask_cors import CORS


def is_greeting(text: str) -> bool:
    normalized = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    normalized = " ".join(normalized.split())

    greetings = {
        "hi",
        "hii",
        "hiii",
        "hello",
        "helloo",
        "hey",
        "heyy",
        "hiya",
        "good morning",
        "good afternoon",
        "good evening",
    }

    return normalized in greetings


app = Flask(__name__)

if os.getenv("CHATBOT_TRACE_LOGGING", "1").lower() in {"1", "true", "yes"}:
    _agents_logger = logging.getLogger("agents")
    _agents_logger.setLevel(logging.DEBUG)
    if not logging.getLogger().handlers and not _agents_logger.handlers:
        _trace_handler = logging.StreamHandler()
        _trace_handler.setLevel(logging.DEBUG)
        _trace_handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        _agents_logger.addHandler(_trace_handler)


def configure_cors_origins() -> list[str]:
    raw_origins = (
        os.getenv("CORS_ALLOWED_ORIGINS")
        or os.getenv("CORS_ORIGINS")
        or os.getenv("FRONTEND_URL")
        or ""
    )
    origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

    if is_production_mode():
        if not origins:
            raise RuntimeError("CRITICAL: CORS_ALLOWED_ORIGINS must be explicitly configured in production environment.")
        if "*" in origins:
            raise RuntimeError("CRITICAL: Wildcard '*' CORS origin is not permitted in production environment.")
        return origins

    if not origins:
        origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
    return origins


ALLOWED_ORIGINS = configure_cors_origins()

if is_production_mode():
    validate_jwt_secret(is_production=True)

flask_secret = (os.getenv("FLASK_SECRET_KEY") or os.getenv("SECRET_KEY") or "").strip()
if is_production_mode() and not flask_secret:
    raise RuntimeError("CRITICAL: FLASK_SECRET_KEY is not configured in production environment.")
if flask_secret:
    app.config["SECRET_KEY"] = flask_secret

CORS(
    app,
    resources={r"/api/*": {"origins": ALLOWED_ORIGINS}},
    allow_headers=["Content-Type", "Authorization"],
)


@app.after_request
def add_cors_headers(response):
    origin = request.headers.get("Origin")
    if origin and origin in ALLOWED_ORIGINS:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers.add("Vary", "Origin")
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS, PUT, DELETE"
    return response


try:
    validate_redflag_configuration()
except RuntimeError as error:
    raise RuntimeError(f"Invalid red-flag safety configuration: {error}") from error

with open(BASE_DIR / "output" / "knowledge_base.json", "r", encoding="utf-8") as file:
    knowledge_base = json.load(file)

with open(BASE_DIR / "output" / "highlighted_keywords.json", "r", encoding="utf-8") as file:
    highlighted_keywords = json.load(file)

with open(BASE_DIR / "output" / "keyword_skill_map.json", "r", encoding="utf-8") as file:
    keyword_skill_map = json.load(file)


def _item_with_id(item, item_id, title_key="title"):
    """Add a stable ID without changing the source content shape."""
    if isinstance(item, dict):
        return {**item, "id": item_id}
    return {"id": item_id, title_key: item, "content": item}


def _normalize_skill(skill, index):
    skill_id = skill.get("skill_id") or f"skill_{index:02d}"
    skill_number = skill_id.rsplit("_", 1)[-1]

    objectives = []
    for item_index, item in enumerate(
        skill.get("objectives", skill.get("learning_objectives", [])), 1
    ):
        authored_id = item.get("objective_id") if isinstance(item, dict) else None
        objectives.append(
            _item_with_id(
                item,
                authored_id or f"objective_{skill_number}_{item_index:02d}",
                "title",
            )
        )
    activities = [
        _item_with_id(item, f"activity_{skill_number}_{item_index:02d}")
        for item_index, item in enumerate(skill.get("activities", []), 1)
    ]
    videos = [
        _item_with_id(item, f"video_{skill_number}_{item_index:02d}")
        for item_index, item in enumerate(skill.get("videos", []), 1)
    ]
    raw_quizzes = skill.get("quizzes", skill.get("quiz", []))
    if isinstance(raw_quizzes, dict):
        raw_quizzes = [raw_quizzes]
    elif not isinstance(raw_quizzes, list):
        raw_quizzes = []
    quizzes = [
        _item_with_id(
            item,
            (item.get("item_id") if isinstance(item, dict) else None)
            or f"quiz_{skill_number}_{item_index:02d}",
        )
        for item_index, item in enumerate(raw_quizzes, 1)
    ]

    for item in objectives:
        item["objective_id"] = item.get("objective_id") or item["id"]
    for item in activities:
        item["activity_id"] = item["id"]
    for item in videos:
        item["video_id"] = item["id"]
    for item in quizzes:
        item["quiz_id"] = item["id"]

    return {
        **skill,
        "skill_id": skill_id,
        "title": re.sub(
            r"^Skill\s+\d+\s*:\s*",
            "",
            skill.get("title") or skill.get("skill_title", ""),
            flags=re.IGNORECASE,
        ),
        "objectives": objectives,
        "learning_objectives": objectives,
        "activities": activities,
        "videos": videos,
        "quizzes": quizzes,
    }


SUPPORTED_CONTENT_LANGUAGES = ("en", "si", "ta")
_CHAT_LANGUAGE_LABELS = {
    "en": "English",
    "si": "Sinhala",
    "ta": "Tamil",
}


def _normalize_language_code(raw_value):
    if not isinstance(raw_value, str):
        return None
    for part in raw_value.split(","):
        tag = part.split(";")[0].strip().lower()
        if not tag:
            continue
        base = tag.split("-", 1)[0].split("_", 1)[0]
        if base in SUPPORTED_CONTENT_LANGUAGES:
            return base
    return None


def _resolve_request_language():
    return (
        _normalize_language_code(request.args.get("lang"))
        or _normalize_language_code(request.headers.get("Accept-Language"))
        or "en"
    )


def _resolve_chat_language_preference(body=None):
    explicit_body_lang = (
        _normalize_language_code(body.get("language"))
        if isinstance(body, dict)
        else None
    )
    lang_code = explicit_body_lang or _resolve_request_language()
    return _CHAT_LANGUAGE_LABELS.get(lang_code, "English")


def load_content_skills(lang="en"):
    normalized_lang = _normalize_language_code(lang) or "en"
    configured_path = os.getenv("CONTENT_KB_PATH")
    if normalized_lang == "en":
        source_paths = [
            Path(configured_path)
            if configured_path
            else BASE_DIR / "output" / "content_skills.json"
        ]
        if not configured_path:
            source_paths.append(BASE_DIR / "output" / "knowledge_base.json")
            source_paths.append(Path.home() / "Downloads" / "knowledge_base.json")
    else:
        filename = f"content_skills.{normalized_lang}.json"
        source_paths = []
        if configured_path:
            source_paths.append(Path(configured_path).parent / filename)
        source_paths.append(BASE_DIR / "output" / filename)

    for source_path in source_paths:
        if not source_path.exists():
            continue
        with source_path.open("r", encoding="utf-8") as file:
            source = json.load(file)
        if isinstance(source, dict):
            source = source.get("skills", [])
        if isinstance(source, list) and all(isinstance(item, dict) for item in source):
            if not source or any(item.get("skill_id") for item in source):
                return [_normalize_skill(skill, index) for index, skill in enumerate(source, 1)]

    return []


content_skills_by_lang = {
    lang: load_content_skills(lang) for lang in SUPPORTED_CONTENT_LANGUAGES
}
content_skills = content_skills_by_lang["en"]


def _get_content_skills_for_language(lang):
    normalized_lang = _normalize_language_code(lang) or "en"
    return content_skills_by_lang.get(normalized_lang) or content_skills_by_lang["en"]

nodes_by_id = {node["id"]: node for node in knowledge_base}


def attach_progress_item_id(learning_context):
    skill = learning_context.get("skill") or {}
    skill_id = skill.get("id") or skill.get("skill_id")
    skill_id, _ = resolve_legacy_progress_ids(skill_id, "")
    if skill.get("id"):
        skill["id"] = skill_id
    if skill.get("skill_id"):
        skill["skill_id"] = skill_id

    chapter = next(
        (
            item
            for item in progress_service.structure.get("chapters", [])
            if item.get("chapter_id") == skill_id
        ),
        None,
    )
    if chapter is None:
        return

    activity = learning_context.get("recommended_activity")
    objective_context = learning_context.get("learning_objective") or {}
    objective_id = (
        objective_context.get("objective_id")
        or objective_context.get("id")
    )
    if isinstance(activity, dict) and activity.get("id"):
        activity_id = activity.get("id")
    else:
        activity_id = None

    if not activity_id and objective_id:
        objective = next(
            (
                item
                for item in chapter.get("objectives", [])
                if item.get("objective_id") == objective_id
            ),
            None,
        )
        selectable_items = [
            item
            for item in (objective or {}).get("items", [])
            if (
                str(item.get("type") or "").lower() in {"activity", "practice", "reflection"}
                or (
                    str(item.get("type") or "").lower() == "video"
                    and isinstance(item.get("url"), str)
                    and item["url"].strip()
                )
            )
            and str(item.get("item_id") or "") not in {"activity_04_02", "activity_04_03_happiness_tracker"}
        ]
        if skill_id == "skill_04":
            selected_item = next(
                (
                    item for item in selectable_items
                    if str(item.get("type") or "").lower() == "reflection"
                    or str(item.get("category") or "").lower() == "grounding_practice"
                ),
                selectable_items[0] if selectable_items else None,
            )
        else:
            selected_item = selectable_items[0] if selectable_items else None
        if selected_item:
            activity = {
                "id": selected_item["item_id"],
                "type": selected_item.get("type"),
                "title": selected_item.get("title"),
                "content": (
                    selected_item.get("content")
                    or selected_item.get("description")
                    or selected_item.get("question")
                ),
                "objective_id": objective_id,
            }
            for extra_key in ("url", "asset_path", "description", "question", "questions", "category", "display_category", "practice_subtype", "activity_subtype", "activity_type"):
                if selected_item.get(extra_key) is not None:
                    activity[extra_key] = selected_item.get(extra_key)
            learning_context["recommended_activity"] = activity
            activity_id = activity["id"]

    if not isinstance(activity, dict) or not activity_id:
        return

    type_aliases = {"practice": "activity", "assessment": "quiz"}
    activity_type = str(activity.get("type") or "").lower()
    activity_type = type_aliases.get(activity_type, activity_type)
    known_item_types = {"activity", "video", "quiz", "reflection", "text"}
    activity_text = " ".join(
        str(activity.get(field) or "")
        for field in ("title", "content")
    ).lower()
    activity_terms = set(re.findall(r"[a-z0-9]+", activity_text))
    candidates = [
        item
        for objective in chapter.get("objectives", [])
        for item in objective.get("items", [])
        if item.get("item_id") and (
            not activity_type
            or activity_type not in known_item_types
            or type_aliases.get(
                str(item.get("type") or "").lower(),
                str(item.get("type") or "").lower(),
            ) == activity_type
        )
    ]
    if not candidates:
        return

    activity_node = nodes_by_id.get(activity.get("id"))
    visited = set()
    while activity_node and activity_node.get("id") not in visited:
        visited.add(activity_node.get("id"))
        if activity_node.get("objective_id"):
            break
        activity_node = nodes_by_id.get(activity_node.get("parent_id"))
    objective_id = (
        activity.get("objective_id")
        or (activity_node or {}).get("objective_id")
        or objective_id
    )
    if objective_id:
        objective_candidates = [
            item
            for objective in chapter.get("objectives", [])
            if objective.get("objective_id") == objective_id
            for item in objective.get("items", [])
            if item in candidates
        ]
        if objective_candidates:
            candidates = objective_candidates

    direct_ids = {
        activity.get("id"),
        activity.get("progress_item_id"),
        activity.get("item_id"),
        activity.get("activity_id"),
        activity.get("video_id"),
        activity.get("quiz_id"),
    }
    direct_matches = [
        item for item in candidates if item.get("item_id") in direct_ids
    ]
    if len(direct_matches) == 1:
        selected_item = direct_matches[0]
    else:
        selected_item = None

    def match_score(item):
        item_text = " ".join(
            str(item.get(field) or "")
            for field in ("title", "content")
        ).lower()
        return len(activity_terms & set(re.findall(r"[a-z0-9]+", item_text)))

    if selected_item is None:
        scored_candidates = [
            (match_score(item), item)
            for item in candidates
        ]
        best_score = max(score for score, _ in scored_candidates)
        best_matches = [
            item for score, item in scored_candidates if score == best_score
        ]
        if best_score == 0 or len(best_matches) != 1:
            return
        selected_item = best_matches[0]

    if not selected_item.get("item_id"):
        return
    activity["progress_item_id"] = selected_item["item_id"]
    activity["progress_item_type"] = selected_item.get("type")
    activity["progress_objective_id"] = next(
        (
            objective.get("objective_id")
            for objective in chapter.get("objectives", [])
            if any(
                item.get("item_id") == selected_item["item_id"]
                for item in objective.get("items", [])
            )
        ),
        None,
    )
    for field in (
        "skill_id",
        "objective_id",
        "content",
        "activity_mode",
        "scenario",
        "instructions",
        "options",
        "feedback",
        "duration",
        "url",
        "description",
        "category",
        "display_category",
        "interaction_type",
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
        if activity.get(field) is None and selected_item.get(field) is not None:
            activity[field] = selected_item[field]


def resolve_legacy_progress_ids(skill_id, item_id):
    """Translate older knowledge-base node IDs to progress structure IDs."""
    chapter_ids = {
        chapter.get("chapter_id")
        for chapter in progress_service.structure.get("chapters", [])
    }
    if skill_id not in chapter_ids:
        skill_node = nodes_by_id.get(skill_id)
        if skill_node:
            skill_id = skill_node.get("skill_id") or skill_id
            if skill_id not in chapter_ids and skill_node.get("type") == "chapter":
                chapter_nodes = [
                    node
                    for node in knowledge_base
                    if node.get("type") == "chapter"
                ]
                chapter_index = next(
                    (
                        index
                        for index, node in enumerate(chapter_nodes)
                        if node.get("id") == skill_node.get("id")
                    ),
                    None,
                )
                if chapter_index is not None:
                    ordered_chapters = progress_service.structure.get("chapters", [])
                    if chapter_index < len(ordered_chapters):
                        skill_id = ordered_chapters[chapter_index].get("chapter_id")

    if item_id in {
        item.get("item_id")
        for chapter in progress_service.structure.get("chapters", [])
        for objective in chapter.get("objectives", [])
        for item in objective.get("items", [])
    }:
        return skill_id, item_id

    item_node = nodes_by_id.get(item_id)
    if not item_node:
        return skill_id, item_id

    chapter = next(
        (
            chapter
            for chapter in progress_service.structure.get("chapters", [])
            if chapter.get("chapter_id") == skill_id
        ),
        None,
    )
    if chapter is None:
        return skill_id, item_id

    return skill_id, item_id


def _skill_summary(skill):
    return {
        "skill_id": skill["skill_id"],
        "title": skill["title"],
        "description": skill.get("description", ""),
    }


@app.get("/api/content/skills")
def list_content_skills():
    skills = _get_content_skills_for_language(_resolve_request_language())
    return jsonify({"skills": sanitize_student_payload([_skill_summary(skill) for skill in skills])}), 200


@app.get("/api/content/skills/<skill_id>")
def get_content_skill(skill_id):
    skills = _get_content_skills_for_language(_resolve_request_language())
    skill = next(
        (item for item in skills if item["skill_id"] == skill_id),
        None,
    )
    if skill is None:
        return jsonify({"error": "Skill was not found."}), 404
    return jsonify(sanitize_student_payload(
        progress_service.decorate_completion_policies(skill)
    )), 200


PDF_DOCUMENT_PATH = BASE_DIR / "data" / "New SEEK_Learning.pdf"
_CLEAN_PDF_CACHE_PATH = Path(tempfile.gettempdir()) / "empathy_new_seek_learning_clean.pdf"
_CLEAN_PDF_MTIME_KEY = None
_CLEAN_PDF_PAGE_COUNT = None
_CLEAN_PDF_CHAPTER_RANGES = {}
_CLEAN_PDF_PAGE_TEXTS = []


def _normalize_pdf_match_text(value):
    return re.sub(r"\s+", " ", (value or "")).strip().lower()


def _extract_pdf_chapter_ranges(page_texts):
    """Derive 1-based (page_start, page_end) for skill_01..skill_08 from New SEEK_Learning.pdf."""
    skill_starts = {}
    for page_idx, text in enumerate(page_texts, start=1):
        match = re.search(r"\bSkill\s+([1-8])\s*:", text)
        if match:
            skill_id = f"skill_0{match.group(1)}"
            skill_starts.setdefault(skill_id, page_idx)

    ordered = sorted(skill_starts.items(), key=lambda item: item[1])
    total_pages = len(page_texts)
    ranges = {}
    for idx, (skill_id, start_page) in enumerate(ordered):
        end_page = ordered[idx + 1][1] - 1 if idx + 1 < len(ordered) else total_pages
        ranges[skill_id] = (start_page, max(start_page, end_page))
    return ranges


def _reconcile_node_page(node, old_start, old_end, new_start, new_end, page_texts):
    """Map a Study Guide node's page reference to the actual page in New SEEK_Learning.pdf."""
    if not new_start or not new_end:
        return node.get("page")

    for candidate in (node.get("title"), node.get("content")):
        snippet = _normalize_pdf_match_text(candidate)[:80]
        if len(snippet) >= 18:
            for page_num in range(new_start, new_end + 1):
                if page_num - 1 < len(page_texts) and snippet in page_texts[page_num - 1]:
                    return page_num

    old_page = node.get("page")
    if isinstance(old_page, int) and old_start is not None and old_end is not None:
        if old_end > old_start:
            ratio = (old_page - old_start) / (old_end - old_start)
            mapped = new_start + round(ratio * (new_end - new_start))
            return max(new_start, min(new_end, mapped))
        return new_start
    return new_start


def _ensure_clean_pdf():
    """Return a clean, annotation-free PDF path derived from New SEEK_Learning.pdf."""
    global _CLEAN_PDF_MTIME_KEY, _CLEAN_PDF_PAGE_COUNT, _CLEAN_PDF_CHAPTER_RANGES, _CLEAN_PDF_PAGE_TEXTS
    if not PDF_DOCUMENT_PATH.exists():
        return None, 0

    source_mtime = PDF_DOCUMENT_PATH.stat().st_mtime_ns
    if (
        _CLEAN_PDF_MTIME_KEY == source_mtime
        and _CLEAN_PDF_PAGE_COUNT is not None
        and _CLEAN_PDF_CACHE_PATH.exists()
    ):
        return _CLEAN_PDF_CACHE_PATH, _CLEAN_PDF_PAGE_COUNT

    doc = fitz.open(PDF_DOCUMENT_PATH)
    try:
        page_count = len(doc)
        raw_page_texts = []
        norm_page_texts = []
        for page in doc:
            for annot in list(page.annots() or []):
                page.delete_annot(annot)
            page_text = page.get_text()
            raw_page_texts.append(page_text)
            norm_page_texts.append(_normalize_pdf_match_text(page_text))
        temp_output = _CLEAN_PDF_CACHE_PATH.with_suffix(".tmp.pdf")
        doc.save(temp_output, garbage=3, deflate=True)
        temp_output.replace(_CLEAN_PDF_CACHE_PATH)
    finally:
        doc.close()

    _CLEAN_PDF_MTIME_KEY = source_mtime
    _CLEAN_PDF_PAGE_COUNT = page_count
    _CLEAN_PDF_PAGE_TEXTS = norm_page_texts
    _CLEAN_PDF_CHAPTER_RANGES = _extract_pdf_chapter_ranges(raw_page_texts)
    return _CLEAN_PDF_CACHE_PATH, page_count


@app.get("/api/content/pdf-guide")
def get_pdf_study_guide():
    """Return the PDF-derived knowledge base organized by skill/chapter for student reading."""
    chapters = {}
    chapter_order = []

    for node in knowledge_base:
        skill_id = node.get("skill_id") or "general"
        if skill_id not in chapters:
            chapters[skill_id] = {
                "skill_id": skill_id,
                "title": "",
                "nodes": [],
                "pages": set(),
            }
            chapter_order.append(skill_id)

        chapter = chapters[skill_id]
        if node.get("type") == "chapter" and not chapter["title"]:
            chapter["title"] = node.get("title") or node.get("content") or skill_id

        page = node.get("page")
        if isinstance(page, int):
            chapter["pages"].add(page)

        chapter["nodes"].append(
            {
                "id": node.get("id"),
                "title": node.get("title", ""),
                "type": node.get("type", "content"),
                "content": node.get("content", ""),
                "page": page,
                "section_order": node.get("section_order"),
            }
        )

    clean_pdf_path, pdf_page_count = _ensure_clean_pdf()

    formatted_chapters = []
    all_pages = set()
    for skill_id in chapter_order:
        chapter = chapters[skill_id]
        old_pages = sorted(chapter["pages"])
        old_start = old_pages[0] if old_pages else None
        old_end = old_pages[-1] if old_pages else None

        if skill_id in _CLEAN_PDF_CHAPTER_RANGES:
            page_start, page_end = _CLEAN_PDF_CHAPTER_RANGES[skill_id]
            reconciled_nodes = [
                {
                    **node_item,
                    "page": _reconcile_node_page(
                        node_item,
                        old_start,
                        old_end,
                        page_start,
                        page_end,
                        _CLEAN_PDF_PAGE_TEXTS,
                    ),
                }
                for node_item in chapter["nodes"]
            ]
        else:
            page_start, page_end = old_start, old_end
            reconciled_nodes = chapter["nodes"]

        if isinstance(page_start, int) and isinstance(page_end, int):
            all_pages.update(range(page_start, page_end + 1))

        formatted_chapters.append(
            {
                "skill_id": skill_id,
                "title": chapter["title"] or skill_id.replace("_", " ").title(),
                "page_start": page_start,
                "page_end": page_end,
                "node_count": len(reconciled_nodes),
                "nodes": reconciled_nodes,
            }
        )

    total_pages = pdf_page_count or (max(all_pages) if all_pages else 0)

    return jsonify(
        {
            "document_title": "SEEK Learning Guide",
            "pdf_available": clean_pdf_path is not None and clean_pdf_path.exists(),
            "pdf_filename": PDF_DOCUMENT_PATH.name,
            "pdf_url": "/api/content/pdf-file",
            "pdf_total_pages": pdf_page_count,
            "total_pages": total_pages,
            "total_nodes": len(knowledge_base),
            "chapters": formatted_chapters,
        }
    ), 200


@app.get("/api/content/pdf-file")
def get_pdf_file():
    """Serve the clean, annotation-free New SEEK_Learning.pdf inline for browser viewing."""
    clean_pdf_path, _ = _ensure_clean_pdf()
    if clean_pdf_path is None or not clean_pdf_path.exists():
        return jsonify({"error": "PDF document was not found."}), 404
    response = send_file(
        clean_pdf_path,
        mimetype="application/pdf",
        as_attachment=False,
        download_name=PDF_DOCUMENT_PATH.name,
    )
    response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response

student_store = get_user_store()
learning_store = LearningStore(
    client=student_store.client if student_store.is_available else None,
    db=student_store.db if student_store.is_available else None,
)
progress_service = ProgressService()
general_empathy_agent = GeneralEmpathyAgent(fallback_on_error=False)

orchestrator = EmpathyOrchestrator(
    learning_store=learning_store,
    progress_service=progress_service,
    attach_metadata_fn=attach_progress_item_id,
    fallback_answer_fn=lambda *args, **kwargs: answer_student_question(*args, **kwargs),
    override_check_fn=lambda: answer_student_question != _default_answer_student_question,
    learning_store_getter=lambda: learning_store,
    progress_service_getter=lambda: progress_service,
    knowledge_base=knowledge_base,
    keyword_skill_map=keyword_skill_map,
    general_empathy_agent=general_empathy_agent,
)

learning_recommendation_service = LearningRecommendationService()

# Screening / pre-skill results live in the SAME database as the users collection.
assessment_store = RegistrationAssessmentStore(db=student_store.db)
try:
    safety_store = (
        SafetyStore(student_store.db, client=student_store.client)
        if student_store.db is not None
        else None
    )
except PyMongoError:
    safety_store = None


@app.get("/api/health")
@app.get("/health")
def health_check():
    """Health check endpoint for container orchestrators, load balancers, and monitoring."""
    db_status = "healthy"
    try:
        if student_store and student_store.client:
            student_store.client.admin.command("ping")
        else:
            db_status = "unconnected"
    except Exception:
        db_status = "degraded"

    return jsonify({
        "status": "healthy" if db_status == "healthy" else "degraded",
        "service": "empathy-guru-backend",
        "database": db_status,
        "version": "1.0.0",
    }), (200 if db_status == "healthy" else 503)


def _safety_store_or_error():
    if safety_store is None:
        return None, (jsonify({"error": "Safety service is currently unavailable."}), 503)
    return safety_store, None


def _safety_gate():
    return SafetyGate(safety_store)


def _extract_request_id(body):
    request_id = body.get("request_id") if isinstance(body, dict) else None
    if not isinstance(request_id, str) or not request_id.strip():
        request_id = request.headers.get("Idempotency-Key")
    if not isinstance(request_id, str) or not request_id.strip() or len(request_id) > 200:
        return str(uuid4())
    return request_id.strip()


def _screening_status_response(status):
    return status_payload(status)


def get_skill_objectives(skill_id):
    chapter = next(
        (
            chapter
            for chapter in progress_service.structure.get("chapters", [])
            if chapter.get("chapter_id") == skill_id
        ),
        None,
    )
    if chapter is not None:
        return [
            {
                "id": objective["objective_id"],
                "title": objective["title"],
                "content": objective.get("content", ""),
            }
            for objective in chapter.get("objectives", [])
        ]

    return [
        {
            "id": node["id"],
            "title": node["title"],
            "content": node["content"],
        }
        for node in knowledge_base
        if node.get("type") == "learning_objective"
        and belongs_to_skill(node, skill_id, nodes_by_id)
    ]


def next_uncompleted_objective(skill_id, completed_ids):
    return next(
        (
            objective
            for objective in get_skill_objectives(skill_id)
            if objective["id"] not in completed_ids
        ),
        None,
    )


# ---------------------------------------------------
# Authentication APIs
# ---------------------------------------------------

@app.post("/api/auth/register")
@rate_limit("register", default_limit=5, window_seconds=60, env_var="RATELIMIT_REGISTER_LIMIT")
def register_student():
    body = request.get_json(silent=True) or {}
    if body.get("screening") is not None and body.get("pre_skill") is not None:
        return register_with_assessments()

    return jsonify({
        "error": "Direct registration without screening and pre-skill assessment is not permitted. Please use /api/auth/register/complete."
    }), 403


def _clean_registration(body):
    """Same rules as /api/auth/register. Returns (data, None) or (None, error_response)."""
    username = (body.get("username") or "").strip().lower()
    email = (body.get("email") or "").strip().lower()
    gender = (body.get("gender") or "").strip()
    password = body.get("password") or ""

    for field, value in (("Email", email), ("Gender", gender), ("Username", username), ("Password", password)):
        if not value:
            return None, (jsonify({"error": f"{field} is required"}), 400)

    if not re.fullmatch(r"[a-z0-9_]{3,30}", username):
        return None, (jsonify({
            "error": "Username must be 3-30 characters and use only letters, numbers, or underscores."
        }), 400)

    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return None, (jsonify({"error": "Please provide a valid email address."}), 400)

    if len(password) < 8:
        return None, (jsonify({"error": "Password must contain at least 8 characters."}), 400)

    if gender not in VALID_GENDERS:
        return None, (jsonify({"error": "Invalid gender"}), 400)

    return {"username": username, "email": email, "gender": gender, "password": password}, None


def _duplicate_error(username, email):
    if student_store.find_by_username(username):
        return jsonify({"error": "Username already exists"}), 409
    if student_store.find_by_email(email):
        return jsonify({"error": "Email already exists"}), 409
    return None


@app.get("/api/auth/check-username")
@rate_limit("check_username", default_limit=30, window_seconds=60, env_var="RATELIMIT_CHECK_USERNAME_LIMIT")
def check_username_availability():
    """Check whether a username is available during student signup."""
    username = (request.args.get("username") or "").strip().lower()
    if not re.fullmatch(r"[a-z0-9_]{3,30}", username):
        return jsonify({"available": False, "valid": False}), 400

    try:
        exists = student_store.find_by_username(username) is not None
    except PyMongoError:
        return jsonify({"error": "Could not check username availability."}), 503

    return jsonify({"available": not exists, "valid": True}), 200


@app.post("/api/auth/register/validate")
@rate_limit("register_validate", default_limit=10, window_seconds=60, env_var="RATELIMIT_REGISTER_VALIDATE_LIMIT")
def validate_registration():
    """Step 1 of sign-up: check the details, save nothing."""
    body = request.get_json(silent=True) or {}
    data, error = _clean_registration(body)
    if error:
        return error

    try:
        duplicate = _duplicate_error(data["username"], data["email"])
    except PyMongoError:
        return jsonify({"error": "Could not check the registration details."}), 503
    if duplicate:
        return duplicate

    return jsonify({"valid": True}), 200



@app.post("/api/auth/register/complete")
@rate_limit("register", default_limit=5, window_seconds=60, env_var="RATELIMIT_REGISTER_LIMIT")
def register_with_assessments():
    """
    Final step of sign-up. Saves the account together with the screening and
    the pre-skill assessment. Scores are stored in separate collections and
    are NOT returned (only the tier, for the closing message).

    Safety net: a red-tier screening is never saved. The frontend already
    stops these students after test 1, this blocks direct API calls.
    """
    body = request.get_json(silent=True) or {}
    data, error = _clean_registration(body)
    if error:
        return error

    try:
        screening = score_screening(body.get("screening"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    if screening["tier"] == "red":
        return jsonify({
            "error": "Based on your answers, please speak with a counselor before registering. Nothing was saved.",
            "tier": "red",
        }), 403

    try:
        pre_skill = score_pre_skill(body.get("pre_skill"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        duplicate = _duplicate_error(data["username"], data["email"])
        if duplicate:
            return duplicate
        student_store.create_student(
            data["username"], data["email"], data["password"], data["gender"]
        )
    except DuplicateKeyError:
        return jsonify({"error": "Username or email already exists"}), 409
    except PyMongoError:
        return jsonify({"error": "Could not create the student account."}), 503

    created_id = None
    student_id = None
    stored = None
    try:
        stored = student_store.ensure_student_id(student_store.find_by_username(data["username"]))
        created_id = str(stored["_id"])
        student_id = stored.get("student_id", created_id)

        assessment_store.save_screening(student_id, screening)
        assessment_store.save_pre_skill(student_id, pre_skill)
    except PyMongoError as exc:
        app.logger.error("Registration save failed, rolling back: %s", exc)
        # Run each cleanup on its own so one failure can't skip the other.
        for cleanup in (
            lambda: assessment_store.delete_for_student(student_id) if student_id else None,
            lambda: student_store.delete_user(created_id) if created_id else None,
        ):
            try:
                cleanup()
            except PyMongoError:
                pass
        return jsonify({"error": "Could not complete registration. Please try again."}), 503

    return jsonify({
        "message": "Registration successful.",
        "tier": screening["tier"],   # "green" or "amber" only, no scores
        "access_token": create_access_token(stored),
        "student": {
            "id": created_id,
            "student_id": student_id,
            "username": stored["username"],
            "email": stored["email"],
            "role": stored.get("role", "student"),
            "gender": stored.get("gender"),
        },
    }), 201


@app.post("/api/auth/login")
@rate_limit("login", default_limit=10, window_seconds=60, env_var="RATELIMIT_LOGIN_LIMIT")
def login_student():
    body = request.get_json(silent=True) or {}

    username = (body.get("username") or "").strip().lower()
    password = body.get("password") or ""

    if not username or not password:
        return jsonify({
            "error": "Username and password are required."
        }), 400

    try:
        student = student_store.find_by_username(username)

        if not student:
            return jsonify({
                "error": "Invalid username or password."
            }), 401

        student = student_store.ensure_student_id(student)

        valid_password = bcrypt.checkpw(
            password.encode("utf-8"),
            student["password_hash"].encode("utf-8"),
        )

        if not valid_password:
            return jsonify({
                "error": "Invalid username or password."
            }), 401

        if student.get("account_status") == "on_hold":
            return jsonify({
                "error": "Your account is on hold until you have spoken with a counselor."
            }), 403

        token = create_access_token(student)

        return jsonify({
            "message": "Login successful.",
            "access_token": token,
            "student": {
                "id": str(student["_id"]),
                "student_id": student.get("student_id", str(student["_id"])),
                "name": student.get("name"),
                "username": student["username"],
                "email": student["email"],
                "role": student.get("role", "student"),
                **({"gender": student.get("gender")} if student.get("role", "student") == "student" else {}),
                **({"name": student["name"]} if student.get("name") else {}),
                **({"age_group": student["age_group"]} if student.get("age_group") else {}),
            },
        }), 200

    except PyMongoError:
        return jsonify({
            "error": "Could not complete login."
        }), 503


@app.get("/api/auth/me")
@require_auth
def get_current_student():
    try:
        student = g.current_user

        if not student:
            return jsonify({
                "error": "Student account was not found."
            }), 404

        return jsonify({"student": public_user(student)}), 200

    except PyMongoError:
        return jsonify({
            "error": "Could not load student details."
        }), 503


@app.get("/api/users/me")
@require_auth
def get_my_user():
    return get_current_student()


@app.post("/api/auth/logout")
def logout():
    revoke_current_token()
    return jsonify({"message": "Logged out successfully."}), 200


def public_user(student):
    user = {
        "id": str(student["_id"]),
        "name": student.get("name"),
        "username": student["username"],
        "email": student["email"],
        "role": student.get("role", "student"),
    }
    if student.get("name"):
        user["name"] = student["name"]
    if user["role"] == "student":
        user["gender"] = student.get("gender")
        if student.get("age_group"):
            user["age_group"] = student["age_group"]
    return user


@app.get("/api/users")
@require_role("admin")
def list_users():
    try:
        return jsonify({"users": [public_user(user) for user in student_store.list_users()]}), 200
    except PyMongoError:
        return jsonify({"error": "Could not load users."}), 503


@app.get("/api/users/<user_id>")
@require_auth
def get_user(user_id):
    if user_id != g.user_id and g.user_role != "admin":
        return jsonify({"error": "You do not have permission to view this user."}), 403

    try:
        student = student_store.find_by_id(user_id)
        if not student:
            return jsonify({"error": "User was not found."}), 404
        return jsonify({"user": public_user(student)}), 200
    except InvalidId:
        return jsonify({"error": "Invalid user ID."}), 400
    except PyMongoError:
        return jsonify({"error": "Could not load user details."}), 503


def update_user_profile(user_id):
    body = request.get_json(silent=True) or {}
    changes = {}
    try:
        target_user = student_store.find_by_id(user_id)
    except InvalidId:
        return jsonify({"error": "Invalid user ID."}), 400
    if not target_user:
        return jsonify({"error": "User was not found."}), 404

    if "name" in body:
        name = (body.get("name") or "").strip()
        if not name:
            return jsonify({"error": "Name cannot be empty."}), 400
        changes["name"] = name

    if "email" in body:
        email = (body.get("email") or "").strip().lower()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            return jsonify({"error": "Please provide a valid email address."}), 400
        changes["email"] = email

    if "gender" in body:
        gender = (body.get("gender") or "").strip()
        if target_user.get("role") != "student" or gender not in VALID_GENDERS:
            return jsonify({"error": "Invalid gender"}), 400
        changes["gender"] = gender

    if "age_group" in body:
        age_group = (body.get("age_group") or "").strip()
        if target_user.get("role") != "student" or age_group not in VALID_AGE_GROUPS:
            return jsonify({"error": "Invalid age group"}), 400
        changes["age_group"] = age_group

    forbidden = {"role", "password", "password_hash", "created_at", "_id"}
    if forbidden.intersection(body):
        return jsonify({"error": "Protected user fields cannot be changed."}), 400

    if not changes:
        return jsonify({"error": "At least one profile field is required."}), 400

    try:
        student_store.update_user(user_id, changes)
        return jsonify({"user": public_user(student_store.find_by_id(user_id))}), 200
    except DuplicateKeyError:
        return jsonify({"error": "That email address is already registered."}), 409
    except InvalidId:
        return jsonify({"error": "Invalid user ID."}), 400
    except PyMongoError:
        return jsonify({"error": "Could not update user profile."}), 503


@app.put("/api/users/<user_id>")
@require_auth
def update_user(user_id):
    if user_id != g.user_id and g.user_role != "admin":
        return jsonify({"error": "You do not have permission to update this user."}), 403
    return update_user_profile(user_id)


@app.put("/api/profile")
@require_auth
def update_profile():
    return update_user_profile(g.user_id)


@app.get("/api/profile")
@require_auth
def get_profile():
    return get_current_student()


@app.delete("/api/users/<user_id>")
@require_role("admin")
def delete_user(user_id):
    try:
        if not student_store.delete_user(user_id):
            return jsonify({"error": "User was not found."}), 404
        return jsonify({"message": "User deleted successfully."}), 200
    except InvalidId:
        return jsonify({"error": "Invalid user ID."}), 400
    except PyMongoError:
        return jsonify({"error": "Could not delete user."}), 503


@app.post("/api/users/admin")
@require_role("admin")
def create_admin():
    body = request.get_json(silent=True) or {}
    name = (body.get("name") or "").strip()
    username = (body.get("username") or "").strip().lower()
    email = (body.get("email") or "").strip().lower()
    password = body.get("password") or ""

    for field, value in (("Name", name), ("Email", email), ("Username", username), ("Password", password)):
        if not value:
            return jsonify({"error": f"{field} is required"}), 400
    if not re.fullmatch(r"[a-z0-9_]{3,30}", username):
        return jsonify({"error": "Invalid username"}), 400
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return jsonify({"error": "Please provide a valid email address."}), 400
    if len(password) < 8:
        return jsonify({"error": "Password must contain at least 8 characters."}), 400
    if "gender" in body or "age_group" in body:
        return jsonify({"error": "Admin accounts do not accept student fields."}), 400

    try:
        return jsonify({"message": "Admin created successfully.", "user": student_store.create_admin(name, username, email, password)}), 201
    except DuplicateKeyError:
        duplicate = "Email already exists" if student_store.find_by_email(email) else "Username already exists"
        return jsonify({"error": duplicate}), 409
    except PyMongoError:
        return jsonify({"error": "Could not create the admin account."}), 503


# ---------------------------------------------------
# General support chat
# ---------------------------------------------------
@app.post("/api/general-empathy-chat")
@require_auth
@rate_limit("general_chat", default_limit=30, window_seconds=60, env_var="RATELIMIT_CHAT_LIMIT")
def general_empathy_chat():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "A JSON object is required."}), 400

    message = body.get("message")
    if not isinstance(message, str):
        return jsonify({"error": "Please enter a message."}), 400
    message = message.strip()
    if not message:
        return jsonify({"error": "Please enter a message."}), 400
    if len(message) > 4000:
        return jsonify({"error": "Messages must be 4000 characters or fewer."}), 400

    history = body.get("history", [])
    if not isinstance(history, list) or len(history) > 20:
        return jsonify({"error": "Conversation history must contain at most 20 messages."}), 400
    for entry in history:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("role"), str)
            or entry["role"] not in {"user", "assistant"}
            or not isinstance(entry.get("content"), str)
            or not entry["content"].strip()
            or len(entry["content"]) > 4000
        ):
            return jsonify({
                "error": "Each history message must have a user or assistant role and non-empty content of 4000 characters or fewer."
            }), 400

    # Centralized Safety Gate: intercepts before any agent/LLM processing.
    student_id = g.student_id
    request_id = _extract_request_id(body)
    gate_payload, gate_status = _safety_gate().check_message(
        student_id,
        message,
        request_id=request_id,
        endpoint="/api/general-empathy-chat",
    )
    if gate_payload is not None:
        return jsonify(gate_payload), gate_status

    conv_id = body.get("conversation_id")
    conversation_id = conv_id.strip() if isinstance(conv_id, str) and conv_id.strip() else "default"

    state = orchestrator.state_manager.get_or_create_state(
        authenticated_student_id=student_id,
        conversation_id=conversation_id,
    )
    if not state.metadata.get("_preferences_hydrated") and learning_store is not None:
        orchestrator.state_manager.hydrate_conversation_preferences(state, learning_store)

    effective_history = list(history)
    if not effective_history and state.conversation_history:
        effective_history = [
            {"role": "user" if t.get("role") == "student" else t.get("role"), "content": t.get("content", "")}
            for t in state.conversation_history[-20:]
            if t.get("role") in {"user", "assistant", "student"} and str(t.get("content", "")).strip()
        ]
    elif not effective_history and conversation_id != "default":
        try:
            orchestrator.state_manager.hydrate_from_learning_store(
                state,
                learning_store,
                interaction_limit=20,
            )
            effective_history = [
                {"role": "user" if t.get("role") == "student" else t.get("role"), "content": t.get("content", "")}
                for t in state.conversation_history[-20:]
                if t.get("role") in {"user", "assistant", "student"} and str(t.get("content", "")).strip()
            ]
        except PyMongoError:
            effective_history = []

    try:
        from agents.prompts.general_empathy_prompts import (
            detect_language_signals,
            is_advice_resumed_requested,
            is_no_advice_requested,
        )

        if is_no_advice_requested(message):
            state.no_advice_requested = True
        elif is_advice_resumed_requested(message):
            state.no_advice_requested = False

        explicit_lang, detected_lang = detect_language_signals(message)
        state.update_language_preference(
            detected_language=detected_lang,
            explicit_language=explicit_lang,
            ui_language=_resolve_chat_language_preference(body),
        )
        state.interaction_mode = "general"
        raw_style = body.get("answer_style", "short")
        answer_style = raw_style if raw_style in {"short", "long"} else "short"
        state.answer_style = answer_style

        output = general_empathy_agent.execute(
            GeneralEmpathyInput(
                student_id=student_id,
                authenticated_student_id=student_id,
                current_message=message,
                conversation_history=effective_history,
                request_id=request_id.strip() if isinstance(request_id, str) else None,
                answer_style=answer_style,
                preferences={
                    "no_advice_requested": state.no_advice_requested,
                    "language": state.language_preference,
                    "answer_style": answer_style,
                },
                fallback_on_error=False,
            ),
            state=state,
        )
        state.add_turn_to_history("user", message)
        state.add_turn_to_history("assistant", output.response, extra={"active_agent": "general_empathy_agent"})
        try:
            try:
                learning_store.save_interaction(
                    student_id=student_id,
                    learning_context={
                        "student_question": message,
                        "detected_emotion": "unknown",
                        "status": "general_empathy",
                    },
                    educational_response=output.response,
                    learning_steps=[],
                    conversation_id=conversation_id,
                    conversation_state=state.to_persisted_conversation_state(),
                )
            except TypeError:
                learning_store.save_interaction(
                    student_id=student_id,
                    learning_context={
                        "student_question": message,
                        "detected_emotion": "unknown",
                        "status": "general_empathy",
                    },
                    educational_response=output.response,
                    learning_steps=[],
                    conversation_id=conversation_id,
                )
        except PyMongoError as save_err:
            app.logger.warning("Could not persist general empathy turn: %s", save_err)
        payload = output.to_frontend_dict()
        payload["conversation_id"] = conversation_id
        return jsonify(payload), 200
    except AgentExecutionError:
        app.logger.warning("General empathy-support response generation failed.")
        return jsonify({
            "error": "The empathy-support service is currently unavailable."
        }), 503


@app.post("/api/general-empathy-chat/recommendations")
@require_auth
@rate_limit("general_chat_recommendations", default_limit=30, window_seconds=60, env_var="RATELIMIT_RECOMMENDATIONS_LIMIT")
def general_empathy_recommendations():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "A JSON object is required."}), 400

    history = body.get("history", [])
    if not isinstance(history, list):
        return jsonify({"error": "Conversation history must be a list."}), 400
    if len(history) > 20:
        return jsonify({"error": "Conversation history must contain at most 20 messages."}), 400

    for entry in history:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("role"), str)
            or entry["role"] not in {"user", "assistant"}
            or not isinstance(entry.get("content"), str)
            or not entry["content"].strip()
            or len(entry["content"]) > 4000
        ):
            return jsonify({
                "error": "Each history message must have a user or assistant role and non-empty content of 4000 characters or fewer."
            }), 400

    student_id = g.student_id
    request_id = _extract_request_id(body)
    gate_payload, gate_status = _safety_gate().check_history(
        student_id,
        history,
        request_id=request_id,
        endpoint="/api/general-empathy-chat/recommendations",
    )
    if gate_payload is not None:
        return jsonify(gate_payload), gate_status

    # Generate recommendations using LearningRecommendationService
    conv_id = body.get("conversation_id")
    conversation_id = conv_id.strip() if isinstance(conv_id, str) and conv_id.strip() else None
    effective_history = list(history)
    if not effective_history and conversation_id:
        try:
            stored = learning_store.list_interactions(student_id, limit=20, conversation_id=conversation_id)
            for item in reversed(stored or []):
                if item.get("conversation_id") and item.get("conversation_id") != conversation_id:
                    continue
                if item.get("question"):
                    effective_history.append({"role": "user", "content": str(item["question"]).strip()})
                if item.get("response"):
                    effective_history.append({"role": "assistant", "content": str(item["response"]).strip()})
            effective_history = effective_history[-20:]
        except PyMongoError:
            effective_history = []

    try:
        recommendations_result = learning_recommendation_service.recommend(
            conversation_history=effective_history,
            student_id=student_id,
        )
        return jsonify(recommendations_result), 200
    except Exception:
        app.logger.exception("Failed to generate learning recommendations.")
        return jsonify({
            "error": "The learning recommendation service is currently unavailable."
        }), 503


# ---------------------------------------------------
# Student learning APIs
# ---------------------------------------------------
@app.get("/api/safety/status")
@require_auth
def safety_status():
    store, error = _safety_store_or_error()
    if error:
        return error
    try:
        return jsonify(_screening_status_response(store.get_status(g.student_id))), 200
    except PyMongoError:
        return jsonify({"error": "Could not load safety status."}), 503


@app.post("/api/safety/screening")
@require_auth
def submit_safety_screening():
    store, error = _safety_store_or_error()
    if error:
        return error
    try:
        current_status = store.get_status(g.student_id)
    except PyMongoError:
        return jsonify({"error": "Could not verify screening eligibility."}), 503
    if current_status.get("restriction_active"):
        return jsonify({
            **_screening_status_response(current_status),
            "error": "The screening becomes available after the 24-hour safety pause expires.",
        }), 423
    if not current_status.get("screening_required"):
        return jsonify({
            **_screening_status_response(current_status),
            "error": "A screening assessment is not currently required.",
        }), 409
    body = request.get_json(silent=True) or {}
    try:
        result = score_screening(body)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        assessment_store.save_rescreening(g.student_id, result)
        store.save_screening_result(g.student_id, result)
        status = store.get_status(g.student_id)
        payload = _screening_status_response(status)
        payload["screening_tier"] = result["tier"]
        payload["access_restored"] = False
        return jsonify(payload), 200
    except PyMongoError:
        return jsonify({"error": "Could not save the screening result."}), 503


@app.get("/api/safety/cases")
@require_role("admin")
def list_safety_cases():
    store, error = _safety_store_or_error()
    if error:
        return error
    include_resolved = request.args.get("include_resolved") == "true"
    try:
        cases = store.list_cases(include_resolved=include_resolved)
        for case in cases:
            sid = case["student_id"]
            if student_store is not None and getattr(student_store, "users", None) is not None:
                user_doc = student_store.users.find_one(
                    {"student_id": sid},
                    {"username": 1, "email": 1},
                )
                if user_doc:
                    case["username"] = user_doc.get("username")
            if getattr(assessment_store, "rescreenings", None) is not None:
                outcomes = list(
                    assessment_store.rescreenings.find(
                        {"student_id": sid},
                        {"tier": 1, "acute": 1, "created_at": 1, "_id": 0},
                    ).sort("created_at", -1)
                )
                case["screening_outcomes"] = outcomes
        support = support_payload()
        return jsonify({
            "cases": cases,
            "counsellor_contacts_configured": support["counsellor_contacts_configured"],
        }), 200
    except PyMongoError:
        return jsonify({"error": "Could not load safety cases."}), 503


@app.post("/api/safety/resolve/<student_id>")
@require_role("admin")
def resolve_safety_restriction(student_id):
    store, error = _safety_store_or_error()
    if error:
        return error
    body = request.get_json(silent=True) or {}
    notes = body.get("notes")
    if notes is not None and not isinstance(notes, str):
        return jsonify({"error": "Authorisation notes must be a string."}), 400
    authorised_by = getattr(g, "user_id", None) or "admin"
    try:
        status = store.resolve_restriction(
            student_id,
            authorised_by=authorised_by,
            notes=notes.strip() if isinstance(notes, str) and notes.strip() else None,
        )
        payload = _screening_status_response(status)
        payload["access_restored"] = True
        payload["resolved"] = True
        return jsonify(payload), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 409
    except PyMongoError:
        return jsonify({"error": "Could not resolve safety restriction."}), 503


@app.post("/api/learning-response")
@require_auth
@rate_limit("learning_chat", default_limit=30, window_seconds=60, env_var="RATELIMIT_CHAT_LIMIT")
def learning_response():
    body = request.get_json(silent=True) or {}
    question = (body.get("question") or "").strip()
    answer_style = body.get("answer_style", "short")
    if not isinstance(answer_style, str) or answer_style not in {"short", "long"}:
        return jsonify({"error": "Invalid answer style."}), 400

    if not question:
        return jsonify({
            "error": "Please enter a question."
        }), 400

    student_id = g.student_id
    request_id = _extract_request_id(body)
    gate_payload, gate_status = _safety_gate().check_message(
        student_id,
        question,
        request_id=request_id,
        endpoint="/api/learning-response",
    )
    if gate_payload is not None:
        return jsonify(gate_payload), gate_status

    raw_conv_id = body.get("conversation_id")
    conversation_id = (
        raw_conv_id.strip()
        if isinstance(raw_conv_id, str) and raw_conv_id.strip()
        else "default"
    )

    response_payload, status_code = orchestrator.orchestrate_turn(
        student_id=student_id,
        authenticated_student_id=student_id,
        message=question,
        answer_style=answer_style,
        conversation_id=conversation_id,
        request_id=body.get("request_id"),
        history=body.get("history"),
        personal_practice_context=body.get("personal_practice_context"),
        ui_language=_resolve_chat_language_preference(body),
    )
    return jsonify(response_payload), status_code


@app.get("/api/learning-history")
@require_auth
def learning_history():
    conversation_id = request.args.get("conversation_id")
    if isinstance(conversation_id, str):
        conversation_id = conversation_id.strip() or None
    try:
        return jsonify({
            "interactions": learning_store.list_interactions(
                g.student_id,
                conversation_id=conversation_id,
            ),
        }), 200
    except PyMongoError:
        return jsonify({
            "error": "Could not load learning history."
        }), 503


@app.post("/api/conversations")
@require_auth
def create_conversation():
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        return jsonify({"error": "A JSON object is required."}), 400
    conversation_id = body.get("conversation_id")
    if conversation_id is not None and (not isinstance(conversation_id, str) or len(conversation_id.strip()) > 128):
        return jsonify({"error": "Invalid conversation_id."}), 400
    title = body.get("title") or "New Chat"
    if not isinstance(title, str):
        title = "New Chat"
    mode = body.get("mode") or "unified"
    if not isinstance(mode, str):
        mode = "unified"
    try:
        conversation = learning_store.create_conversation(
            g.student_id,
            conversation_id=conversation_id,
            title=title[:120],
            mode=mode[:40],
        )
        return jsonify({"conversation": conversation, "conversation_id": conversation["conversation_id"]}), 201
    except PyMongoError:
        return jsonify({"error": "Could not create conversation."}), 503


@app.get("/api/conversations")
@require_auth
def list_conversations():
    try:
        return jsonify({
            "conversations": learning_store.list_conversations(g.student_id),
        }), 200
    except PyMongoError:
        return jsonify({"error": "Could not load conversations."}), 503


@app.get("/api/conversations/<conversation_id>")
@require_auth
def get_conversation(conversation_id):
    if not isinstance(conversation_id, str) or not conversation_id.strip():
        return jsonify({"error": "Conversation ID is required."}), 400
    try:
        data = learning_store.get_conversation(g.student_id, conversation_id.strip())
        if data is None:
            return jsonify({"error": "Conversation not found."}), 404
        if isinstance(data, dict) and isinstance(data.get("conversation"), dict):
            for internal_key in ("pending_practice_check", "pending_reflection", "last_completed_assessment"):
                data["conversation"].pop(internal_key, None)
        return jsonify(data), 200
    except PyMongoError:
        return jsonify({"error": "Could not load conversation."}), 503


@app.delete("/api/conversations/<conversation_id>")
@require_auth
def delete_conversation(conversation_id):
    if not isinstance(conversation_id, str) or not conversation_id.strip():
        return jsonify({"error": "Conversation ID is required."}), 400
    conv_id = conversation_id.strip()
    try:
        deleted = learning_store.delete_conversation(g.student_id, conv_id)
        if hasattr(orchestrator, "state_manager") and hasattr(orchestrator.state_manager, "delete_state"):
            orchestrator.state_manager.delete_state(g.student_id, conv_id)
        if not deleted:
            return jsonify({"error": "Conversation not found."}), 404
        return jsonify({"deleted": True, "conversation_id": conv_id}), 200
    except PyMongoError:
        return jsonify({"error": "Could not delete conversation."}), 503


@app.get("/api/progress/<skill_id>")
@require_auth
def student_progress(skill_id):
    student_id = g.student_id

    try:
        progress = learning_store.get_progress(student_id, skill_id)

        calculated = progress_service.calculate([progress])
        skill = next(
            (item for item in calculated["skills"] if item["skill_id"] == skill_id),
            None,
        )
        verified_completed_ids = {
            objective["objective_id"]
            for objective in (skill or {}).get("objectives", [])
            if objective["completed"]
        }
        progress["next_recommended_learning_objective"] = (
            next_uncompleted_objective(skill_id, verified_completed_ids)
        )
        return jsonify({
            **progress,
            "skill": skill,
            "objectives": skill["objectives"] if skill else [],
        }), 200

    except PyMongoError:
        return jsonify({
            "error": "Could not load student progress."
        }), 503


def _grade_quiz_answers(questions, raw_answers):
    """Grade quiz answers server-side against curriculum question answer keys."""
    correct_count = 0
    total_questions = len(questions)
    for index, question in enumerate(questions):
        if not isinstance(question, dict):
            continue
        expected = (
            question.get("answer")
            if question.get("answer") is not None
            else question.get("correct_answer")
            if question.get("correct_answer") is not None
            else question.get("correctAnswer")
        )
        if expected is None:
            continue
        if isinstance(raw_answers, dict):
            q_id = question.get("question_id")
            if q_id is not None and q_id in raw_answers:
                student_answer = raw_answers.get(q_id)
            elif str(index) in raw_answers:
                student_answer = raw_answers.get(str(index))
            else:
                student_answer = raw_answers.get(index)
        else:
            student_answer = raw_answers[index] if index < len(raw_answers) else None

        if isinstance(student_answer, str) and isinstance(expected, str):
            if student_answer.strip() == expected.strip():
                correct_count += 1
        elif student_answer == expected:
            correct_count += 1

    score = round((correct_count / total_questions) * 100) if total_questions else 0
    return correct_count, total_questions, score


def _extract_activity_reflection_text(body):
    """Extract free-text reflection strings from /api/progress/item-complete without scanning structured answers."""
    if not isinstance(body, dict):
        return ""
    texts = []
    for key in ("reflection_text", "reflection"):
        val = body.get(key)
        if isinstance(val, str) and val.strip():
            texts.append(val.strip())
    responses = body.get("reflection_responses")
    if isinstance(responses, list):
        for entry in responses:
            if isinstance(entry, str) and entry.strip():
                texts.append(entry.strip())
    elif isinstance(responses, dict):
        for entry in responses.values():
            if isinstance(entry, str) and entry.strip():
                texts.append(entry.strip())
    return "\n".join(texts).strip()


def _extract_completion_text_for_safety(body):
    texts = [_extract_activity_reflection_text(body)]
    evidence = body.get("completion_evidence") if isinstance(body, dict) else None
    payload = evidence.get("payload") if isinstance(evidence, dict) else None

    def collect(value):
        if isinstance(value, str) and value.strip():
            texts.append(value.strip())
        elif isinstance(value, dict):
            for entry in value.values():
                collect(entry)
        elif isinstance(value, list):
            for entry in value:
                collect(entry)

    collect(payload)
    return "\n".join(dict.fromkeys(text for text in texts if text)).strip()


def _reflection_answer_fingerprint(answer):
    normalized = " ".join(str(answer or "").casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _is_grounding_practice(item):
    if not isinstance(item, dict):
        return False
    category = str(item.get("category") or "").strip().lower()
    mode = str(item.get("activity_mode") or "").strip().lower()
    return category == "grounding_practice" or mode == "guided_practice_steps"


def _is_personal_practice(item):
    if not isinstance(item, dict):
        return False
    if _is_grounding_practice(item):
        return True
    display_category = str(item.get("display_category") or "").strip().lower()
    item_type = str(item.get("type") or "").strip().lower()
    category = str(item.get("category") or "").strip().lower()
    mode = str(item.get("activity_mode") or "").strip().lower()
    return (
        display_category == "personal practice"
        or item_type == "practice"
        or category in {"grounding_practice", "grounding", "practice"}
        or mode in {"guided_practice_steps", "naikan_practice"}
    )


def _is_reflective_activity(item):
    if not isinstance(item, dict) or _is_grounding_practice(item):
        return False
    item_type = str(item.get("type") or "").strip().lower()
    renderer_type = str(item.get("renderer_type") or "").strip().lower()
    mode = str(item.get("activity_mode") or "").strip().lower()
    if mode in {
        "guided_practice_steps",
        "structured_prompts",
        "scenario_choice",
        "multiple_choice",
        "multi_bucket_drag_drop",
        "interactive_html",
    }:
        return False
    interaction_type = str(item.get("interaction_type") or "").strip().lower()
    return (
        item_type == "reflection"
        or renderer_type == "reflection_text"
        or interaction_type in {"reflective", "combined"}
    )


def _verified_reflection_result(assessment_result, skill_id, objective_id, item_id, reflection_text):
    if not isinstance(assessment_result, dict):
        return False
    metadata = assessment_result.get("metadata")
    return (
        assessment_result.get("verified") is True
        and assessment_result.get("outcome") == "reflective_acknowledged"
        and assessment_result.get("objective_completed") is False
        and assessment_result.get("objective_completion_eligible") is False
        and assessment_result.get("item_id") == item_id
        and assessment_result.get("objective_id") == objective_id
        and isinstance(metadata, dict)
        and metadata.get("submission_type") == "reflection"
        and metadata.get("skill_id") == skill_id
        and metadata.get("answer_fingerprint")
        == _reflection_answer_fingerprint(reflection_text)
    )


@app.post("/api/progress/item-complete")
@require_auth
def complete_learning_item():
    body = request.get_json(silent=True) or {}
    skill_value = (
        body.get("skill_id")
        or body.get("skillId")
        or body.get("chapter_id")
        or body.get("chapterId")
    )
    item_value = (
        body.get("item_id")
        or body.get("itemId")
        or body.get("activity_id")
        or body.get("activityId")
        or body.get("video_id")
        or body.get("videoId")
        or body.get("quiz_id")
        or body.get("quizId")
    )
    skill_id = str(skill_value).strip() if skill_value is not None else ""
    item_id = str(item_value).strip() if item_value is not None else ""
    skill_id, item_id = resolve_legacy_progress_ids(skill_id, item_id)
    quiz_score = body.get("quiz_score")
    source = str(body.get("source") or "skills_page").strip().lower()
    requested_item_type = str(body.get("item_type") or "").strip().lower()
    app.logger.info(
        "progress item-complete request student_id=%s skill_id=%s item_id=%s item_type=%s source=%s has_completion_evidence=%s",
        g.student_id,
        skill_id,
        item_id,
        body.get("item_type"),
        source,
        isinstance(body.get("completion_evidence"), dict),
    )
    if source not in {"skills_page", "chatbot", "activity_preview"}:
        return jsonify({
            "error": "source must be skills_page, chatbot, or activity_preview.",
            "completed": False,
        }), 400
    requested_student_id = body.get("student_id")
    if requested_student_id is not None and str(requested_student_id) != g.student_id:
        return jsonify({
            "error": "student_id does not match the authenticated student.",
            "completed": False,
        }), 403
    if source == "activity_preview" and (not skill_id or not item_id):
        return jsonify({
            "error": "activity_preview completion requires assigned skill_id and item_id values.",
            "completed": False,
        }), 400

    if not skill_id and item_id:
        matching_chapters = [
            chapter
            for chapter in progress_service.structure.get("chapters", [])
            if any(
                item.get("item_id") == item_id
                for objective in chapter.get("objectives", [])
                for item in objective.get("items", [])
            )
            or (
                isinstance(chapter.get("quiz") or chapter.get("final_quiz"), dict)
                and (chapter.get("quiz") or chapter.get("final_quiz")).get("item_id") == item_id
            )
        ]
        if len(matching_chapters) == 1:
            skill_id = matching_chapters[0].get("chapter_id", "")

    chapter = next(
        (
            chapter
            for chapter in progress_service.structure.get("chapters", [])
            if chapter.get("chapter_id") == skill_id
        ),
        None,
    )
    assigned_item = next(
        (
            item
            for objective in (chapter or {}).get("objectives", [])
            for item in objective.get("items", [])
            if item.get("item_id") == item_id
        ),
        None,
    )
    assigned_objective = next(
        (
            objective
            for objective in (chapter or {}).get("objectives", [])
            if any(item.get("item_id") == item_id for item in objective.get("items", []))
        ),
        None,
    )
    is_skill_quiz = False
    if chapter and assigned_item is None:
        skill_quiz = chapter.get("quiz") or chapter.get("final_quiz")
        if isinstance(skill_quiz, dict) and skill_quiz.get("item_id") == item_id:
            assigned_item = skill_quiz
            is_skill_quiz = True

    if not chapter or not assigned_item:
        app.logger.warning(
            "progress item-complete rejected student_id=%s skill_id=%s item_id=%s",
            g.student_id,
            skill_id,
            item_id,
        )
        return jsonify({
            "error": "A valid assigned skill_id and item_id are required.",
            "received_skill_id": skill_id,
            "received_item_id": item_id,
            "completed": False,
        }), 400

    requested_objective_id = body.get("objective_id")
    if (
        requested_objective_id is not None
        and requested_objective_id != (assigned_objective or {}).get("objective_id")
    ):
        return jsonify({
            "error": "objective_id does not match the assigned curriculum item.",
            "completed": False,
        }), 400

    assigned_item_type = str(assigned_item.get("type") or "").lower()
    if assigned_item_type == "practice":
        assigned_item_type = "activity"
    if assigned_item_type == "assessment":
        assigned_item_type = "quiz"
    if requested_item_type and requested_item_type == "practice":
        requested_item_type = "activity"
    if requested_item_type == "assessment":
        requested_item_type = "quiz"
    if requested_item_type in {"learning_content", "content"}:
        requested_item_type = "text"
    if requested_item_type and requested_item_type != assigned_item_type:
        return jsonify({
            "error": "item_type does not match the assigned curriculum item.",
            "received_item_type": requested_item_type,
            "assigned_item_type": assigned_item_type,
            "completed": False,
        }), 400

    is_quiz = assigned_item_type == "quiz"
    evidence_policy = ProgressService.completion_evidence_policy(assigned_item)
    quiz_correct = None
    quiz_total = None
    quiz_score = None
    completion_evidence = body.get("completion_evidence")
    raw_answers = None
    if is_quiz:
        if isinstance(completion_evidence, dict):
            evidence_payload = completion_evidence.get("payload")
            if not isinstance(evidence_payload, dict):
                evidence_payload = {}
            raw_answers = evidence_payload.get("answers")
        else:
            raw_answers = body.get("answers")
            if raw_answers is None:
                raw_answers = body.get("quiz_answers")
        if raw_answers is None:
            return jsonify({
                "error": "Quiz answers are required for server-side grading.",
                "completed": False,
            }), 422
    elif body.get("quiz_score") is not None:
        return jsonify({
            "error": "Client-supplied scores cannot verify item completion.",
            "completed": False,
        }), 422

    # Check restrictions before any assessment or progress mutation, including non-text activities.
    reflection_text = _extract_activity_reflection_text(body)
    gate_payload, gate_status = _safety_gate().check_message(
        g.student_id,
        _extract_completion_text_for_safety(body),
        request_id=_extract_request_id(body),
        endpoint="/api/progress/item-complete",
    )
    if gate_payload is not None:
        gate_response = dict(gate_payload)
        gate_response["completed"] = False
        return jsonify(gate_response), gate_status

    requires_reflection_assessment = _is_reflective_activity(assigned_item)
    is_personal_practice = _is_personal_practice(assigned_item)
    explicit_reattempt = bool(
        body.get("reattempt") is True
        or body.get("is_reattempt") is True
        or body.get("repeat") is True
    )
    if not requires_reflection_assessment and not is_quiz:
        try:
            current_progress = learning_store.get_progress(g.student_id, skill_id)
        except PyMongoError:
            return jsonify({
                "error": "Could not load student progress.",
                "completed": False,
            }), 503
        if item_id in current_progress.get("completed_item_ids", []) and not (
            is_personal_practice and (explicit_reattempt or isinstance(completion_evidence, dict))
        ):
            return jsonify({
                **current_progress,
                "completed": True,
                "already_completed": True,
            }), 200

    assessment_result = None
    assessment_interaction_id = None
    if requires_reflection_assessment:
        if not reflection_text:
            return jsonify({
                "error": "A reflection response is required before completing this activity.",
                "assessment_status": "assessment_not_verified",
                "completed": False,
            }), 422

        supplied_receipt_id = body.get("assessment_interaction_id")
        if source == "chatbot" and (
            not isinstance(supplied_receipt_id, str)
            or not supplied_receipt_id.strip()
        ):
            return jsonify({
                "error": "A verified reflection assessment is required before completing this activity.",
                "assessment_status": "assessment_not_verified",
                "completed": False,
            }), 422

        try:
            if isinstance(supplied_receipt_id, str) and supplied_receipt_id.strip():
                assessment_interaction_id = supplied_receipt_id.strip()
                assessment_interaction = learning_store.get_interaction(
                    g.student_id,
                    assessment_interaction_id,
                )
            elif source != "chatbot":
                fingerprint = _reflection_answer_fingerprint(reflection_text)
                assessment_interaction = learning_store.get_reflection_assessment_receipt(
                    g.student_id,
                    skill_id,
                    (assigned_objective or {}).get("objective_id"),
                    item_id,
                    fingerprint,
                )
                if isinstance(assessment_interaction, dict):
                    assessment_interaction_id = str(assessment_interaction.get("_id") or "")
            else:
                assessment_interaction = None
        except PyMongoError as err:
            app.logger.error("Could not load reflection assessment receipt: %s", err)
            return jsonify({
                "error": "Could not verify the reflection assessment. Please retry.",
                "completed": False,
            }), 503

        if assessment_interaction is not None:
            assessment_result = assessment_interaction.get("assessment_result")
            if not _verified_reflection_result(
                assessment_result,
                skill_id,
                (assigned_objective or {}).get("objective_id"),
                item_id,
                reflection_text,
            ):
                return jsonify({
                    "error": "The reflection assessment does not match this activity or response.",
                    "assessment_status": "assessment_not_verified",
                    "completed": False,
                }), 422
            assessment_interaction_id = assessment_interaction_id or str(
                assessment_interaction.get("_id") or ""
            )
        elif source == "chatbot":
            return jsonify({
                "error": "The reflection assessment could not be found.",
                "assessment_status": "assessment_not_verified",
                "completed": False,
            }), 422
        else:
            try:
                assessment_output = orchestrator.assessment_agent.execute(
                    AssessmentInput(
                        student_id=g.student_id,
                        authenticated_student_id=g.student_id,
                        submission_type="reflection",
                        student_answer=reflection_text,
                        objective_id=(assigned_objective or {}).get("objective_id", ""),
                        skill_id=skill_id,
                        item_id=item_id,
                        item_type=assigned_item_type,
                        question=(
                            assigned_item.get("question")
                            or assigned_item.get("prompt")
                            or assigned_item.get("content")
                            or assigned_item.get("title")
                            or ""
                        ),
                        commit_progress=False,
                    )
                )
                assessment_result = assessment_output.to_dict()
            except (AgentExecutionError, ToolError) as err:
                app.logger.error("Reflection assessment failed for item %s: %s", item_id, err)
                return jsonify({
                    "error": "The reflection could not be assessed. Please retry.",
                    "assessment_status": "assessment_unavailable",
                    "completed": False,
                }), 503

            assessment_metadata = dict(assessment_result.get("metadata") or {})
            assessment_metadata.update({
                "submission_type": "reflection",
                "skill_id": skill_id,
                "answer_fingerprint": _reflection_answer_fingerprint(reflection_text),
            })
            assessment_result.update({
                "item_id": item_id,
                "objective_id": (assigned_objective or {}).get("objective_id"),
                "objective_completed": False,
                "objective_completion_eligible": False,
                "metadata": assessment_metadata,
            })
            if not _verified_reflection_result(
                assessment_result,
                skill_id,
                (assigned_objective or {}).get("objective_id"),
                item_id,
                reflection_text,
            ):
                return jsonify({
                    "error": assessment_result.get("feedback")
                    or "The reflection was not accepted. Please revise it and try again.",
                    "assessment_status": "assessment_rejected",
                    "assessment": assessment_result,
                    "completed": False,
                }), 422

            try:
                assessment_interaction_id = learning_store.save_reflection_assessment_receipt(
                    student_id=g.student_id,
                    skill_id=skill_id,
                    objective_id=(assigned_objective or {}).get("objective_id"),
                    item_id=item_id,
                    answer=reflection_text,
                    answer_fingerprint=_reflection_answer_fingerprint(reflection_text),
                    assessment_result=assessment_result,
                    source=source,
                )
            except PyMongoError as err:
                app.logger.error("Could not persist verified reflection assessment: %s", err)
                return jsonify({
                    "error": "The verified reflection could not be saved. Please retry.",
                    "assessment_status": "assessment_persistence_failed",
                    "assessment": assessment_result,
                    "completed": False,
                }), 503

    completion_evidence_summary = None
    if evidence_policy != "reflection_receipt":
        if is_quiz and not isinstance(completion_evidence, dict):
            completion_evidence = {
                "version": ProgressService.COMPLETION_EVIDENCE_VERSION,
                "kind": "quiz_answers",
                "payload": {"answers": raw_answers},
            }
        elif (
            completion_evidence is None
            and _is_grounding_practice(assigned_item)
            and assigned_item.get("optional") is True
            and assigned_item.get("required") is not True
            and evidence_policy == "interactive"
        ):
            prompts = assigned_item.get("prompts") or []
            if prompts and reflection_text:
                payload = {
                    "completed": True,
                    "responses": {
                        str(index): reflection_text
                        for index in range(len(prompts))
                    },
                }
            elif not prompts:
                payload = {"completed": True}
            else:
                payload = {}
            completion_evidence = {
                "version": ProgressService.COMPLETION_EVIDENCE_VERSION,
                "kind": "interactive",
                "payload": payload,
            }
        try:
            completion_evidence_summary = ProgressService.validate_completion_evidence(
                assigned_item,
                completion_evidence,
            )
        except CompletionEvidenceError as err:
            return jsonify({
                "error": str(err),
                "error_code": "completion_evidence_invalid",
                "completed": False,
            }), 422

        if is_quiz:
            quiz_correct = completion_evidence_summary["correct"]
            quiz_total = completion_evidence_summary["total"]
            quiz_score = completion_evidence_summary["score"]
    else:
        completion_evidence = {
            "version": ProgressService.COMPLETION_EVIDENCE_VERSION,
            "kind": "reflection_receipt",
            "payload": {
                "assessment_interaction_id": assessment_interaction_id,
                "reflection_text": reflection_text,
            },
        }
        try:
            completion_evidence_summary = ProgressService.validate_completion_evidence(
                assigned_item,
                completion_evidence,
                student_id=g.student_id,
                skill_id=skill_id,
                objective_id=(assigned_objective or {}).get("objective_id"),
                item_id=item_id,
                learning_store=learning_store,
            )
        except CompletionEvidenceError as err:
            return jsonify({
                "error": str(err),
                "assessment_status": "assessment_not_verified",
                "completed": False,
            }), 422

    try:
        objective_id = (assigned_objective or {}).get("objective_id")
        requirements = (
            progress_service.completion_requirements(assigned_objective)
            if assigned_objective
            else {"activity_item_ids": [], "quiz_passing_scores": {}}
        )
        passing_score = (
            progress_service.effective_quiz_passing_score(assigned_item.get("passing_score"))
            if is_skill_quiz
            else requirements["quiz_passing_scores"].get(item_id)
        )
        current = learning_store.get_progress(g.student_id, skill_id)

        if is_skill_quiz:
            pre_calc = progress_service.calculate([current])
            pre_skill = next(
                (s for s in pre_calc["skills"] if s["skill_id"] == skill_id),
                None,
            )
            if not (pre_skill and pre_skill.get("final_quiz", {}).get("unlocked")):
                return jsonify({
                    "error": "Complete all required learning objectives in this skill before taking the quiz.",
                    "completed": False,
                }), 403

        existing_reflections = (
            current.get("reflections")
            if isinstance(current.get("reflections"), dict)
            else {}
        )
        existing_practice_responses = (
            current.get("practice_responses")
            if isinstance(current.get("practice_responses"), dict)
            else {}
        )
        was_already_completed = item_id in current.get("completed_item_ids", [])
        is_reflection_reattempt = bool(
            requires_reflection_assessment
            and (
                explicit_reattempt
                or was_already_completed
                or bool(str(existing_reflections.get(item_id) or "").strip())
            )
        )
        is_practice_reattempt = bool(
            (not requires_reflection_assessment)
            and (not is_quiz)
            and is_personal_practice
            and (
                explicit_reattempt
                or was_already_completed
                or bool(existing_practice_responses.get(item_id))
            )
        )
        is_reattempt = is_reflection_reattempt or is_practice_reattempt

        if is_quiz and quiz_score < passing_score:
            progress = learning_store.record_quiz_attempt(
                g.student_id,
                skill_id,
                item_id,
                quiz_score,
                objective_id=objective_id,
                source=source,
            )
            attempt_passed = False
        elif is_reflection_reattempt:
            if hasattr(learning_store, "record_reflection_reattempt"):
                progress = learning_store.record_reflection_reattempt(
                    g.student_id,
                    skill_id,
                    item_id,
                    reflection_text=reflection_text,
                    objective_id=objective_id,
                    source=source,
                )
            else:
                progress = dict(current)
                if reflection_text:
                    reflections_copy = dict(existing_reflections)
                    reflections_copy[item_id] = reflection_text
                    progress["reflections"] = reflections_copy
            attempt_passed = None
        elif is_practice_reattempt:
            practice_payload = (
                completion_evidence.get("payload")
                if isinstance(completion_evidence, dict) and isinstance(completion_evidence.get("payload"), dict)
                else ({"reflection": reflection_text} if reflection_text else None)
            )
            if hasattr(learning_store, "record_practice_reattempt"):
                progress = learning_store.record_practice_reattempt(
                    g.student_id,
                    skill_id,
                    item_id,
                    practice_response=practice_payload,
                    objective_id=objective_id,
                    source=source,
                )
            else:
                progress = dict(current)
                if practice_payload is not None:
                    practices_copy = dict(existing_practice_responses)
                    practices_copy[item_id] = practice_payload
                    progress["practice_responses"] = practices_copy
            attempt_passed = None
        else:
            completed_item_ids = set(current.get("completed_item_ids", []))
            completed_item_ids.add(item_id)
            quiz_scores = dict(current.get("quiz_scores", {}))
            if is_quiz:
                previous_score = quiz_scores.get(item_id)
                if isinstance(previous_score, (int, float)) and not isinstance(
                    previous_score, bool
                ):
                    quiz_scores[item_id] = max(previous_score, quiz_score)
                else:
                    quiz_scores[item_id] = quiz_score
            current_state = (
                progress_service.completion_state(
                    assigned_objective,
                    completed_item_ids,
                    quiz_scores,
                )
                if assigned_objective
                else {"completed": False}
            )
            completed_objective_ids = set(
                current.get("completed_objective_ids", [])
            )
            if assigned_objective and current_state["completed"]:
                completed_objective_ids.add(objective_id)
            next_objective = next_uncompleted_objective(
                skill_id,
                completed_objective_ids,
            )
            progress = learning_store.complete_item(
                g.student_id,
                skill_id,
                item_id,
                objective_id=objective_id,
                next_objective=next_objective,
                objective_completion_requirements=requirements if assigned_objective else None,
                quiz_score=quiz_score,
                source=source,
                reflection_text=reflection_text or None,
                completion_evidence=completion_evidence_summary,
            )
            attempt_passed = True if is_quiz else None

        calculated = progress_service.calculate([progress])
        skill_summary = next(
            (
                item for item in calculated["skills"]
                if item["skill_id"] == skill_id
            ),
            None,
        )
        objective_summary = next(
            (
                item for item in (skill_summary or {}).get("objectives", [])
                if item["objective_id"] == objective_id
            ),
            None,
        )
        verified_completed_ids = {
            item["objective_id"]
            for item in (skill_summary or {}).get("objectives", [])
            if item["completed"]
        }
        next_objective = next_uncompleted_objective(
            skill_id,
            verified_completed_ids,
        )
        if not is_reattempt:
            progress["next_recommended_learning_objective"] = next_objective
        app.logger.info(
            "progress item-complete persisted student_id=%s skill_id=%s item_id=%s source=%s completed_item_ids=%s",
            g.student_id,
            skill_id,
            item_id,
            source,
            progress.get("completed_item_ids"),
        )
        missing_conditions = []
        if objective_summary and not objective_summary["activity_completed"]:
            missing_conditions.append("activity")
        if objective_summary and not objective_summary["quiz_passed"]:
            missing_conditions.append("quiz")
        missing_completion_items = []
        if objective_summary and assigned_objective:
            missing_ids = set(
                objective_summary["missing_required_item_ids"]
            )
            missing_completion_items = [
                {
                    "item_id": item.get("item_id"),
                    "type": (
                        "activity"
                        if str(item.get("type") or "").lower() == "practice"
                        else str(item.get("type") or "").lower()
                    ),
                    "title": item.get("title") or item.get("item_id"),
                }
                for item in assigned_objective.get("items", [])
                if item.get("item_id") in missing_ids
            ]
        return jsonify({
            **progress,
            "completed": (
                attempt_passed
                if is_quiz
                else (was_already_completed if is_reattempt else True)
            ),
            "reattempt": is_reattempt,
            "already_completed": was_already_completed,
            "reflection_saved": bool(requires_reflection_assessment and reflection_text),
            "practice_saved": bool(is_practice_reattempt),
            "assessment_status": (
                "assessment_evaluated" if requires_reflection_assessment else "not_required"
            ),
            "assessment": assessment_result,
            "assessment_interaction_id": assessment_interaction_id,
            "quiz_passed": bool(
                (skill_summary and skill_summary.get("final_quiz", {}).get("passed"))
                if is_skill_quiz
                else (objective_summary and objective_summary["quiz_passed"])
            ),
            "quiz_attempt_passed": attempt_passed,
            "passing_score": passing_score,
            **({"quiz_score": quiz_score, "score": quiz_score, "quiz_correct": quiz_correct, "quiz_total": quiz_total} if is_quiz else {}),
            "skill_completed": bool(skill_summary and skill_summary.get("completed")),
            "final_quiz": skill_summary.get("final_quiz") if skill_summary else None,
            "objective_completed": bool(
                objective_summary and objective_summary["completed"]
            ),
            "completed_objective": (
                {
                    "id": objective_id,
                    "title": assigned_objective.get("title", ""),
                }
                if objective_summary and objective_summary["completed"]
                else None
            ),
            "next_incomplete_objective": next_objective,
            "missing_completion_conditions": missing_conditions,
            "missing_completion_items": missing_completion_items,
        }), 200
    except PyMongoError:
        return jsonify({
            "error": "Could not update student progress.",
            "completed": False,
            "assessment_status": (
                "assessment_evaluated" if requires_reflection_assessment else "not_required"
            ),
            "assessment": assessment_result,
            "assessment_interaction_id": assessment_interaction_id,
        }), 503


@app.get("/api/progress")
@require_auth
def all_student_progress():
    try:
        progress = learning_store.get_all_progress(g.student_id)
        return jsonify(progress_service.calculate(progress)), 200
    except PyMongoError:
        return jsonify({
            "error": "Could not load student progress."
        }), 503


@app.get("/api/progress/structure")
@require_auth
def progress_structure():
    try:
        structure = progress_service.decorate_completion_policies(
            progress_service.get_structure()
        )
        return jsonify(sanitize_student_payload(structure)), 200
    except Exception:
        return jsonify({
            "error": "Could not load progress structure."
        }), 500


def _legacy_complete_objective(objective_id, student_id, body):
    skill_id = (body.get("skill_id") or "").strip()
    chapter = next(
        (
            chapter
            for chapter in progress_service.structure.get("chapters", [])
            if chapter.get("chapter_id") == skill_id
        ),
        None,
    )
    objective = next(
        (
            objective
            for objective in (chapter or {}).get("objectives", [])
            if objective.get("objective_id") == objective_id
        ),
        None,
    )

    if not skill_id or not objective:
        return jsonify({
            "error": "A valid skill_id and learning objective are required."
        }), 400

    try:
        current = learning_store.get_progress(student_id, skill_id)

        state = progress_service.completion_state(
            objective,
            current.get("completed_item_ids", []),
            current.get("quiz_scores", {}),
        )
        can_complete = state["completed"]
        if not can_complete:
            missing_conditions = []
            if not state["activity_completed"]:
                missing_conditions.append("activity")
            if not state["quiz_passed"]:
                missing_conditions.append("quiz")
            if "activity" in missing_conditions:
                completion_error = (
                    "Complete the objective's required activities before completing this objective."
                )
            else:
                completion_error = "Pass the required quiz before completing this objective."
            return jsonify({
                "error": completion_error,
                "completed": False,
                "objective_id": objective_id,
                "required_item_ids": state["required_item_ids"],
                "completed_item_ids": sorted(
                    set(current.get("completed_item_ids", []))
                    & set(state["required_item_ids"])
                ),
                "missing_item_ids": state["missing_required_item_ids"],
                "missing_completion_conditions": missing_conditions,
            }), 422

        calculated = progress_service.calculate([current])
        skill_summary = next(
            (
                item for item in calculated["skills"]
                if item["skill_id"] == skill_id
            ),
            None,
        )
        completed = {
            item["objective_id"]
            for item in (skill_summary or {}).get("objectives", [])
            if item["completed"]
        }
        completed.add(objective_id)
        objective_record = {
            "id": objective["objective_id"],
            "title": objective.get("title", ""),
            "content": objective.get("content", ""),
        }

        progress = learning_store.complete_objective(
            student_id,
            skill_id,
            objective_record,
            next_uncompleted_objective(skill_id, completed),
        )

        return jsonify(progress), 200

    except PyMongoError:
        return jsonify({
            "error": "Could not update student progress."
        }), 503


@app.post("/api/objectives/<objective_id>/complete")
@require_auth
def complete_objective(objective_id):
    student_id = g.student_id
    body = request.get_json(silent=True) or {}

    safety_message = "\n".join(
        value.strip()
        for value in (
            body.get("message"),
            body.get("question"),
            body.get("student_answer"),
            body.get("quick_check_answer"),
            body.get("reflection_text"),
            body.get("reflection"),
        )
        if isinstance(value, str) and value.strip()
    )
    gate_payload, gate_status = _safety_gate().check_message(
        student_id,
        safety_message,
        request_id=_extract_request_id(body),
        endpoint=f"/api/objectives/{objective_id}/complete",
    )
    if gate_payload is not None:
        return jsonify(gate_payload), gate_status

    enable_agent = os.getenv("ENABLE_AGENT_OBJECTIVE_COMPLETION", "false").lower() in {"true", "1", "yes"}
    if enable_agent:
        target_student_id = body.get("student_id") or student_id
        payload, status = orchestrator.complete_objective_http(
            student_id=target_student_id,
            authenticated_student_id=student_id,
            skill_id=body.get("skill_id"),
            objective_id=objective_id,
            body=body,
        )
        return jsonify(payload), status

    return _legacy_complete_objective(objective_id, student_id, body)


# ---------------------------------------------------
# Existing reviewer evaluation APIs
# ---------------------------------------------------

@app.post("/api/interactions/<interaction_id>/evaluation")
@require_role("admin")
def evaluate_interaction(interaction_id):
    body = request.get_json(silent=True) or {}

    required = [
        "correct_skill_selected",
        "activity_matches_emotion",
        "response_educationally_aligned",
    ]

    if any(not isinstance(body.get(field), bool) for field in required):
        return jsonify({
            "error": "Each evaluation criterion must be true or false."
        }), 400

    try:
        evaluation_id = learning_store.save_evaluation(
            interaction_id,
            g.current_user.get("username") or str(g.current_user["_id"]),
            body,
        )

        return jsonify({
            "evaluation_id": evaluation_id
        }), 201

    except InvalidId:
        return jsonify({
            "error": "Invalid interaction ID."
        }), 400

    except PyMongoError:
        return jsonify({
            "error": "Could not save the evaluation."
        }), 503


@app.get("/api/evaluations/summary")
@require_role("admin")
def evaluation_summary():
    try:
        return jsonify(learning_store.evaluation_summary()), 200

    except PyMongoError:
        return jsonify({
            "error": "Could not calculate the evaluation summary."
        }), 503


if __name__ == "__main__":
    is_debug = (
        os.getenv("FLASK_DEBUG", "false").lower() in {"true", "1", "yes"}
        or os.getenv("FLASK_ENV", "").lower() == "development"
    )
    port = int(os.getenv("PORT", 5000))
    # The Werkzeug reloader can close the listening socket while its serving
    # thread is still polling it on Windows, producing WinError 10038.
    app.run(host="0.0.0.0", port=port, debug=is_debug, use_reloader=False)