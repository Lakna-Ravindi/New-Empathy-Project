"""Hybrid semantic intent identification for UNESCO MGIEP SEEK curriculum.

Replaces keyword-map-first skill selection with:
1. Semantic retrieval across all 8 canonical SEEK skills, objectives, and content.
2. Objective-level candidate retrieval and ranking.
3. Contextual Gemini classification with strict canonical ID validation.
4. Confidence and ambiguity validation (clarification when genuinely ambiguous).
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

try:
    from google import genai
    from google.genai import types
except ImportError:  # pragma: no cover
    genai = None
    types = None

from agents.state import ALL_CANONICAL_OBJECTIVE_IDS, ALL_CANONICAL_SKILL_IDS
from knowledge.objective_mapper import CANONICAL_OBJECTIVE_IDS
from learning.semantic_search import rank_texts_semantically, semantic_search

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / "backend" / ".env")

_VALID_INTENT_TYPES = {
    "seek_learning",
    "general_empathy",
    "mixed_support_and_learning",
    "out_of_scope",
}

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
    "do", "does", "for", "from", "have", "how", "i", "if", "in", "is", "it",
    "its", "me", "my", "of", "on", "or", "should", "tell", "that", "the",
    "their", "them", "they", "this", "to", "us", "was", "we", "what", "when",
    "where", "which", "who", "why", "will", "with", "would", "you", "your",
    "about", "explain", "teach", "learn", "develop", "practice", "practise",
    "show", "understand",
}

_EMOTIONAL_SUPPORT_CUES = (
    "stressed", "stress", "anxious", "anxiety", "overwhelmed", "exhausted",
    "hopeless", "sad", "upset", "crying", "angry", "frustrated", "lonely",
    "scared", "nervous", "worried", "burnout", "burnt out", "depressed",
    "just want someone to listen", "someone to listen", "need to vent",
    "just want to vent", "no advice", "going through a difficult time",
    "going through a hard time", "having a hard time", "rough day", "bad day",
)

_EXPLICIT_LEARNING_CUES = (
    "what is", "what are", "what does", "how can i", "how do i", "how to",
    "teach me", "tell me about", "explain", "learn about", "want to learn",
    "learn", "practise", "practice", "develop", "cultivate", "define",
    "difference between", "meaning of", "concept of", "components of", "stages of",
)

# Canonical skill-level semantic anchors (derived from content_skills.json + SEEK curriculum)
_CANONICAL_OBJECTIVES_BY_SKILL: Dict[str, set[str]] = {
    skill_id: set(obj_map.values())
    for skill_id, obj_map in CANONICAL_OBJECTIVE_IDS.items()
}


_SINHALA_SINGLISH_SEEK_GLOSSARY: tuple[tuple[str, str], ...] = (
    # Skill 04 (Self-Compassion) Sinhala Unicode & Singlish
    ("ස්වයං අනුකම්පාව", "self compassion"),
    ("ආත්ම අනුකම්පාව", "self compassion"),
    ("ස්වයං කරුණාව", "self compassion"),
    ("swayang anukampawa", "self compassion"),
    ("swayan anukampawa", "self compassion"),
    ("athma anukampawa", "self compassion"),
    ("සිතිවිලි උගුල්", "thinking traps"),
    ("සිතුවිලි උගුල්", "thinking traps"),
    ("චින්තන උගුල්", "thinking traps"),
    ("sithiwili ugul", "thinking traps"),
    ("sithuvili ugul", "thinking traps"),
    ("පරිපූර්ණත්වය", "perfectionism"),
    ("paripurnathwaya", "perfectionism"),
    ("ලෝක ධර්ම", "eight worldly concerns"),
    ("අෂ්ට ලෝක ධර්ම", "eight worldly concerns"),
    ("loka dharma", "eight worldly concerns"),
    ("ashta loka dharma", "eight worldly concerns"),
    ("හීනමානය", "inferiority bias"),
    ("අධිමානය", "superiority bias"),
    ("පියවර තුන", "three steps to cultivate"),
    ("පියවර 3", "three steps to cultivate"),
    ("piyawara thuna", "three steps to cultivate"),
    ("වැදගත්කම", "importance"),
    ("wedagathkama", "importance"),
    ("පුහුණු", "practice tools"),
    ("පුරුදු", "practice tools"),
    ("puhunu", "practice tools"),
    # General SEEK Sinhala & Singlish curriculum terms
    ("කරුණාව", "compassion"),
    ("සහකම්පනය", "empathy"),
    ("සිහිකල්පනාව", "mindfulness"),
    ("සමාව", "forgiveness"),
    ("කෘතඥතාව", "gratitude"),
    ("අපක්ෂපාතී", "impartiality"),
    # Sinhala & Singlish question cues
    ("යනු කුමක්ද", "what is define"),
    ("කියන්නේ මොකක්ද", "what is define"),
    ("kiyanne mokakda", "what is define"),
    ("mokakda", "what is"),
    ("මොනවාද", "what are"),
    ("monawada", "what are"),
    ("කොහොමද", "how to practice"),
    ("kohomada", "how to practice"),
    ("ඇයි", "why important"),
    ("ගැන කියන්න", "tell me about"),
    ("gana kiyanna", "tell me about"),
    ("පැහැදිලි කරන්න", "explain"),
)


def expand_multilingual_seek_query(text: str) -> str:
    """Append canonical English SEEK terms when Sinhala or Singlish equivalents appear."""
    raw = (text or "").strip()
    if not raw:
        return ""
    lowered = raw.lower()
    expansions: list[str] = []
    for cue, english in _SINHALA_SINGLISH_SEEK_GLOSSARY:
        if cue in lowered and english not in expansions:
            expansions.append(english)
    if not expansions:
        return raw
    return f"{raw} {' '.join(expansions)}"


def _normalize(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s-]", " ", (text or "").lower())
    cleaned = cleaned.replace("-", " ")
    return " ".join(cleaned.split())


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _normalize(text).split()
        if len(tok) > 2 and tok not in _STOP_WORDS
    }


def _load_content_skills() -> List[Dict[str, Any]]:
    path = BASE_DIR / "output" / "content_skills.json"
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _build_canonical_profiles(
    content_skills: Optional[List[Dict[str, Any]]] = None,
    knowledge_base: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Build skill and objective semantic profiles from canonical curriculum data."""
    skills_data = content_skills if content_skills is not None else _load_content_skills()
    kb_nodes = knowledge_base or []

    # Group KB content snippets by (skill_id, objective_id)
    kb_snippets: Dict[Tuple[str, str], List[str]] = {}
    for node in kb_nodes:
        if not isinstance(node, dict) or node.get("type") not in {
            "content", "activity", "practice", "reflection", "assessment", "example", "video"
        }:
            continue
        s_id = node.get("skill_id")
        o_id = node.get("objective_id")
        if s_id and o_id:
            title = (node.get("title") or "").strip()
            content = (node.get("content") or "").strip()
            snippet = f"{title}: {content[:220]}" if title and content else (title or content[:220])
            if snippet:
                kb_snippets.setdefault((s_id, o_id), []).append(snippet)

    skill_profiles: List[Dict[str, Any]] = []
    objective_profiles: List[Dict[str, Any]] = []
    skills_by_id: Dict[str, Dict[str, Any]] = {}

    for skill in skills_data:
        if not isinstance(skill, dict):
            continue
        s_id = skill.get("skill_id")
        if s_id not in ALL_CANONICAL_SKILL_IDS:
            continue

        s_title = (skill.get("skill_title") or "").strip()
        s_desc = (skill.get("description") or "").strip()
        s_outcomes = skill.get("intended_outcomes") or []
        if isinstance(s_outcomes, str):
            s_outcomes = [s_outcomes]
        s_concepts = skill.get("key_concepts") or []
        valid_objs = _CANONICAL_OBJECTIVES_BY_SKILL.get(s_id, set())

        obj_titles = []
        skill_objs = []
        for obj in skill.get("objectives") or []:
            if not isinstance(obj, dict):
                continue
            o_id = obj.get("objective_id")
            if not o_id or o_id not in ALL_CANONICAL_OBJECTIVE_IDS:
                continue
            if valid_objs and o_id not in valid_objs:
                continue
            o_title = (obj.get("objective_title") or "").strip()
            o_concepts = obj.get("key_concepts") or []
            obj_titles.append(o_title)

            # Collect approved content, video, activity, and reflection summaries for this objective
            lc_snippets = []
            resource_titles = []
            for item in obj.get("learning_content") or []:
                if isinstance(item, dict):
                    t = (item.get("title") or "").strip()
                    c = (item.get("content") or "").strip()
                    if t or c:
                        lc_snippets.append(f"{t} {c[:200]}".strip())
            for video in obj.get("videos") or []:
                if isinstance(video, dict) and str(video.get("url") or "").strip():
                    vt = (video.get("title") or "").strip()
                    vd = (video.get("description") or "").strip()
                    if vt:
                        resource_titles.append(vt)
                    if vt or vd:
                        lc_snippets.append(f"Video: {vt} {vd[:180]}".strip())
            for act in obj.get("activities") or []:
                if isinstance(act, dict):
                    at = (act.get("title") or "").strip()
                    if at:
                        resource_titles.append(at)
                        lc_snippets.append(f"Activity: {at}")
            ref = obj.get("reflection")
            if isinstance(ref, dict):
                rt = (ref.get("title") or "").strip()
                rq = (ref.get("question") or "").strip()
                if rt:
                    resource_titles.append(rt)
                if rt or rq:
                    lc_snippets.append(f"Reflection: {rt} {rq[:160]}".strip())
            lc_snippets.extend(kb_snippets.get((s_id, o_id), [])[:3])

            obj_text = (
                f"Skill: {s_title}. "
                f"Objective: {o_title}. "
                f"Concepts: {', '.join(o_concepts)}. "
                f"Content: {' | '.join(lc_snippets[:6])}"
            ).strip()

            obj_entry = {
                "skill_id": s_id,
                "skill_title": s_title,
                "objective_id": o_id,
                "objective_title": o_title,
                "key_concepts": list(o_concepts),
                "resource_titles": resource_titles,
                "text": obj_text,
                "snippet": lc_snippets[0][:240] if lc_snippets else o_title,
            }
            objective_profiles.append(obj_entry)
            skill_objs.append(obj_entry)

        skill_text = (
            f"Skill: {s_title}. "
            f"Description: {s_desc}. "
            f"Outcomes: {' '.join(str(x) for x in s_outcomes)}. "
            f"Concepts: {', '.join(s_concepts)}. "
            f"Objectives: {'; '.join(obj_titles)}"
        ).strip()

        skill_entry = {
            "skill_id": s_id,
            "skill_title": s_title,
            "description": s_desc,
            "key_concepts": list(s_concepts),
            "objectives": skill_objs,
            "text": skill_text,
        }
        skill_profiles.append(skill_entry)
        skills_by_id[s_id] = skill_entry

    return skill_profiles, objective_profiles, skills_by_id


def _canonical_alignment_bonus(normalized_query: str, query_tokens: set[str], skill_entry: Dict[str, Any]) -> float:
    """Compute gentle canonical title/concept alignment bonus (no keyword_skill_map)."""
    s_title_norm = _normalize(skill_entry.get("skill_title", ""))
    bonus = 0.0

    # Exact skill title phrase in query (e.g. "self compassion", "emotional awareness", "ethical mindfulness")
    if s_title_norm and s_title_norm in normalized_query:
        bonus += 0.45

    # Specific disambiguation for closely related skills:
    # "self compassion" belongs to skill_04, not skill_08 ("compassion")
    s_id = skill_entry.get("skill_id")
    if s_id == "skill_08" and "self compassion" in normalized_query:
        bonus -= 0.30
    if s_id == "skill_04" and "self compassion" in normalized_query:
        bonus += 0.20

    # "mindfulness" alone aligns strongly with Ethical Mindfulness (skill_02)
    if s_id == "skill_02" and "mindfulness" in normalized_query:
        bonus += 0.30

    # "treat people equally" / "equally" / "impartiality" / "in group bias" -> skill_05
    if s_id == "skill_05" and any(
        cue in normalized_query
        for cue in ("impartiality", "common humanity", "treat people equally", "treat everyone", "in group bias", "ingroup bias", "stereotype", "prejudice")
    ):
        bonus += 0.30

    # "emotional awareness" -> skill_03 (not skill_01 body literacy or skill_02 mindfulness)
    if s_id == "skill_03" and "emotional awareness" in normalized_query:
        bonus += 0.30

    # Token overlap with skill title + key concepts
    title_tokens = _content_tokens(s_title_norm)
    if title_tokens:
        overlap = len(query_tokens & title_tokens) / len(title_tokens)
        bonus += 0.20 * overlap

    return bonus


def _objective_alignment_bonus(normalized_query: str, query_tokens: set[str], obj_entry: Dict[str, Any]) -> float:
    """Boost objectives whose title/concepts directly address the user's learning intent."""
    o_title_norm = _normalize(obj_entry.get("objective_title", ""))
    o_tokens = _content_tokens(o_title_norm)
    bonus = 0.0
    if o_tokens:
        overlap = len(query_tokens & o_tokens) / len(o_tokens)
        bonus += 0.50 * overlap

    for res_title in obj_entry.get("resource_titles") or ():
        res_norm = _normalize(res_title)
        if len(res_norm) >= 6 and res_norm in normalized_query:
            bonus += 0.45
            break

    # Definitional queries ("what is X", "tell me about X", "define X") prefer foundational objectives
    is_definitional = any(
        normalized_query.startswith(prefix) or f" {prefix}" in normalized_query
        for prefix in ("what is ", "what are ", "tell me about ", "define ", "explain what ")
    )
    if is_definitional and o_title_norm.startswith("define "):
        bonus += 0.35

    # Importance queries ("why is X important", "importance of X")
    if any(cue in normalized_query for cue in ("why is ", "importance", "important")) and "importance" in o_title_norm:
        bonus += 0.35

    # Practice / how-to queries ("how can i", "how do i", "practise", "practice") prefer apply/cultivate/practice objectives
    is_howto = any(
        cue in normalized_query
        for cue in ("how can i", "how do i", "how to", "practise", "practice", "apply", "show", "tools")
    )
    if is_howto and any(
        verb in o_title_norm
        for verb in ("apply", "cultivate", "demonstrate", "distinguish between wishing")
    ):
        bonus += 0.25
    elif is_howto and "practice tools" in o_title_norm:
        bonus += 0.30
    elif is_howto and "practice" in o_title_norm and "examine if" not in o_title_norm:
        bonus += 0.15

    # Specific concept phrases inside objective titles
    for phrase in (
        "in group bias", "treat everyone", "impartiality", "common humanity",
        "sympathetic joy", "emotional contagion", "spark to forest fire",
        "resilient zone", "body sensations", "eight worldly concerns",
        "naikan", "forgiveness", "gratitude", "empathic concern", "empathic distress",
    ):
        if phrase in normalized_query and phrase in o_title_norm:
            bonus += 0.35

    return bonus


def _looks_like_pure_emotional_support(
    question: str,
    top_cand: Optional[Dict[str, Any]],
    query_tokens: Optional[set[str]] = None,
) -> bool:
    """Detect pure emotional support / venting / personal friend-support queries."""
    norm = _normalize(question)
    has_distress = any(cue in norm for cue in _EMOTIONAL_SUPPORT_CUES)
    has_learning_ask = any(cue in norm for cue in _EXPLICIT_LEARNING_CUES)
    if any(phrase in norm for phrase in ("just want someone to listen", "just want to vent", "need to vent", "no advice")):
        return True
    if not has_distress:
        return False
    # If student expresses distress + explicitly asks to learn a SEEK skill or concept
    # (derived from canonical content_skills.json titles/key_concepts), allow mixed_support_and_learning.
    q_toks = query_tokens if query_tokens is not None else _content_tokens(question)
    align_bonus = float((top_cand or {}).get("alignment_bonus", 0.0))
    cand_concepts = set()
    for c in (top_cand or {}).get("key_concepts") or []:
        cand_concepts.update(_content_tokens(str(c)))
    for obj in ((top_cand or {}).get("top_objectives") or [])[:2]:
        for c in obj.get("key_concepts") or []:
            cand_concepts.update(_content_tokens(str(c)))
        cand_concepts.update(_content_tokens(obj.get("objective_title", "")))
    has_concept_overlap = bool(q_toks & cand_concepts)
    if has_learning_ask and (align_bonus >= 0.15 or has_concept_overlap):
        return False
    return True


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    text = (raw_text or "").strip()
    if not text:
        return None
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def _classify_with_gemini(
    question: str,
    candidate_skills: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Use Gemini as a contextual intent classifier over retrieved canonical candidates."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or genai is None:
        return None

    model_name = os.getenv("GEMINI_INTENT_MODEL") or os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"
    timeout_ms = int(os.getenv("GEMINI_TIMEOUT_MS", "12000"))

    candidates_payload = []
    for cand in candidate_skills[:4]:
        candidates_payload.append({
            "skill_id": cand["skill_id"],
            "skill_title": cand["skill_title"],
            "description": cand["description"],
            "semantic_score": round(float(cand.get("combined_score", 0.0)), 4),
            "objectives": [
                {
                    "objective_id": o["objective_id"],
                    "objective_title": o["objective_title"],
                    "resources": o.get("resource_titles", [])[:4],
                    "snippet": o.get("snippet", "")[:180],
                }
                for o in cand.get("top_objectives", [])[:7]
            ],
            "matched_kb_items": cand.get("matched_kb_items", [])[:3],
        })

    prompt = (
        "You are a contextual intent classifier for the UNESCO MGIEP SEEK empathy curriculum.\n"
        "Classify the student's primary learning intention using ONLY the canonical candidate IDs provided.\n"
        "Rules:\n"
        "1. Distinguish closely related skills carefully (e.g., Self-Compassion skill_04 vs Compassion skill_08; "
        "Emotional Awareness skill_03 vs Ethical Mindfulness skill_02 vs Body Literacy skill_01; "
        "Impartiality & Common Humanity skill_05 vs Empathic Concern skill_07).\n"
        "2. If the student is only expressing emotional distress, venting, or asking for general friend/emotional support "
        "without asking to learn a SEEK skill, set intent_type='general_empathy' and selected_skill_id=null.\n"
        "3. If the student expresses distress AND asks to learn a SEEK skill (e.g. 'I am stressed about exams. Can you teach me self-compassion?'), "
        "set intent_type='mixed_support_and_learning' and select the requested skill.\n"
        "4. NEVER invent skill IDs or objective IDs. Only use IDs present in the candidates list.\n"
        "5. Set clarification_needed=true ONLY if the query is genuinely ambiguous across multiple plausible skills. "
        "If the query names a specific SEEK activity, reel, scenario, or dialogue that appears in a candidate's matched_kb_items, "
        "select that candidate skill and its matching objective_id with clarification_needed=false.\n"
        "6. Return ONLY valid JSON with keys: intent_type, selected_skill_id, selected_objective_id, "
        "confidence (0.0-1.0), reasoning, alternative_skill_ids (list), clarification_needed (bool), clarification_question (string or null).\n\n"
        f"Student query: {json.dumps(question, ensure_ascii=False)}\n\n"
        f"Canonical SEEK candidates:\n{json.dumps(candidates_payload, ensure_ascii=False, indent=2)}"
    )

    try:
        http_options = (
            types.HttpOptions(timeout=timeout_ms)
            if types is not None and hasattr(types, "HttpOptions")
            else None
        )
        client = (
            genai.Client(api_key=api_key, http_options=http_options)
            if http_options is not None
            else genai.Client(api_key=api_key)
        )
        config = (
            types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            )
            if types is not None and hasattr(types, "GenerateContentConfig")
            else None
        )
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=config,
        )
        raw = getattr(response, "text", None) or ""
        return _extract_json_object(raw)
    except Exception as err:
        logger.debug("Gemini intent classification unavailable, using semantic ranking fallback: %s", err)
        return None


def identify_seek_intent(
    question: str,
    knowledge_base: Optional[List[Dict[str, Any]]] = None,
    content_skills: Optional[List[Dict[str, Any]]] = None,
    *,
    use_gemini: bool = True,
) -> Dict[str, Any]:
    """Identify the student's SEEK skill and objective using hybrid semantic retrieval + Gemini classification.

    Returns a structured dict with:
      - status: "learning_path_selected" | "no_match" | "clarification_needed"
      - intent_type: "seek_learning" | "general_empathy" | "mixed_support_and_learning" | "out_of_scope"
      - selected_skill_id: canonical skill_id or None
      - selected_objective_id: canonical objective_id or None
      - confidence: float in [0.0, 1.0]
      - reasoning: str
      - alternative_skill_ids: list[str]
      - clarification_needed: bool
      - clarification_question: Optional[str]
      - semantic_candidates: list[dict]
    """
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        return {
            "status": "no_match",
            "intent_type": "out_of_scope",
            "selected_skill_id": None,
            "selected_objective_id": None,
            "confidence": 0.0,
            "reasoning": "Empty student query.",
            "alternative_skill_ids": [],
            "clarification_needed": False,
            "clarification_question": None,
            "semantic_candidates": [],
        }

    skill_profiles, objective_profiles, skills_by_id = _build_canonical_profiles(
        content_skills=content_skills,
        knowledge_base=knowledge_base,
    )
    if not skill_profiles:
        return {
            "status": "no_match",
            "intent_type": "out_of_scope",
            "selected_skill_id": None,
            "selected_objective_id": None,
            "confidence": 0.0,
            "reasoning": "No canonical SEEK skill profiles available.",
            "alternative_skill_ids": [],
            "clarification_needed": False,
            "clarification_question": None,
            "semantic_candidates": [],
        }

    semantic_query = expand_multilingual_seek_query(cleaned_question)
    norm_q = _normalize(semantic_query)
    q_tokens = _content_tokens(semantic_query)

    # 1. Semantic retrieval against all 8 canonical skills & all canonical objectives
    ranked_skills = rank_texts_semantically(semantic_query, skill_profiles, text_key="text", limit=8)
    ranked_objectives = rank_texts_semantically(
        semantic_query,
        objective_profiles,
        text_key="text",
        limit=len(objective_profiles),
    )

    # 2. Content-level evidence from knowledge_base (when available)
    content_evidence = semantic_search(semantic_query, knowledge_base or [], limit=8)
    content_skill_boost: Dict[str, float] = {}
    content_obj_boost: Dict[str, float] = {}
    kb_items_by_skill: Dict[str, List[Dict[str, Any]]] = {}
    for idx, chunk in enumerate(content_evidence):
        c_skill = chunk.get("skill_id")
        c_obj = chunk.get("objective_id")
        weight = max(0.05, 0.20 - idx * 0.02) * float(chunk.get("score", 0.0))
        if c_skill in ALL_CANONICAL_SKILL_IDS:
            content_skill_boost[c_skill] = max(content_skill_boost.get(c_skill, 0.0), weight)
            kb_items_by_skill.setdefault(c_skill, []).append({
                "id": chunk.get("id"),
                "title": (chunk.get("title") or "")[:100],
                "objective_id": c_obj,
                "page": chunk.get("page"),
                "snippet": (chunk.get("content") or "")[:180],
            })
        if c_obj in ALL_CANONICAL_OBJECTIVE_IDS:
            content_obj_boost[c_obj] = max(content_obj_boost.get(c_obj, 0.0), weight)

    # Group and rank objectives within each skill
    objectives_by_skill: Dict[str, List[Dict[str, Any]]] = {}
    for obj in ranked_objectives:
        s_id = obj["skill_id"]
        o_id = obj["objective_id"]
        obj_score = (
            float(obj.get("semantic_score", 0.0))
            + _objective_alignment_bonus(norm_q, q_tokens, obj)
            + content_obj_boost.get(o_id, 0.0)
        )
        enriched_obj = dict(obj)
        enriched_obj["combined_score"] = obj_score
        objectives_by_skill.setdefault(s_id, []).append(enriched_obj)

    for s_id, objs in objectives_by_skill.items():
        objs.sort(key=lambda o: -o["combined_score"])

    # Combine skill-level semantic score + best objective score + canonical title alignment
    candidates: List[Dict[str, Any]] = []
    for sk in ranked_skills:
        s_id = sk["skill_id"]
        top_objs = objectives_by_skill.get(s_id, [])
        best_obj_score = top_objs[0]["combined_score"] if top_objs else 0.0
        align_bonus = _canonical_alignment_bonus(norm_q, q_tokens, sk)
        combined = (
            0.45 * float(sk.get("semantic_score", 0.0))
            + 0.35 * best_obj_score
            + content_skill_boost.get(s_id, 0.0)
            + align_bonus
        )
        candidates.append({
            **sk,
            "combined_score": combined,
            "alignment_bonus": align_bonus,
            "top_objectives": top_objs,
            "matched_kb_items": kb_items_by_skill.get(s_id, [])[:3],
        })

    candidates.sort(key=lambda c: -c["combined_score"])

    top_cand = candidates[0] if candidates else None

    # 3. Guard pure emotional support / venting / non-SEEK queries before or alongside Gemini
    if _looks_like_pure_emotional_support(semantic_query, top_cand, q_tokens):
        return {
            "status": "no_match",
            "intent_type": "general_empathy",
            "selected_skill_id": None,
            "selected_objective_id": None,
            "confidence": 0.9,
            "reasoning": "Student is seeking emotional support or general empathy rather than a SEEK curriculum lesson.",
            "alternative_skill_ids": [],
            "clarification_needed": False,
            "clarification_question": None,
            "semantic_candidates": [
                {"skill_id": c["skill_id"], "score": round(c["combined_score"], 4)}
                for c in candidates[:3]
            ],
        }

    # 4. Contextual Gemini classification only when deterministic ranking is ambiguous
    second_cand = candidates[1] if len(candidates) > 1 else None
    second_score = second_cand["combined_score"] if second_cand else 0.0
    score_margin = (top_cand["combined_score"] - second_score) if top_cand else 0.0
    clear_deterministic_match = bool(
        top_cand
        and top_cand["combined_score"] >= 0.30
        and score_margin >= 0.08
        and (
            top_cand.get("alignment_bonus", 0.0) >= 0.08
            or content_skill_boost.get(top_cand["skill_id"], 0.0) >= 0.10
        )
    )
    should_call_gemini = bool(use_gemini and not clear_deterministic_match)
    gemini_result = _classify_with_gemini(cleaned_question, candidates) if should_call_gemini else None

    if gemini_result:
        intent_type = str(gemini_result.get("intent_type") or "seek_learning").strip()
        if intent_type not in _VALID_INTENT_TYPES:
            intent_type = "seek_learning"

        if intent_type in {"general_empathy", "out_of_scope"}:
            return {
                "status": "no_match",
                "intent_type": intent_type,
                "selected_skill_id": None,
                "selected_objective_id": None,
                "confidence": min(1.0, max(0.0, float(gemini_result.get("confidence") or 0.8))),
                "reasoning": str(gemini_result.get("reasoning") or "Classified as non-SEEK general empathy or out of scope."),
                "alternative_skill_ids": [],
                "clarification_needed": False,
                "clarification_question": None,
                "semantic_candidates": [
                    {"skill_id": c["skill_id"], "score": round(c["combined_score"], 4)}
                    for c in candidates[:3]
                ],
            }

        raw_skill_id = gemini_result.get("selected_skill_id")
        raw_obj_id = gemini_result.get("selected_objective_id")
        raw_alts = gemini_result.get("alternative_skill_ids") or []
        try:
            confidence = min(1.0, max(0.0, float(gemini_result.get("confidence") or 0.0)))
        except (TypeError, ValueError):
            confidence = 0.0
        clarification_needed = bool(gemini_result.get("clarification_needed", False))
        clarification_question = gemini_result.get("clarification_question")
        reasoning = str(gemini_result.get("reasoning") or "")

        # Validate IDs strictly against canonical structures
        valid_skill_id = raw_skill_id if raw_skill_id in ALL_CANONICAL_SKILL_IDS else None
        valid_alts = [
            s for s in raw_alts
            if isinstance(s, str) and s in ALL_CANONICAL_SKILL_IDS and s != valid_skill_id
        ]

        if valid_skill_id:
            allowed_objs = _CANONICAL_OBJECTIVES_BY_SKILL.get(valid_skill_id, set())
            if raw_obj_id in ALL_CANONICAL_OBJECTIVE_IDS and raw_obj_id in allowed_objs:
                valid_obj_id = raw_obj_id
            else:
                skill_objs = objectives_by_skill.get(valid_skill_id, [])
                valid_obj_id = skill_objs[0]["objective_id"] if skill_objs else next(iter(allowed_objs), None)

            if clarification_needed and confidence < 0.60 and valid_alts:
                alt_titles = [
                    skills_by_id[s]["skill_title"]
                    for s in [valid_skill_id] + valid_alts[:2]
                    if s in skills_by_id
                ]
                q_prompt = clarification_question or (
                    f"Could you clarify which SEEK topic you'd like to explore: {', '.join(alt_titles)}?"
                )
                return {
                    "status": "clarification_needed",
                    "intent_type": intent_type,
                    "selected_skill_id": None,
                    "selected_objective_id": None,
                    "confidence": confidence,
                    "reasoning": reasoning,
                    "alternative_skill_ids": valid_alts,
                    "clarification_needed": True,
                    "clarification_question": q_prompt,
                    "semantic_candidates": [
                        {"skill_id": c["skill_id"], "score": round(c["combined_score"], 4)}
                        for c in candidates[:3]
                    ],
                }

            return {
                "status": "learning_path_selected",
                "intent_type": intent_type,
                "selected_skill_id": valid_skill_id,
                "selected_objective_id": valid_obj_id,
                "confidence": confidence,
                "reasoning": reasoning,
                "alternative_skill_ids": valid_alts,
                "clarification_needed": False,
                "clarification_question": None,
                "semantic_candidates": [
                    {"skill_id": c["skill_id"], "score": round(c["combined_score"], 4)}
                    for c in candidates[:3]
                ],
            }

    # 5. Deterministic semantic fallback (when Gemini is unavailable or returned invalid IDs)
    # Require meaningful skill/objective alignment, not just incidental analogy word overlap
    cand_concepts = set()
    if top_cand:
        for c in top_cand.get("key_concepts") or []:
            cand_concepts.update(_content_tokens(str(c)))
        for obj in (top_cand.get("top_objectives") or [])[:2]:
            for c in obj.get("key_concepts") or []:
                cand_concepts.update(_content_tokens(str(c)))
            cand_concepts.update(_content_tokens(obj.get("objective_title", "")))
    has_canonical_concept_hit = bool(q_tokens & cand_concepts) or (
        top_cand is not None and content_skill_boost.get(top_cand["skill_id"], 0.0) >= 0.08
    )
    min_score = 0.12 if has_canonical_concept_hit else 0.24
    if not top_cand or top_cand["combined_score"] < min_score:
        return {
            "status": "no_match",
            "intent_type": "general_empathy",
            "selected_skill_id": None,
            "selected_objective_id": None,
            "confidence": 0.0,
            "reasoning": "No SEEK skill or objective achieved sufficient semantic similarity.",
            "alternative_skill_ids": [],
            "clarification_needed": False,
            "clarification_question": None,
            "semantic_candidates": [
                {"skill_id": c["skill_id"], "score": round(c["combined_score"], 4)}
                for c in candidates[:3]
            ],
        }

    selected_skill_id = top_cand["skill_id"]
    top_objs = top_cand.get("top_objectives") or []
    selected_objective_id = top_objs[0]["objective_id"] if top_objs else next(
        iter(_CANONICAL_OBJECTIVES_BY_SKILL.get(selected_skill_id, set())),
        None,
    )

    second_score = candidates[1]["combined_score"] if len(candidates) > 1 else 0.0
    margin = max(0.0, top_cand["combined_score"] - second_score)
    confidence = min(0.95, max(0.35, 0.55 + margin + 0.25 * top_cand["combined_score"]))
    alt_ids = [c["skill_id"] for c in candidates[1:3] if c["combined_score"] >= top_cand["combined_score"] * 0.75]

    has_distress = any(cue in norm_q for cue in _EMOTIONAL_SUPPORT_CUES)
    intent_type = "mixed_support_and_learning" if has_distress else "seek_learning"

    return {
        "status": "learning_path_selected",
        "intent_type": intent_type,
        "selected_skill_id": selected_skill_id,
        "selected_objective_id": selected_objective_id,
        "confidence": round(confidence, 4),
        "reasoning": f"Selected {selected_skill_id} ({top_cand['skill_title']}) and {selected_objective_id} via semantic ranking.",
        "alternative_skill_ids": alt_ids,
        "clarification_needed": False,
        "clarification_question": None,
        "semantic_candidates": [
            {"skill_id": c["skill_id"], "score": round(c["combined_score"], 4)}
            for c in candidates[:3]
        ],
    }
