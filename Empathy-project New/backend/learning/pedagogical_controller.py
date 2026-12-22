import json
import re
import sys
from pathlib import Path

from learning.chatbot_practice import CHATBOT_PRACTICES
from knowledge.objective_mapper import CANONICAL_OBJECTIVE_IDS
from learning.gemini_responder import generate_educational_response
from learning.semantic_search import semantic_search

VALID_ANSWER_STYLES = {"short", "long"}
QUESTION_RELEVANT_CONTENT_LIMIT = 5


# Simple concept expansion for the first prototype.
# You can add more words after testing.
CONCEPT_ALIASES = {
    "overwhelmed": [
        "stress",
        "anxiety",
        "grounding",
        "resilient zone",
        "dysregulation",
        "calm"
    ],
    "anxious": [
        "anxiety",
        "grounding",
        "resilient zone",
        "breathing",
        "calm"
    ],
    "angry": [
        "anger",
        "emotional regulation",
        "resilient zone",
        "self-control"
    ],
    "manage": [
        "emotional regulation",
        "regulation",
        "calm",
        "emotional awareness",
        "self-control"
    ],
    "emotions": [
        "emotion",
        "emotional",
        "emotional regulation",
        "emotional awareness",
        "feelings"
    ],
    "feelings": [
        "feeling",
        "empathy",
        "emotional awareness",
        "sensations"
    ]
}

# Rule-based metadata used for progress records. It does not make or override
# the controller's learning decision.
EMOTION_KEYWORDS = {
    "anxious": {"anxious", "anxiety", "overwhelmed", "stress", "stressed", "nervous", "worried", "worry"},
    "angry": {"angry", "anger", "mad", "frustrated", "frustration"},
    "sad": {"sad", "upset", "lonely", "down", "grief"},
    "calm": {"calm", "relaxed", "peaceful"},
}

STOP_WORDS = {
    "i", "am", "is", "are", "the", "a", "an", "and", "or",
    "to", "of", "in", "on", "for", "with", "before", "after",
    "what", "how", "can", "do", "feel", "my", "me", "it",
    "about", "learn", "want", "need", "down",
    "why", "important", "importance", "learning", "difference", "between"
}

# Deliberately limited to common forms needed by the controller. This avoids
# broad stemming that could merge unrelated concepts or skill mappings.
WORD_FORM_NORMALIZATIONS = {
    "exams": "exam",
    "calming": "calm",
    "staying": "stay",
    "stressed": "stress",
    "emotions": "emotion",
    "feelings": "feeling",
    "managing": "manage",
    "practise": "practice",
    "practising": "practice",
    "practicing": "practice",
    "equally": "equal",
    "equality": "equal",
    "treating": "treat",
}

MEANINGFUL_CONCEPTS = {
    "anxiety", "anxious", "anger", "angry", "calm", "compassion", "compassionate",
    "dysregulation", "emotional", "emotion", "emotions", "empathy", "empathic", "concern",
    "forgiveness", "forgive", "forgiving", "forgives", "forgiven",
    "grounding", "resourcing", "mindfulness", "regulation", "resilient", "self",
    "stress", "tracking", "spark", "forest", "fire", "thoughts",
    "awareness", "attention", "stability", "heedfulness", "sensations", "metacognitive",
    "affective", "cognitive", "contagion", "distress",
    "parasympathetic", "sympathetic", "nervous", "system",
    "suffering", "happiness", "body", "literacy",
    "mental", "states", "beneficial", "harmful", "afflictive",
    "impartiality", "bias", "prejudice", "stereotypes", "essentialism",
    "equal", "fair", "fairness", "treat",
    "gratitude", "trait", "naikan", "interdependence", "joy",
    "humanity", "humankind", "human", "stuck", "puppy", "wandering",
    "filtering", "impulse", "impulsive", "common",
    "manage", "feeling", "feelings", "sympathy", "sympathetic",
    "thinking", "traps", "hedonic", "treadmill", "unrealistic", "expectations",
    "superiority", "inferiority", "perfectionism", "worldly", "concerns",
    "reductive", "attribution", "noticing", "agency", "wishing", "aspiring", "engaged",
}

EXPLICIT_CONCEPT_PHRASES = {
    "emotional regulation",
    "emotional awareness",
    "resilient zone",
    "stuck on high",
    "stuck on low",
    "self control",
    "body literacy",
    "self compassion",
    "beneficial mental states",
    "harmful mental states",
    "ethical mindfulness",
    "attention stability",
    "metacognitive awareness",
    "common humanity",
    "in group bias",
    "out group bias",
    "human beings",
    "share in common",
    "shared human",
    "shared experiences",
    "empathic concern",
    "empathic distress",
    "emotional contagion",
    "cognitive empathy",
    "affective empathy",
    "sympathetic joy",
    "naikan practice",
    "trait gratitude",
    "playful puppy",
    "wandering mind",
    "selective filtering",
    "spark to forest fire",
    "space between",
    "forgiveness",
    "thinking traps",
    "hedonic treadmill",
    "unrealistic expectations",
    "eight worldly concerns",
    "three components of compassion",
    "components of compassion",
    "three levels of compassion",
    "levels of compassion",
    "wishing compassion",
    "aspiring compassion",
    "engaged compassion",
    "sense of agency",
    "noticing suffering",
    "manage my emotions",
    "manage emotions",
    "understand another person's feelings",
    "another person's feelings",
    "understand someone else's feelings",
    "someone else's feelings",
}


def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def normalize_text(text):
    text = (text or "").lower()
    return re.sub(r"\s+", " ", text).strip()


def _normalize_word(word):
    return WORD_FORM_NORMALIZATIONS.get(word, word)


def normalize_keyword(text):
    """Return a stable, punctuation-insensitive mapping label."""
    return " ".join(
        normalized_word
        for word in re.findall(r"[a-z]+", normalize_text(text))
        if word not in STOP_WORDS and len(word) > 1
        for normalized_word in [_normalize_word(word)]
    )


def get_terms(text):
    words = re.findall(r"[a-zA-Z]+", normalize_text(text))
    return {
        _normalize_word(word) for word in words
        if word not in STOP_WORDS and len(word) > 1
    }


def expand_terms(question):
    from learning.semantic_intent import expand_multilingual_seek_query
    terms = get_terms(expand_multilingual_seek_query(question))

    for word in list(terms):
        for related_term in CONCEPT_ALIASES.get(word, []):
            terms.update(get_terms(related_term))

    return terms


def detect_emotion(question):
    """Return the strongest emotion signal found in a student question."""
    terms = get_terms(question)
    scores = {
        emotion: len(terms.intersection(keywords))
        for emotion, keywords in EMOTION_KEYWORDS.items()
    }
    emotion, score = max(scores.items(), key=lambda item: item[1])
    return emotion if score else "unknown"


def requests_actionable_help(question):
    """Identify questions where a second permission prompt would be repetitive."""
    normalized = normalize_text(question)
    return bool(
        re.search(r"\b(how can|what can|what should|help me|how do i)\b", normalized)
        or re.search(r"\b(need help|want help)\b", normalized)
    )


def score_text(text, query_terms):
    """Calculate a simple keyword-overlap score."""
    text_terms = get_terms(text)

    if not text_terms:
        return 0

    exact_matches = text_terms.intersection(query_terms)
    related_matches = {
        query_term
        for query_term in query_terms.intersection(MEANINGFUL_CONCEPTS)
        if any(
            text_term.startswith(query_term) or query_term.startswith(text_term)
            for text_term in text_terms
        )
    }
    return len(exact_matches.union(related_matches))


CONCEPT_ROLE_WEIGHTS = {
    "primary": 200,
    "supporting": 60,
    "related": 20,
    "incidental": 0,
}


def keyword_match_score(keyword, question, detected_terms, query_terms):
    """Score a mapping keyword, prioritizing multi-word exact concept matches."""
    keyword_text = normalize_keyword(keyword)
    keyword_terms = get_terms(keyword_text)
    question_terms = get_terms(question)

    if not keyword_terms:
        return 0

    direct_match = keyword_terms.issubset(question_terms)
    direct_concepts = keyword_terms.intersection(question_terms).intersection(
        MEANINGFUL_CONCEPTS
    )
    partial_concept_match = bool(direct_concepts)

    overlap = keyword_terms.intersection(query_terms)
    expanded_match = bool(overlap) and (
        len(keyword_terms) == 1
        or len(overlap) == len(keyword_terms)
    )

    if not direct_match and not expanded_match and not partial_concept_match:
        return 0

    if direct_match:
        # Multi-word explicit concepts (e.g. "emotional awareness") outrank
        # generic single-word concepts (e.g. "awareness").
        per_term_weight = 150 if len(keyword_terms) >= 2 else 100
        score = len(keyword_terms.intersection(detected_terms)) * per_term_weight
    elif partial_concept_match:
        score = len(direct_concepts) * 80
    else:
        score = 0
    if expanded_match and not direct_match:
        score += len(keyword_terms.intersection(query_terms)) * 10
    return score


def is_relevant_mapping_keyword(keyword, source_node_type=None, concept_role=None):
    """Reject extracted content sentences masquerading as mapping keywords."""
    normalized_keyword = normalize_keyword(keyword)
    terms = get_terms(keyword)
    meaningful_terms = terms.intersection(MEANINGFUL_CONCEPTS)
    if not meaningful_terms or len(terms) > 5:
        return False
    if concept_role in CONCEPT_ROLE_WEIGHTS:
        return True
    if len(terms) > 4:
        return False
    if len(terms) == 1:
        return True
    return (
        normalized_keyword in EXPLICIT_CONCEPT_PHRASES
        or source_node_type != "content"
    )


def find_skill_mapping(question, keyword_skill_map):
    """
    Find every mapped Skill-Keyword record relevant to the student's question.

    The return shape keeps the former tuple contract for callers while the
    first item is now a de-duplicated list ordered by relevance.
    """
    detected_terms = get_terms(question)
    query_terms = expand_terms(question)
    mappings = []
    seen = set()

    for item in keyword_skill_map:
        concept_role = item.get("concept_role")
        # Incidental mentions must never determine the primary learning skill.
        if concept_role == "incidental":
            continue
        if item.get("mapping_status") != "mapped" and concept_role not in {"supporting", "related"}:
            continue

        score = keyword_match_score(
            item.get("keyword") or "",
            question,
            detected_terms,
            query_terms,
        )
        if score == 0:
            continue

        normalized_keyword = normalize_keyword(item.get("keyword"))
        if not is_relevant_mapping_keyword(
            normalized_keyword,
            item.get("source_node_type"),
            concept_role=concept_role,
        ):
            continue
        key = (
            normalized_keyword,
            item.get("source_node_id"),
            item.get("source_node_type"),
            item.get("skill_id"),
        )
        if key in seen:
            continue
        seen.add(key)
        mapping = dict(item)
        mapping["keyword"] = normalized_keyword
        role_bonus = CONCEPT_ROLE_WEIGHTS.get(concept_role, 100 if item.get("mapping_status") == "mapped" else 0)
        mapping["_relevance_score"] = (
            score
            + role_bonus
            + score_text(
                f"{item.get('source_node_title', '')} {item.get('skill', '')}",
                query_terms,
            )
        )
        mappings.append(mapping)

    mappings.sort(key=lambda item: (-item["_relevance_score"], str(item.get("keyword", ""))))
    return mappings, mappings[0]["_relevance_score"] if mappings else 0, query_terms


def belongs_to_skill(node, skill_id, nodes_by_id):
    """Check whether a node belongs to a specific chapter / skill."""
    current = node

    while current:
        if current.get("id") == skill_id:
            return True
        if current.get("skill_id") == skill_id:
            return True

        parent_id = current.get("parent_id")
        current = nodes_by_id.get(parent_id)

    return False


def _merge_approved_skill_nodes(knowledge_base):
    """Keep chatbot retrieval grounded in the extracted SEEK knowledge base."""
    if not isinstance(knowledge_base, list):
        return knowledge_base

    formatted = [dict(node) for node in knowledge_base if isinstance(node, dict)]
    if not any(
        node.get("type") == "chapter" and node.get("skill_id")
        for node in formatted
    ):
        return formatted
    nodes_by_id = {node.get("id"): node for node in formatted if node.get("id")}
    content_skills_path = Path(__file__).resolve().parents[2] / "output" / "content_skills.json"
    if not content_skills_path.exists():
        return formatted
    try:
        with content_skills_path.open(encoding="utf-8") as handle:
            skill_data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return formatted
    if not isinstance(skill_data, list):
        return formatted

    for skill in skill_data:
        if not isinstance(skill, dict):
            continue
        skill_id = skill.get("skill_id")
        if skill_id not in CANONICAL_OBJECTIVE_IDS:
            continue
        chapter_id = skill_id
        existing_chapter = next(
            (
                node for node in formatted
                if node.get("type") == "chapter"
                and node.get("skill_id") == skill_id
            ),
            None,
        )
        if existing_chapter:
            chapter_id = existing_chapter["id"]
        elif chapter_id not in nodes_by_id:
            chapter = {
                "id": chapter_id,
                "skill_id": skill_id,
                "type": "chapter",
                "title": skill.get("skill_title") or skill_id,
                "content": skill.get("description") or "",
                "parent_id": None,
            }
            formatted.append(chapter)
            nodes_by_id[chapter_id] = chapter
        for objective in skill.get("objectives", []) or []:
            if not isinstance(objective, dict):
                continue
            objective_id = objective.get("objective_id")
            if (
                not objective_id
                or objective_id not in set(CANONICAL_OBJECTIVE_IDS[skill_id].values())
            ):
                continue
            existing_objective = next(
                (
                    node for node in formatted
                    if node.get("type") == "learning_objective"
                    and node.get("objective_id") == objective_id
                    and node.get("skill_id") == skill_id
                ),
                None,
            )
            if existing_objective:
                nodes_by_id[objective_id] = existing_objective
            elif objective_id not in nodes_by_id:
                objective_node = {
                    "id": objective_id,
                    "skill_id": skill_id,
                    "objective_id": objective_id,
                    "type": "learning_objective",
                    "title": objective.get("objective_title") or objective_id,
                    "content": objective.get("objective_title") or "",
                    "parent_id": chapter_id,
                }
                formatted.append(objective_node)
                nodes_by_id[objective_id] = objective_node

            sources = [
                ("content", objective.get("learning_content", [])),
                ("activity", objective.get("activities", [])),
                ("video", objective.get("videos", [])),
            ]
            if isinstance(objective.get("reflection"), dict):
                sources.append(("reflection", [objective["reflection"]]))
            if isinstance(objective.get("quiz"), dict):
                sources.append(("quiz", [objective["quiz"]]))
            for item_type, entries in sources:
                for item in entries or []:
                    if not isinstance(item, dict):
                        continue
                    item_id = item.get("item_id")
                    if not item_id:
                        continue
                    content = (
                        item.get("content")
                        or item.get("instructions")
                        or item.get("description")
                        or item.get("question")
                        or " ".join(item.get("steps") or [])
                    )
                    if item_id in nodes_by_id:
                        existing = nodes_by_id[item_id]
                        if not existing.get("content") and content:
                            existing["content"] = content
                        if not existing.get("title") and item.get("title"):
                            existing["title"] = item["title"]
                        continue
                    node = {
                        **item,
                        "id": item_id,
                        "skill_id": skill_id,
                        "objective_id": objective_id,
                        "parent_id": objective_id,
                        "type": item_type if item_type == "content" else (
                            item.get("type") or item_type
                        ),
                        "title": item.get("title") or item_id,
                        "content": content,
                    }
                    formatted.append(node)
                    nodes_by_id[item_id] = node
    return formatted

    # Legacy authored-content merging is intentionally unreachable. The
    # extracted PDF is the sole source of SEEK curriculum nodes.
    nodes_by_id = {node.get("id"): node for node in formatted if node.get("id")}

    base_dir = Path(__file__).resolve().parents[2]
    content_skills_path = base_dir / "output" / "content_skills.json"
    if not content_skills_path.exists():
        return formatted

    try:
        with content_skills_path.open("r", encoding="utf-8") as handle:
            skill_data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return formatted

    if not isinstance(skill_data, list):
        return formatted

    chapter_lookup = {
        node.get("skill_id"): node.get("id")
        for node in formatted
        if node.get("type") == "chapter" and node.get("skill_id")
    }
    title_lookup = {
        re.sub(r"^Skill\s*\d+\s*:\s*", "", str(node.get("title") or "")).strip().casefold(): node.get("id")
        for node in formatted
        if node.get("type") == "chapter"
    }

    for skill in skill_data:
        if not isinstance(skill, dict):
            continue
        skill_id = skill.get("skill_id")
        chapter_id = chapter_lookup.get(skill_id)
        if chapter_id is None:
            skill_title = str(skill.get("skill_title") or "").strip()
            chapter_id = title_lookup.get(skill_title.casefold())
        for objective in skill.get("objectives", []) or []:
            if not isinstance(objective, dict):
                continue
            objective_id = objective.get("objective_id")
            if not objective_id:
                continue
            objective_title = (
                objective.get("objective_title")
                or objective.get("title")
                or objective_id
            )
            objective_node = {
                "id": objective_id,
                "skill_id": skill_id,
                "objective_id": objective_id,
                "type": "learning_objective",
                "title": objective_title,
                "content": objective_title,
                "page": None,
            }
            if chapter_id:
                objective_node["parent_id"] = chapter_id
            if objective_id not in nodes_by_id:
                formatted.append(objective_node)
                nodes_by_id[objective_id] = objective_node

            for item in objective.get("learning_content", []) or []:
                if not isinstance(item, dict):
                    continue
                item_id = item.get("item_id")
                if not item_id:
                    continue
                if item_id in nodes_by_id:
                    continue
                content_node = {
                    "id": item_id,
                    "skill_id": skill_id,
                    "objective_id": objective_id,
                    "type": item.get("type") or "content",
                    "title": item.get("title") or item.get("item_id"),
                    "content": item.get("content") or "",
                    "page": item.get("page"),
                }
                if chapter_id:
                    content_node["parent_id"] = objective_id
                formatted.append(content_node)
                nodes_by_id[item_id] = content_node

    return formatted


def curriculum_skill_id(skill_id, nodes, nodes_by_id):
    """Resolve a knowledge-base chapter ID to its saved-progress skill ID."""
    node = nodes_by_id.get(skill_id) or {}
    if node.get("skill_id"):
        return node["skill_id"]

    descendant_skill_ids = {
        descendant.get("skill_id")
        for descendant in nodes
        if descendant.get("skill_id")
        and belongs_to_skill(descendant, skill_id, nodes_by_id)
    }
    if len(descendant_skill_ids) == 1:
        return descendant_skill_ids.pop()
    return skill_id


def resolve_skill_id(mapping, nodes_by_id):
    """Resolve a mapping to a real skill node in the knowledge-base tree."""
    skill_id = mapping.get("skill_id")
    source_id = mapping.get("source_node_id")
    source_node = nodes_by_id.get(source_id)
    mapped_skill = nodes_by_id.get(skill_id)
    if mapped_skill is None and skill_id:
        mapped_skill = next(
            (
                node
                for node in nodes_by_id.values()
                if node.get("type") == "chapter" and node.get("skill_id") == skill_id
            ),
            None,
        )

    if source_node and mapped_skill and (
        source_node.get("id") == mapped_skill.get("id")
        or belongs_to_skill(source_node, mapped_skill.get("id"), nodes_by_id)
    ):
        return mapped_skill.get("id"), source_node

    if source_node:
        current = source_node
        while current.get("parent_id") and current.get("parent_id") in nodes_by_id:
            current = nodes_by_id[current["parent_id"]]
        if current.get("type") == "chapter":
            return current.get("id"), source_node

    if mapped_skill and mapped_skill.get("type") == "chapter":
        return mapped_skill.get("id"), source_node

    return None, source_node


def rank_learning_objectives(
    skill_id,
    nodes,
    nodes_by_id,
    query_terms,
    progress_structure=None,
):
    """
    Select the most relevant learning-objective node inside the skill.
    """
    resolved_curriculum_skill_id = curriculum_skill_id(
        skill_id,
        nodes,
        nodes_by_id,
    )
    chapter = next(
        (
            item
            for item in (progress_structure or {}).get("chapters", [])
            if item.get("chapter_id") == resolved_curriculum_skill_id
        ),
        None,
    )
    if chapter:
        objective_titles_map = {
            item.get("objective_id"): (item.get("title") or "")
            for item in chapter.get("objectives", [])
            if item.get("objective_id")
        }
        objective_content_scores = {}
        for node in nodes:
            objective_id = node.get("objective_id")
            node_title_lower = (node.get("title") or "").lower()
            if (
                node.get("type") == "content"
                and objective_id
                and belongs_to_skill(node, skill_id, nodes_by_id)
                and "unesco mgiep" not in node_title_lower
                and "study guide (skills 1–8)" not in node_title_lower
            ):
                parent_title = objective_titles_map.get(objective_id, "")
                objective_content_scores[objective_id] = max(
                    objective_content_scores.get(objective_id, 0),
                    score_text(
                        f"{parent_title} {node.get('title', '')} {node.get('content', '')}",
                        query_terms,
                    ),
                )

        def objective_score(objective):
            text = f"{objective.get('title', '')} {objective.get('content', '')}"
            objective_id = objective.get("objective_id")
            score = score_text(text, query_terms)
            score += objective_content_scores.get(objective_id, 0) * 2
            title_terms = get_terms(objective.get("title", ""))
            if query_terms and query_terms.issubset(title_terms):
                score += 100
            if (
                query_terms.intersection({"practice", "activity", "exercise"})
                and (
                    objective.get("items")
                    or objective.get("_has_approved_activity")
                )
            ):
                score += 100
            normalized_text = normalize_text(text)
            if {"body", "literacy"}.issubset(query_terms) and "body literacy" in normalized_text:
                score += 25
            if (
                {"resilient", "zone"}.issubset(query_terms)
                or {"resilience", "zone"}.issubset(query_terms)
            ) and (
                "resilient zone" in normalized_text
                or "resilience zone" in normalized_text
            ):
                score += 25
            if (
                {"stuck", "high"}.issubset(query_terms)
                and "stuck on high" in normalized_text
            ):
                score += 35
            if (
                {"stuck", "low"}.issubset(query_terms)
                and "stuck on low" in normalized_text
            ):
                score += 35
            if (
                ({"selective", "filtering"}.issubset(query_terms)
                 or {"space", "between"}.issubset(query_terms))
                and objective_id == "obj_03_03"
            ):
                score += 40
            if "puppy" in query_terms and objective_id == "obj_02_03":
                score += 40
            if (
                {"heedfulness", "awareness"}.issubset(query_terms)
                and objective_id == "obj_02_02"
            ):
                score += 40
            if (
                ("equal" in query_terms or "impartiality" in query_terms or "fairness" in query_terms)
                and objective_id == "obj_05_02"
            ):
                score += 40
            return score

        return sorted(
            (
                {
                    "id": objective.get("objective_id"),
                    "objective_id": objective.get("objective_id"),
                    "skill_id": resolved_curriculum_skill_id,
                    "type": "learning_objective",
                    "title": objective.get("title"),
                    "content": objective.get("content"),
                    "page": None,
                    "_has_approved_activity": bool(objective.get("items")),
                }
                for objective in chapter.get("objectives", [])
                if objective.get("objective_id")
                and objective_score(objective) > 0
            ),
            key=lambda objective: (-objective_score(objective),),
        )

    objectives = [
        node for node in nodes
        if node.get("type") == "learning_objective"
        and belongs_to_skill(node, skill_id, nodes_by_id)
    ]
    objective_context = {}
    for node in nodes:
        objective_id = node.get("objective_id")
        if objective_id:
            objective_context.setdefault(objective_id, []).append(
                f"{node.get('title', '')} {node.get('content', '')}"
            )

    return sorted(
        objectives,
        key=lambda node: (
            -(
                score_text(
                    " ".join(
                        [
                            f"{node.get('title', '')} {node.get('content', '')}",
                            *objective_context.get(node.get("objective_id"), []),
                        ]
                    ),
                    query_terms,
                )
                + 10 * len(
                    query_terms.intersection(
                        {"spark", "forest", "fire", "heedfulness"}
                    )
                    & set(
                        get_terms(
                            " ".join(objective_context.get(node.get("objective_id"), []))
                        )
                    )
                )
                + (
                    25
                    if (
                        {"body", "literacy"}.issubset(query_terms)
                        and "body literacy" in normalize_text(
                            " ".join(
                                [
                                    f"{node.get('title', '')} {node.get('content', '')}",
                                    *objective_context.get(
                                        node.get("objective_id"), []
                                    ),
                                ]
                            )
                        )
                    )
                    else 0
                )
            ),
            node.get("id", ""),
        ),
    )


def rank_learning_activities(
    skill_id,
    objective,
    nodes,
    nodes_by_id,
    query_terms,
    progress_structure=None,
):
    """
    Select a relevant practice, activity, video, or reflection from the same skill.
    """
    allowed_types = {"practice", "activity", "reflection", "video"}

    def _is_playable_video(item):
        url = str((item or {}).get("url") or "").strip()
        return bool(url) and (
            url.startswith("/")
            or url.startswith("http://")
            or url.startswith("https://")
            or url.startswith("blob:")
            or url.startswith("data:")
        )

    knowledge_base_activities = [
        node for node in nodes
        if node.get("type") in allowed_types
        and belongs_to_skill(node, skill_id, nodes_by_id)
    ]
    objective_id = (
        (objective or {}).get("objective_id")
        or (objective or {}).get("id")
    )
    resolved_curriculum_skill_id = (
        (objective or {}).get("skill_id")
        or curriculum_skill_id(skill_id, nodes, nodes_by_id)
    )
    chapter = next(
        (
            item
            for item in (progress_structure or {}).get("chapters", [])
            if item.get("chapter_id") == resolved_curriculum_skill_id
        ),
        None,
    )
    curriculum_objective = next(
        (
            item
            for item in (chapter or {}).get("objectives", [])
            if item.get("objective_id") == objective_id
        ),
        None,
    )
    curriculum_activities = []
    activity_nodes_by_id = {
        node.get("id"): node
        for node in knowledge_base_activities
        if node.get("id")
    }
    for item in (curriculum_objective or {}).get("items", []):
        item_type = str(item.get("type") or "").lower()
        if item_type not in allowed_types:
            continue
        if item_type == "video" and not _is_playable_video(item):
            continue
        authored_node = activity_nodes_by_id.get(item.get("item_id"), {})
        questions_list = item.get("questions") if isinstance(item.get("questions"), list) else None
        fallback_question = (
            item.get("question")
            or (questions_list[0] if questions_list else None)
        )
        entry = {
            "id": item.get("item_id"),
            "skill_id": resolved_curriculum_skill_id,
            "objective_id": objective_id,
            "type": item_type,
            "title": (
                item.get("title")
                or fallback_question
                or authored_node.get("title")
            ),
            "content": (
                item.get("content")
                or item.get("description")
                or item.get("instructions")
                or fallback_question
                or authored_node.get("content")
            ),
            "page": item.get("page"),
            "interaction_type": item.get("interaction_type"),
        }
        for extra_field in ("url", "asset_path", "description", "question", "questions", "category", "display_category", "practice_subtype", "activity_subtype", "activity_type"):
            if item.get(extra_field) is not None:
                entry[extra_field] = item.get(extra_field)
        curriculum_activities.append(entry)

    if curriculum_activities:
        activities = curriculum_activities
    elif progress_structure is not None and curriculum_objective is not None:
        activities = []
        for node in knowledge_base_activities:
            node_objective_id = node.get("objective_id")
            current = node
            visited = set()
            while (
                current
                and current.get("id") not in visited
                and not node_objective_id
            ):
                visited.add(current.get("id"))
                if current.get("type") == "learning_objective":
                    node_objective_id = current.get("objective_id")
                    break
                current = nodes_by_id.get(current.get("parent_id"))
            if node_objective_id == objective_id:
                activities.append(node)
    else:
        activities = knowledge_base_activities
    activities = [
        activity for activity in activities
        if (
            str(activity.get("content") or "").strip()
            or str(activity.get("description") or "").strip()
            or str(activity.get("question") or "").strip()
            or (activity.get("type") == "video" and _is_playable_video(activity))
        )
        and str(activity.get("id") or activity.get("item_id") or "") not in {
            "activity_04_02",
            "activity_04_03_happiness_tracker",
        }
        and str(activity.get("question") or "").strip().lower()
        != "how does this objective apply to your personal experience?"
    ]
    normalized_terms = {str(t).lower() for t in (query_terms or ())}
    wants_video = bool(normalized_terms & {"video", "videos", "watch", "clip", "film", "reel"})
    wants_reflection = bool(normalized_terms & {"reflect", "reflection", "reflections", "journal", "journaling"})

    def _type_priority(node):
        node_type = str(node.get("type") or "").lower()
        is_personal_practice = (
            node_type == "reflection"
            or node.get("category") == "grounding_practice"
        )
        is_optional_grounding = (
            node.get("optional") is True
            or node.get("category") == "grounding_practice"
        )
        if wants_video:
            if node_type == "video":
                return 0
            if node_type in {"activity", "practice"} and not is_optional_grounding:
                return 1
            if node_type in {"activity", "practice"}:
                return 2
            return 3
        if wants_reflection:
            if node_type == "reflection":
                return 0
            if node_type in {"activity", "practice"} and not is_optional_grounding:
                return 1
            if node_type in {"activity", "practice"}:
                return 2
            return 3
        if resolved_curriculum_skill_id == "skill_04":
            if is_personal_practice:
                return 0
            if node_type in {"activity", "practice"}:
                return 1
            if node_type == "video":
                return 2
            return 3
        if node_type in {"activity", "practice"} and not is_optional_grounding:
            return 0
        if node_type in {"activity", "practice"}:
            return 1
        if node_type == "video":
            return 2
        return 3

    return sorted(
        activities,
        key=lambda node: (
            _type_priority(node),
            -score_text(
                f"{node.get('title', '')} {node.get('content', '')} {node.get('description', '')}",
                query_terms,
            ),
            node.get("id", ""),
        ),
    )


def _student_facing_activity_text(value):
    """Remove extraction labels without changing the approved instruction."""
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return re.sub(
        r"^(?:tracking|activity|practice|reflection)\s+instruction\s*:\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()


def node_summary(node):
    if not node:
        return None
    summary = {
        "id": node.get("id") if node else None,
        "skill_id": node.get("skill_id") if node else None,
        "objective_id": node.get("objective_id") if node else None,
        "type": node.get("type") if node else None,
        "title": node.get("title") if node else None,
        "content": node.get("content") if node else None,
        "page": node.get("page") if node else None,
    }
    if node.get("type") in {"practice", "activity", "reflection"}:
        summary["title"] = _student_facing_activity_text(summary["title"])
        summary["content"] = _student_facing_activity_text(summary["content"])
        if (
            summary["content"]
            and summary["title"]
            and summary["content"].casefold().startswith(summary["title"].casefold())
        ):
            summary["title"] = summary["content"]
    if node.get("interaction_type"):
        summary["interaction_type"] = node["interaction_type"]
    if node.get("type") in {"practice", "activity", "reflection", "video"}:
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
            if node.get(field) is not None:
                summary[field] = node[field]
        if node.get("type") == "reflection" or node.get("category") == "grounding_practice":
            summary.setdefault("display_category", "Personal Practice")
            subtype_value = "Grounding Practice" if node.get("category") == "grounding_practice" else "Reflection"
            summary.setdefault("practice_subtype", subtype_value)
            summary.setdefault("activity_subtype", subtype_value)
    return summary


def _content_key(item):
    """Use authored IDs first and normalized text as a legacy-safe fallback."""
    for field in ("item_id", "content_id", "id"):
        value = item.get(field)
        if value:
            return f"{field}:{value}"
    return re.sub(
        r"\s+",
        " ",
        str(item.get("content") or item.get("title") or "").strip(),
    ).casefold()


def _deduplicate_content(items):
    """Keep one complete approved chunk for each stable item or text value."""
    deduplicated = []
    seen_keys = set()
    seen_text = set()
    for item in items or []:
        if not isinstance(item, dict):
            continue
        candidate = dict(item)
        source = candidate.get("source")
        source_text = source.get("text") if isinstance(source, dict) else None
        content = str(candidate.get("content") or "").strip()
        if isinstance(source_text, str) and len(source_text.strip()) > len(content):
            candidate["content"] = source_text.strip()
            content = candidate["content"]
        key = _content_key(candidate)
        text_key = re.sub(r"\s+", " ", content).casefold()
        if key in seen_keys or (text_key and text_key in seen_text):
            continue
        seen_keys.add(key)
        if text_key:
            seen_text.add(text_key)
        deduplicated.append(candidate)
    return deduplicated


def rank_question_relevant_content(
    skill_id,
    nodes,
    nodes_by_id,
    query_terms,
    preferred_objective_id=None,
):
    """Return the highest-scoring approved content nodes for a skill."""
    relevant_content = []
    query_lower = " ".join(query_terms).casefold()
    objective_titles_map = {}
    for item in nodes:
        if item.get("type") in {"learning_objective", "objective_heading"}:
            obj_id = item.get("objective_id")
            if obj_id and obj_id not in objective_titles_map:
                objective_titles_map[obj_id] = item.get("title") or ""

    for node in nodes:
        node_title_lower = (node.get("title") or "").lower()
        if (
            node.get("type") != "content"
            or not belongs_to_skill(node, skill_id, nodes_by_id)
            or "unesco mgiep" in node_title_lower
            or "study guide (skills 1–8)" in node_title_lower
        ):
            continue

        node_text = f"{node.get('title', '')} {node.get('content', '')}".strip()
        base_score = score_text(node_text, query_terms)
        if base_score <= 0:
            continue

        obj_id = node.get("objective_id")
        parent_title = objective_titles_map.get(obj_id, "")
        text = f"{parent_title} {node_text}".strip()
        relevance_score = score_text(text, query_terms)
        raw_score = relevance_score
        if (
            relevance_score > 0
            and preferred_objective_id
            and obj_id == preferred_objective_id
        ):
            relevance_score += 15
        if (
            ("spark" in query_lower or "forest" in query_lower or "fire" in query_lower)
            and ("spark to forest fire" in text.casefold() or "forest fire" in text.casefold())
        ):
            relevance_score += 25
            raw_score += 25
        if "emotional awareness" in text.casefold() and "spark" in query_lower:
            relevance_score += 10
            raw_score += 10
        if relevance_score > 0:
            relevant_content.append((relevance_score, raw_score, node))

    relevant_content.sort(key=lambda item: (-item[0], item[2].get("id", "")))

    if preferred_objective_id:
        pref_nodes = [item for item in relevant_content if item[2].get("objective_id") == preferred_objective_id]
        other_nodes = [item for item in relevant_content if item[2].get("objective_id") != preferred_objective_id]
        other_nodes.sort(key=lambda item: (-item[1], item[2].get("id", "")))

        selected = []
        is_compound = bool(
            other_nodes
            and other_nodes[0][1] >= 2
            and (
                ({"resilient", "zone"}.issubset(query_terms) and ({"stuck", "high"}.issubset(query_terms) or {"stuck", "low"}.issubset(query_terms)))
                or ("compassion" in query_terms and any(t in query_terms for t in ["suffering", "agency", "empathic"]))
            )
        )
        if is_compound:
            selected.extend(pref_nodes[:3])
            selected.extend(other_nodes[: QUESTION_RELEVANT_CONTENT_LIMIT - len(selected)])
            if len(selected) < QUESTION_RELEVANT_CONTENT_LIMIT:
                selected.extend(pref_nodes[3 : 3 + (QUESTION_RELEVANT_CONTENT_LIMIT - len(selected))])
        else:
            selected.extend(pref_nodes[:QUESTION_RELEVANT_CONTENT_LIMIT])
            if len(selected) < QUESTION_RELEVANT_CONTENT_LIMIT:
                selected.extend(other_nodes[: QUESTION_RELEVANT_CONTENT_LIMIT - len(selected)])
    else:
        selected = relevant_content[:QUESTION_RELEVANT_CONTENT_LIMIT]

    return _deduplicate_content([
        node_summary(item[2])
        for item in selected
    ])


def _highlight_terms(highlighted_keywords):
    return {
        term
        for item in highlighted_keywords or []
        for term in get_terms(item.get("text", ""))
    }


def _direct_skill_groups(question, knowledge_base, highlighted_keywords=None):
    query_terms = expand_terms(question)
    highlighted_terms = _highlight_terms(highlighted_keywords)
    nodes_by_id = {
        node["id"]: node
        for node in knowledge_base
        if node.get("id")
    }
    chapters = [
        node for node in knowledge_base
        if node.get("type") == "chapter"
    ]
    groups = []

    for chapter in chapters:
        descendants = [
            node for node in knowledge_base
            if belongs_to_skill(node, chapter["id"], nodes_by_id)
        ]
        chapter_text = " ".join(
            f"{node.get('title', '')} {node.get('content', '')}"
            for node in descendants
        )
        score = score_text(chapter_text, query_terms)
        normalized_question = normalize_text(question).replace("-", " ")
        normalized_title = normalize_text(chapter.get("title", "")).replace("-", " ")
        for phrase in EXPLICIT_CONCEPT_PHRASES:
            if phrase in normalized_question and phrase in normalized_title:
                score += 40
            if phrase in normalized_question and any(
                phrase in normalize_text(node.get("title", "")).replace("-", " ")
                for node in descendants
                if node.get("type") == "learning_objective"
            ):
                score += 100
        curr_skill_id = curriculum_skill_id(chapter["id"], knowledge_base, nodes_by_id)
        if curr_skill_id == "skill_06" and ("forgiveness" in normalized_question or "forgive" in normalized_question or "forgiving" in normalized_question):
            score += 150
        if curr_skill_id == "skill_08" and "compassion" in normalized_question and any(w in normalized_question for w in ["component", "three component", "necessary", "noticing suffering", "agency", "levels"]):
            score += 150
        if curr_skill_id == "skill_04" and any(p in normalized_question for p in ["self compassion", "self-compassion", "thinking traps", "hedonic treadmill", "unrealistic expectations"]):
            score += 150
        if curr_skill_id == "skill_07" and (
            ("empathy" in normalized_question and "self compassion" not in normalized_question and "self-compassion" not in normalized_question)
            or any(p in normalized_question for p in ["empathic concern", "sympathy", "another person's feelings", "feelings of another", "understand someone else's feelings"])
        ):
            score += 150
        if curr_skill_id in {"skill_01", "skill_03"} and (
            "manage my emotions" in normalized_question
            or "manage emotions" in normalized_question
            or ("manage" in normalized_question and ("emotion" in normalized_question or "emotions" in normalized_question))
        ):
            score += 150
        if curr_skill_id == "skill_01" and any(p in normalized_question for p in ["calm the body", "calming the body", "body literacy", "resilient zone", "tracking", "grounding", "resourcing"]):
            score += 150
        if curr_skill_id == "skill_02" and any(p in normalized_question for p in ["puppy", "wandering mind", "playful puppy"]):
            score += 150
        if curr_skill_id == "skill_03" and (
            "emotional awareness" in normalized_question
            or any(p in normalized_question for p in ["selective filtering", "filtering", "space between"])
        ):
            score += 150
        if curr_skill_id == "skill_05" and (
            any(p in normalized_question for p in ["common humanity", "share in common", "human beings", "all human", "impartiality", "in group out group", "in-group", "treat people equally", "treat everyone identically", "fairness"])
            or "equal" in query_terms
        ):
            score += 150
        if query_terms and query_terms.issubset(get_terms(chapter.get("title", ""))):
            score += 50
        highlighted_overlap = len(highlighted_terms.intersection(query_terms))
        if highlighted_overlap:
            score += highlighted_overlap * 5
        if score <= 0:
            continue

        source_nodes = sorted(
            (
                node for node in descendants
                if node.get("type") in {"content", "learning_objective"}
                and score_text(
                    f"{node.get('title', '')} {node.get('content', '')}",
                    query_terms,
                ) > 0
            ),
            key=lambda node: (
                -score_text(
                    f"{node.get('title', '')} {node.get('content', '')}",
                    query_terms,
                ),
                node.get("id", ""),
            ),
        )
        groups.append({
            "skill_id": chapter["id"],
            "skill": chapter.get("title", ""),
            "score": score,
            "matched_keywords": sorted(
                get_terms(question).intersection(MEANINGFUL_CONCEPTS)
            ),
            "mappings": [],
            "source_nodes": [
                {
                    "id": node["id"],
                    "type": node.get("type"),
                    "title": node.get("title"),
                    "resolved": node_summary(node),
                }
                for node in source_nodes[:3]
            ],
        })

    return groups, query_terms


def _mapped_skill_groups(question, keyword_skill_map, nodes_by_id):
    """Build skill groups only from valid approved keyword mappings."""
    mappings, _, query_terms = find_skill_mapping(question, keyword_skill_map)
    groups_by_skill = {}

    for mapping in mappings:
        skill_id, source_node = resolve_skill_id(mapping, nodes_by_id)
        if not skill_id:
            continue
        group = groups_by_skill.setdefault(skill_id, {
            "skill_id": skill_id,
            "skill": mapping.get("skill") or nodes_by_id[skill_id].get("title"),
            "score": 0,
            "matched_keywords": set(),
            "mappings": [],
            "source_nodes": [],
        })
        group["score"] = max(group["score"], mapping["_relevance_score"])
        group["matched_keywords"].add(mapping.get("keyword"))
        group["mappings"].append(mapping)
        source_summary = {
            "id": mapping.get("source_node_id"),
            "type": mapping.get("source_node_type"),
            "title": mapping.get("source_node_title"),
        }
        if source_node:
            source_summary["resolved"] = node_summary(source_node)
        if source_summary not in group["source_nodes"]:
            group["source_nodes"].append(source_summary)

    return list(groups_by_skill.values()), query_terms, bool(mappings)


def _filter_skill_groups_by_query_intent(groups, normalized_question, knowledge_base, nodes_by_id):
    """Refine candidate skill groups based on unambiguous conceptual intent."""
    if not groups:
        return groups

    # If asking broadly about multiple distinct virtues/skills (e.g. empathy and compassion), retain all candidate groups
    if "empathy" in normalized_question and "compassion" in normalized_question and "self" not in normalized_question:
        return groups

    if "self compassion" in normalized_question or "self-compassion" in normalized_question:
        matched = [
            g for g in groups
            if curriculum_skill_id(g.get("skill_id"), knowledge_base, nodes_by_id) == "skill_04"
        ]
        if matched:
            return matched
    elif "compassion" in normalized_question and any(w in normalized_question for w in ["component", "three component", "necessary", "agency", "levels"]):
        matched = [
            g for g in groups
            if curriculum_skill_id(g.get("skill_id"), knowledge_base, nodes_by_id) == "skill_08"
        ]
        if matched:
            return matched
    elif "forgiveness" in normalized_question or "forgive" in normalized_question or "forgiving" in normalized_question:
        matched = [
            g for g in groups
            if curriculum_skill_id(g.get("skill_id"), knowledge_base, nodes_by_id) == "skill_06"
        ]
        if matched:
            return matched
    elif (
        ("empathy" in normalized_question and "self compassion" not in normalized_question and "self-compassion" not in normalized_question)
        or "empathic concern" in normalized_question
        or "another person's feelings" in normalized_question
        or "feelings of another" in normalized_question
        or "understand someone else's feelings" in normalized_question
        or ("sympathy" in normalized_question and "sympathetic joy" not in normalized_question)
    ):
        matched = [
            g for g in groups
            if curriculum_skill_id(g.get("skill_id"), knowledge_base, nodes_by_id) == "skill_07"
            or "empathic concern" in str(g.get("skill", "")).casefold()
        ]
        if matched:
            return matched
    elif (
        "manage my emotions" in normalized_question
        or "manage emotions" in normalized_question
        or ("manage" in normalized_question and ("emotion" in normalized_question or "emotions" in normalized_question))
    ):
        matched = [
            g for g in groups
            if curriculum_skill_id(g.get("skill_id"), knowledge_base, nodes_by_id) in {"skill_01", "skill_03"}
        ]
        if matched:
            return matched
    elif "emotional awareness" in normalized_question:
        matched = [
            g for g in groups
            if curriculum_skill_id(g.get("skill_id"), knowledge_base, nodes_by_id) == "skill_03"
        ]
        if matched:
            return matched
    elif "ethical mindfulness" in normalized_question:
        matched = [
            g for g in groups
            if curriculum_skill_id(g.get("skill_id"), knowledge_base, nodes_by_id) == "skill_02"
        ]
        if matched:
            return matched
    elif any(p in normalized_question for p in ["common humanity", "share in common", "human beings", "all human", "impartiality", "treat people equally", "treat everyone identically"]):
        matched = [
            g for g in groups
            if curriculum_skill_id(g.get("skill_id"), knowledge_base, nodes_by_id) == "skill_05"
        ]
        if matched:
            return matched

    return groups


def _normalize_objective_title(value):
    return " ".join(re.findall(r"[a-z0-9]+", str(value or "").lower()))


def match_explicit_objective_title(question, progress_structure):
    """Return (skill_id, objective_id) when the question names an approved objective title.

    progress_structure.json is the curriculum students progress against, and the
    chatbot asks for a chosen objective by its title ("I'd like to learn about
    <title>."). Semantic ranking uses content_skills.json titles, whose
    objective numbering differs for some skills, so a complete title named in
    the question is resolved here first. Titles shorter than three words are
    ignored, the longest match wins, and an equal-length tie between different
    objectives is treated as ambiguous (None).
    """
    if not isinstance(progress_structure, dict):
        return None
    normalized_question = f" {_normalize_objective_title(question)} "
    matches = []
    for chapter in progress_structure.get("chapters") or []:
        if not isinstance(chapter, dict):
            continue
        skill_id = chapter.get("chapter_id") or chapter.get("skill_id")
        allowed_objective_ids = set((CANONICAL_OBJECTIVE_IDS.get(skill_id) or {}).values())
        for objective in chapter.get("objectives") or []:
            if not isinstance(objective, dict):
                continue
            objective_id = objective.get("objective_id")
            title = _normalize_objective_title(objective.get("title"))
            if (
                not objective_id
                or objective_id not in allowed_objective_ids
                or len(title.split()) < 3
            ):
                continue
            if f" {title} " in normalized_question:
                matches.append((len(title), skill_id, objective_id))
    if not matches:
        return None
    matches.sort(key=lambda match: -match[0])
    if len(matches) > 1 and matches[0][0] == matches[1][0] and matches[0][1:] != matches[1][1:]:
        return None
    return matches[0][1], matches[0][2]


def process_student_question(
    question,
    knowledge_base,
    highlighted_keywords=None,
    progress_structure=None,
    use_semantic_intent=False,
):
    """
    Main Pedagogical Controller function.

    Student question
      → identify intent / skill (semantic intent when use_semantic_intent=True)
      → select learning objective
      → select activity
      → return a structured learning decision
    """
    knowledge_base = _merge_approved_skill_nodes(knowledge_base)
    nodes_by_id = {
        node["id"]: node
        for node in knowledge_base
        if node.get("id")
    }

    has_canonical_seek_kb = any(
        isinstance(node, dict)
        and node.get("type") == "chapter"
        and node.get("skill_id") in CANONICAL_OBJECTIVE_IDS
        for node in knowledge_base
    )
    if use_semantic_intent and has_canonical_seek_kb:
        from learning.semantic_intent import identify_seek_intent

        explicit_objective = match_explicit_objective_title(question, progress_structure)
        if explicit_objective:
            intent_result = {
                "status": "learning_path_selected",
                "intent_type": "seek_learning",
                "selected_skill_id": explicit_objective[0],
                "selected_objective_id": explicit_objective[1],
                "confidence": 1.0,
                "reasoning": "Student named an approved learning objective title.",
                "alternative_skill_ids": [],
                "clarification_needed": False,
                "clarification_question": None,
                "semantic_candidates": [],
            }
        else:
            intent_result = identify_seek_intent(
                question,
                knowledge_base=knowledge_base,
            )
        intent_status = intent_result.get("status")
        if intent_status == "no_match":
            return {
                "status": "no_match",
                "student_question": question,
                "intent_type": intent_result.get("intent_type"),
                "learning_objective": None,
                "recommended_activity": None,
                "question_relevant_content": [],
                "recommendations": [],
                "intent_classification": intent_result,
                "message": (
                    "I could not find approved SEEK content that addresses that "
                    "question. Please ask about a related learning topic."
                ),
            }
        if intent_status == "clarification_needed":
            return {
                "status": "clarification_needed",
                "clarification_needed": True,
                "student_question": question,
                "intent_type": intent_result.get("intent_type"),
                "learning_objective": None,
                "recommended_activity": None,
                "question_relevant_content": [],
                "recommendations": [],
                "alternative_skill_ids": intent_result.get("alternative_skill_ids", []),
                "intent_classification": intent_result,
                "message": intent_result.get("clarification_question") or (
                    "Could you clarify which SEEK skill you would like to learn about?"
                ),
            }

        selected_skill_id = intent_result.get("selected_skill_id")
        selected_objective_id = intent_result.get("selected_objective_id")
        if (
            selected_skill_id in CANONICAL_OBJECTIVE_IDS
            and selected_objective_id
            and selected_objective_id in set(CANONICAL_OBJECTIVE_IDS[selected_skill_id].values())
        ):
            chapter_node = next(
                (
                    node for node in knowledge_base
                    if node.get("type") == "chapter" and node.get("skill_id") == selected_skill_id
                ),
                None,
            )
            chapter_id = chapter_node["id"] if chapter_node else selected_skill_id
            skill_title = (chapter_node or {}).get("title") or selected_skill_id
            objective_node = next(
                (
                    node for node in knowledge_base
                    if node.get("type") == "learning_objective"
                    and node.get("skill_id") == selected_skill_id
                    and node.get("objective_id") == selected_objective_id
                ),
                None,
            ) or nodes_by_id.get(selected_objective_id)

            from learning.semantic_intent import expand_multilingual_seek_query
            retrieval_query = expand_multilingual_seek_query(question)
            query_terms = expand_terms(retrieval_query)
            activities = rank_learning_activities(
                chapter_id,
                objective_node,
                knowledge_base,
                nodes_by_id,
                query_terms,
                progress_structure,
            )
            activity = activities[0] if activities else None

            # Objective-strict content retrieval
            semantic_chunks = semantic_search(
                retrieval_query,
                knowledge_base,
                limit=QUESTION_RELEVANT_CONTENT_LIMIT,
                skill_id=selected_skill_id,
                objective_id=selected_objective_id,
            )
            question_relevant_content = _deduplicate_content([
                {
                    "id": item["id"],
                    "type": item.get("type", "content"),
                    "title": item.get("title", ""),
                    "content": item.get("content", ""),
                    "page": item.get("page"),
                    "skill_id": selected_skill_id,
                    "objective_id": selected_objective_id,
                }
                for item in semantic_chunks
                if item.get("skill_id") == selected_skill_id
                and item.get("objective_id") == selected_objective_id
            ])

            if not question_relevant_content:
                ranked_content = rank_question_relevant_content(
                    chapter_id,
                    knowledge_base,
                    nodes_by_id,
                    query_terms,
                    preferred_objective_id=selected_objective_id,
                )
                question_relevant_content = [
                    c for c in ranked_content
                    if (nodes_by_id.get(c.get("id")) or {}).get("skill_id") == selected_skill_id
                    and (nodes_by_id.get(c.get("id")) or {}).get("objective_id") == selected_objective_id
                ]

            skill_payload = {
                "id": chapter_id,
                "skill_id": selected_skill_id,
                "title": skill_title,
            }
            obj_payload = node_summary(objective_node) or {
                "id": selected_objective_id,
                "objective_id": selected_objective_id,
                "title": selected_objective_id,
            }
            act_payload = node_summary(activity)
            rec_entry = {
                "skill": skill_payload,
                "relevance_score": round(float(intent_result.get("confidence") or 0.0) * 100, 2),
                "matched_keywords": [],
                "source_nodes": [],
                "mappings": [],
                "learning_objective": obj_payload,
                "recommended_activity": act_payload,
                "activity_selection_reason": (
                    "selected_relevant_activity" if act_payload else "no_relevant_activity_for_selected_skill_and_question"
                ),
                "recommended_learning_items": [
                    node_summary(node) for node in activities[:3]
                ],
            }
            return {
                "status": "learning_path_selected",
                "student_question": question,
                "detected_emotion": detect_emotion(question),
                "learning_confirmation_required": not requests_actionable_help(question),
                "detected_terms": sorted(query_terms),
                "detected_keywords": [],
                "matched_keywords": [],
                "matched_skills": [rec_entry],
                "recommendations": [rec_entry],
                "matched_keyword": None,
                "skill": skill_payload,
                "topic": {"id": None, "title": None},
                "learning_objective": obj_payload,
                "recommended_activity": act_payload,
                "question_relevant_content": question_relevant_content,
                "source_page": question_relevant_content[0].get("page") if question_relevant_content else None,
                "intent_classification": intent_result,
            }
    has_mapping_records = any(
        isinstance(item, dict) and "mapping_status" in item
        for item in highlighted_keywords or []
    )
    if has_mapping_records:
        matched_groups, query_terms, has_matching_mappings = _mapped_skill_groups(
            question,
            highlighted_keywords,
            nodes_by_id,
        )
        direct_groups, direct_query_terms = _direct_skill_groups(
            question,
            knowledge_base,
            highlighted_keywords,
        )
        normalized_question = normalize_text(question).replace("-", " ")
        explicit_direct_groups = [
            group for group in direct_groups
            if any(
                phrase in normalized_question
                and any(
                    phrase in normalize_text(
                        source.get("title", "")
                    ).replace("-", " ")
                    for source in group.get("source_nodes", [])
                )
                for phrase in EXPLICIT_CONCEPT_PHRASES
            )
        ]
        explicit_direct_groups = _filter_skill_groups_by_query_intent(
            explicit_direct_groups or direct_groups,
            normalized_question,
            knowledge_base,
            nodes_by_id,
        )
        if explicit_direct_groups != direct_groups:
            matched_groups = explicit_direct_groups
            query_terms = direct_query_terms
        if not has_matching_mappings:
            matched_groups, query_terms = _direct_skill_groups(
                question,
                knowledge_base,
                highlighted_keywords,
            )
            matched_groups = _filter_skill_groups_by_query_intent(
                matched_groups,
                normalized_question,
                knowledge_base,
                nodes_by_id,
            )
    else:
        matched_groups, query_terms = _direct_skill_groups(
            question,
            knowledge_base,
            highlighted_keywords,
        )
        has_matching_mappings = False
        normalized_question = normalize_text(question).replace("-", " ")
        matched_groups = _filter_skill_groups_by_query_intent(
            matched_groups,
            normalized_question,
            knowledge_base,
            nodes_by_id,
        )

    if not query_terms.intersection(MEANINGFUL_CONCEPTS):
        return {
            "status": "no_match",
            "student_question": question,
            "learning_objective": None,
            "recommended_activity": None,
            "question_relevant_content": [],
            "recommendations": [],
            "message": (
                "I could not find approved SEEK content that addresses that "
                "question. Please ask about a related learning topic."
            ),
        }

    if not matched_groups and not (
        has_mapping_records and has_matching_mappings
    ):
        semantic_results = semantic_search(question, knowledge_base, limit=5)
        semantic_results = [
            item for item in semantic_results
            if score_text(
                f"{item.get('title', '')} {item.get('content', '')}",
                query_terms,
            ) > 0
        ]
        if semantic_results:
            primary_skill_id = None
            if semantic_results[0].get("skill_id"):
                primary_skill_id = semantic_results[0]["skill_id"]
                selected_node = nodes_by_id.get(primary_skill_id)
                if not selected_node or selected_node.get("type") != "chapter":
                    chapter = next(
                        (
                            node for node in knowledge_base
                            if node.get("type") == "chapter"
                            and node.get("skill_id") == primary_skill_id
                        ),
                        None,
                    )
                    if chapter:
                        primary_skill_id = chapter["id"]
            if primary_skill_id:
                if not matched_groups:
                    matched_groups = [{
                        "skill_id": primary_skill_id,
                        "skill": next((node.get("title", "") for node in knowledge_base if node.get("id") == primary_skill_id), "Skill"),
                        "score": 1.0,
                        "matched_keywords": sorted(get_terms(question).intersection(MEANINGFUL_CONCEPTS | set(CONCEPT_ALIASES))),
                        "mappings": [],
                        "source_nodes": [{
                            "id": item["id"],
                            "type": item["type"],
                            "title": item["title"],
                            "resolved": {
                                "id": item["id"],
                                "type": item["type"],
                                "title": item["title"],
                                "content": item.get("content"),
                                "page": item.get("page"),
                            },
                        } for item in semantic_results[:3]],
                    }]

    if not matched_groups:
        return {
            "status": "no_match",
            "student_question": question,
            "message": (
                "I could not find a suitable topic in the approved "
                "SEEK learning content. Please choose an empathy skill "
                "or ask about a related learning topic."
            )
        }

    recommendations = []
    for group in matched_groups:
        objectives = rank_learning_objectives(
            group["skill_id"],
            knowledge_base,
            nodes_by_id,
            query_terms,
            progress_structure,
        )
        objective = objectives[0] if objectives else None
        activities = rank_learning_activities(
            group["skill_id"],
            objective,
            knowledge_base,
            nodes_by_id,
            query_terms,
            progress_structure,
        )
        objective_score = (
            score_text(f"{objective.get('title', '')} {objective.get('content', '')}", query_terms)
            if objective else 0
        )
        activity = activities[0] if activities and (
            progress_structure
            or score_text(
                f"{activities[0].get('title', '')} {activities[0].get('content', '')}",
                query_terms,
            ) > 0
        ) else None
        activity_reason = (
            "selected_relevant_activity"
            if activity
            else "no_relevant_activity_for_selected_skill_and_question"
        )
        canonical_skill_id = curriculum_skill_id(
            group["skill_id"],
            knowledge_base,
            nodes_by_id,
        )
        question_terms_set = get_terms(question)
        has_exact_multiword = any(
            len(get_terms(m.get("keyword", ""))) >= 2
            and get_terms(m.get("keyword", "")).issubset(question_terms_set)
            for m in group["mappings"]
        )
        skill_title_terms = get_terms(group.get("skill", ""))
        has_title_match = bool(
            question_terms_set.intersection(MEANINGFUL_CONCEPTS).intersection(skill_title_terms)
        )
        role_ranks = {
            "primary": 0,
            "supporting": 1,
            "related": 2,
            "incidental": 4,
        }
        best_role_rank = min(
            (role_ranks.get(m.get("concept_role"), 3) for m in group["mappings"]),
            default=3,
        )
        recommendations.append({
            "skill": {
                "id": group["skill_id"],
                "skill_id": canonical_skill_id,
                "title": group["skill"],
            },
            "relevance_score": (
                group["score"]
                + objective_score
            ),
            "_rank_key": (
                0 if has_exact_multiword else 1,
                0 if has_title_match else 1,
                best_role_rank,
                - (group["score"] + objective_score),
                not bool(objective),
                not bool(activity),
            ),
            "matched_keywords": sorted(k for k in group["matched_keywords"] if k),
            "source_nodes": group["source_nodes"],
            "mappings": [
                {key: value for key, value in mapping.items() if not key.startswith("_")}
                for mapping in group["mappings"]
            ],
            "learning_objective": node_summary(objective),
            "recommended_activity": node_summary(activity),
            "activity_selection_reason": activity_reason,
            "recommended_learning_items": [
                node_summary(node) for node in activities[:3]
                if score_text(f"{node.get('title', '')} {node.get('content', '')}", query_terms) > 0
            ],
        })

    recommendations.sort(key=lambda item: item["_rank_key"])

    if len(recommendations) > 1:
        top, second = recommendations[0], recommendations[1]
        is_multi_skill_query = (
            "empathy" in normalized_question
            and "compassion" in normalized_question
            and "self" not in normalized_question
        )
        # Only treat as genuinely ambiguous when the top two distinct skills tie
        # across specificity, title match, concept role, and relevance score.
        if (
            not is_multi_skill_query
            and top["_rank_key"][:5] == second["_rank_key"][:5]
            and top["skill"]["skill_id"] != second["skill"]["skill_id"]
        ):
            for item in recommendations:
                item.pop("_rank_key", None)
            candidate_titles = [
                r["skill"]["title"]
                for r in recommendations[:3]
                if r["relevance_score"] == top["relevance_score"]
            ]
            return {
                "status": "no_match",
                "clarification_needed": True,
                "student_question": question,
                "learning_objective": None,
                "recommended_activity": None,
                "question_relevant_content": [],
                "recommendations": recommendations,
                "message": (
                    "Your question could apply to multiple SEEK skills: "
                    + ", ".join(candidate_titles)
                    + ". Which skill would you like to explore?"
                ),
            }

    for item in recommendations:
        item.pop("_rank_key", None)

    primary = recommendations[0]
    primary_canonical_skill = primary["skill"].get("skill_id")
    selected_objective_id = (
        (primary.get("learning_objective") or {}).get("objective_id")
        or (primary.get("learning_objective") or {}).get("id")
    )
    if (
        primary_canonical_skill in CANONICAL_OBJECTIVE_IDS
        and selected_objective_id
        and selected_objective_id not in set(CANONICAL_OBJECTIVE_IDS[primary_canonical_skill].values())
    ):
        return {
            "status": "no_match",
            "student_question": question,
            "learning_objective": None,
            "recommended_activity": None,
            "question_relevant_content": [],
            "recommendations": [],
            "message": (
                "I could not validate a matching SEEK skill and objective for "
                "that question. Please clarify which skill you want to learn."
            ),
        }
    question_relevant_content = rank_question_relevant_content(
        primary["skill"]["id"],
        knowledge_base,
        nodes_by_id,
        query_terms,
        preferred_objective_id=selected_objective_id,
    )
    if not question_relevant_content and not (
        has_mapping_records and recommendations
    ):
        question_relevant_content = rank_question_relevant_content(
            primary["skill"]["id"],
            knowledge_base,
            nodes_by_id,
            query_terms,
        )

    if not question_relevant_content and not (
        has_mapping_records and recommendations
    ):
        semantic_results = semantic_search(
            question,
            knowledge_base,
            limit=QUESTION_RELEVANT_CONTENT_LIMIT,
            skill_id=primary["skill"]["id"],
        )
        semantic_results = [
            item for item in semantic_results
            if not selected_objective_id
            or (
                item.get("objective_id") == selected_objective_id
                and score_text(
                    f"{item.get('title', '')} {item.get('content', '')}",
                    query_terms,
                ) > 0
            )
        ]
        if semantic_results:
            question_relevant_content = _deduplicate_content([
                {
                    "id": item["id"],
                    "type": item["type"],
                    "title": item["title"],
                    "content": item["content"],
                    "page": item["page"],
                }
                for item in semantic_results
            ])

    if not question_relevant_content and not (
        has_mapping_records and recommendations
    ):
        return {
            "status": "no_match",
            "student_question": question,
            "learning_objective": None,
            "recommended_activity": None,
            "question_relevant_content": [],
            "recommendations": [],
            "message": (
                "I could not find approved SEEK content that addresses that "
                "question. Please ask about a related learning topic."
            ),
        }

    return {
        "status": "learning_path_selected",
        "student_question": question,
        "detected_emotion": detect_emotion(question),
        "learning_confirmation_required": not requests_actionable_help(question),

        "detected_terms": sorted(query_terms),
        "detected_keywords": sorted(
            get_terms(question).intersection(
                MEANINGFUL_CONCEPTS
                | set(CONCEPT_ALIASES)
            )
        ),
        "matched_keywords": sorted({
            keyword
            for recommendation in recommendations
            for keyword in recommendation["matched_keywords"]
        }),
        "matched_skills": recommendations,
        "recommendations": recommendations,

        "matched_keyword": (
            primary["matched_keywords"][0]
            if primary["matched_keywords"] else None
        ),

        "skill": primary["skill"],

        "topic": {
            "id": None,
            "title": None,
        },

        "learning_objective": primary["learning_objective"],
        "recommended_activity": primary["recommended_activity"],
        "question_relevant_content": question_relevant_content,

        "source_page": (
            (primary["source_nodes"][0].get("resolved") or {}).get("page")
            if primary["source_nodes"] else None
        )
    }


def _suggestion_target_for_progress(
    learning_context,
    knowledge_base,
    progress_documents,
    progress_structure,
):
    """Select the next saved-progress objective and its approved SEEK content."""
    knowledge_base = _merge_approved_skill_nodes(knowledge_base)
    if (
        not isinstance(progress_documents, list)
        or any(not isinstance(document, dict) for document in progress_documents)
        or not isinstance(progress_structure, dict)
    ):
        return None

    selected_objective = learning_context.get("learning_objective") or {}
    current_objective_id = (
        selected_objective.get("objective_id") or selected_objective.get("id")
    )
    selected_skill = learning_context.get("skill") or {}
    skill_id = selected_skill.get("skill_id") or selected_skill.get("id")
    nodes_by_id = {
        node.get("id"): node
        for node in knowledge_base
        if isinstance(node, dict) and node.get("id")
    }
    skill_node = nodes_by_id.get(skill_id) or {}
    chapter_id = (
        selected_objective.get("skill_id")
        or skill_node.get("skill_id")
        or skill_id
    )
    chapters = progress_structure.get("chapters", [])
    if not isinstance(chapters, list) or any(
        not isinstance(chapter, dict) for chapter in chapters
    ):
        return None
    chapter_index = next(
        (
            index
            for index, chapter in enumerate(chapters)
            if chapter.get("chapter_id") == chapter_id
        ),
        None,
    )
    if chapter_index is None or not current_objective_id:
        return None

    current_progress = next(
        (
            document
            for document in progress_documents
            if document.get("skill_id") == chapter_id
        ),
        None,
    )
    if current_progress is None:
        return None
    completed_current = current_progress.get("completed_objective_ids")
    if not isinstance(completed_current, list):
        return None
    if current_objective_id not in set(completed_current):
        return None

    current_chapter = chapters[chapter_index]
    current_objectives = current_chapter.get("objectives", [])
    if not isinstance(current_objectives, list) or any(
        not isinstance(objective, dict) for objective in current_objectives
    ):
        return None
    objective_index = next(
        (
            index
            for index, objective in enumerate(current_objectives)
            if objective.get("objective_id") == current_objective_id
        ),
        None,
    )
    if objective_index is None:
        return None

    for index in range(chapter_index, len(chapters)):
        chapter = chapters[index]
        progress = next(
            (
                document
                for document in progress_documents
                if document.get("skill_id") == chapter.get("chapter_id")
            ),
            None,
        )
        start = objective_index + 1 if index == chapter_index else 0
        objectives = chapter.get("objectives", [])
        if not isinstance(objectives, list) or any(
            not isinstance(objective, dict) for objective in objectives
        ):
            return None
        future_completed = (
            progress.get("completed_objective_ids", [])
            if progress is not None
            else []
        )
        if not isinstance(future_completed, list):
            return None
        completed_ids = set(future_completed)
        for objective in objectives[start:]:
            objective_id = objective.get("objective_id")
            if not objective_id or objective_id in completed_ids:
                continue
            approved_content = [
                node_summary(node)
                for node in knowledge_base
                if isinstance(node, dict)
                and node.get("type") == "content"
                and node.get("objective_id") == objective_id
                and (
                    node.get("skill_id") == chapter.get("chapter_id")
                    or belongs_to_skill(
                        node,
                        chapter.get("chapter_id"),
                        nodes_by_id,
                    )
                )
            ][:QUESTION_RELEVANT_CONTENT_LIMIT]
            if approved_content:
                return {
                    "skill": {
                        "id": chapter.get("chapter_id"),
                        "skill_id": chapter.get("chapter_id"),
                        "title": chapter.get("title"),
                    },
                    "learning_objective": {
                        "id": objective_id,
                        "objective_id": objective_id,
                        "skill_id": chapter.get("chapter_id"),
                        "type": "learning_objective",
                        "title": objective.get("title"),
                        "content": objective.get("content"),
                    },
                    "recommended_activity": next(
                        (
                            {
                                "id": item.get("item_id"),
                                "skill_id": chapter.get("chapter_id"),
                                "objective_id": objective_id,
                                "type": item.get("type"),
                                "title": item.get("title") or item.get("question"),
                                "content": (
                                    item.get("content")
                                    or item.get("instructions")
                                    or item.get("question")
                                ),
                                "page": item.get("page"),
                            }
                            for item in objective.get("items", [])
                            if item.get("type") in {"activity", "practice", "reflection"}
                            and item.get("item_id")
                        ),
                        None,
                    ),
                    "question_relevant_content": approved_content,
                }
            return None
        objective_index = -1

    return None


def answer_student_question(
    question,
    knowledge_base,
    highlighted_keywords=None,
    answer_style="short",
    progress_documents=None,
    progress_structure=None,
):
    if answer_style not in VALID_ANSWER_STYLES:
        raise ValueError("answer_style must be 'short' or 'long'.")

    # 1. Your Pedagogical Controller makes all learning decisions.
    learning_context = process_student_question(
        question,
        knowledge_base,
        highlighted_keywords,
        progress_structure,
    )
    learning_context["answer_style"] = answer_style

    # 2. If the controller could not find an approved lesson,
    #    return its own message. Gemini is not called.
    if learning_context["status"] != "learning_path_selected":
        learning_context["suggested_questions"] = []
        return learning_context

    objective = learning_context.get("learning_objective") or {}
    objective_id = objective.get("objective_id") or objective.get("id")
    chatbot_practice = CHATBOT_PRACTICES.get(objective_id)
    if chatbot_practice and not learning_context.get("recommended_activity"):
        skill = learning_context.get("skill") or {}
        learning_context["recommended_activity"] = {
            **chatbot_practice,
            "id": chatbot_practice["item_id"],
            "skill_id": skill.get("id") or skill.get("skill_id"),
            "objective_id": objective_id,
        }

    suggestion_target = _suggestion_target_for_progress(
        learning_context,
        knowledge_base,
        progress_documents,
        progress_structure,
    )
    responder_context = learning_context
    if suggestion_target:
        learning_context["suggestion_learning_objective"] = suggestion_target[
            "learning_objective"
        ]
        learning_context["suggestion_relevant_content"] = suggestion_target[
            "question_relevant_content"
        ]
        responder_context = {
            **learning_context,
            "suggestion_learning_objective": learning_context[
                "suggestion_learning_objective"
            ],
            "suggestion_relevant_content": learning_context[
                "suggestion_relevant_content"
            ],
        }
        learning_context["learning_objective"] = suggestion_target[
            "learning_objective"
        ]
        learning_context["recommended_activity"] = next(
            (
                item for item in (
                    suggestion_target.get("recommended_activity"),
                )
                if item
            ),
            None,
        )

    # 3. Gemini receives the selected lesson and, when completed, the next
    #    incomplete objective for suggestions in the same request.
    gemini_response = generate_educational_response(responder_context, answer_style)

    # 4. Return the decision and the four separately-presented learning steps.
    return {
        "learning_context": learning_context,
        "answer": gemini_response["answer"],
        "steps": gemini_response["steps"],
        "suggested_questions": gemini_response.get("suggested_questions", []),
    }


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parents[2]

    knowledge_base = load_json(
        BASE_DIR / "output" / "knowledge_base.json"
    )

    highlighted_keywords = load_json(
        BASE_DIR / "output" / "highlighted_keywords.json"
    )

    question = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "I feel overwhelmed before exams. How can I calm down?"
    )

    result = answer_student_question(
        question,
        knowledge_base,
        highlighted_keywords
    )

    print(json.dumps(result, indent=4, ensure_ascii=False))
