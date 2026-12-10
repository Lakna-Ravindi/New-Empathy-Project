"""Conservative mapping of extracted knowledge nodes to authored objectives."""

from __future__ import annotations

import re
from typing import Any, Iterable


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "the", "their", "this",
    "to", "we", "what", "when", "with", "you", "your", "will", "able",
    "apply", "define", "describe", "discuss", "explain", "identify", "name",
    "recognize", "use", "understand", "learn", "develop", "practice",
}

NON_CONTENT_TYPES = {"chapter", "module", "topic", "objective_heading"}

# Authoritative topic-title and content cues for nodes whose parent_id points to a topic
# rather than a learning_objective node. Only used when skill_id matches canonically.
_TOPIC_OBJECTIVE_HINTS: dict[tuple[str, str], str] = {
    ("skill_01", "build your own resource"): "obj_01_04",
    ("skill_02", "late assignment submission"): "obj_02_05",
    ("skill_02", "debrief"): "obj_02_02",
    ("skill_02", "drag and drop"): "obj_02_02",
    ("skill_03", "precondition"): "obj_03_02",
    ("skill_03", "event"): "obj_03_02",
    ("skill_03", "perception database"): "obj_03_02",
    ("skill_04", "worked example"): "obj_04_02",
    ("skill_04", "unrealistic expectations activity"): "obj_04_06",
    ("skill_04", "scenarios"): "obj_04_06",
    ("skill_04", "types of unrealistic expectations"): "obj_04_02",
    ("skill_04", "write a letter to a friend activity"): "obj_04_04",
    ("skill_05", "stereotype"): "obj_05_03",
    ("skill_06", "focus on what others have not done"): "obj_06_06",
    ("skill_06", "focus on what one has learned through the experience"): "obj_06_06",
}

_CONTENT_OBJECTIVE_RULES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("skill_05", ("about label", "labels"), "obj_05_04"),
    ("skill_05", ("insights emerged", "our identities", "first meet us"), "obj_05_01"),
    ("skill_06", ("recent meal", "rice and dhal", "canteen", "estimated people", "counts the roles", "for each role", "12 roles", "21 people", "use below template"), "obj_06_04"),
    ("skill_06", ("negative experiences can teach", "post-traumatic growth"), "obj_06_06"),
)

CANONICAL_OBJECTIVE_IDS = {
    "skill_01": {1: "obj_01_01", 2: "obj_01_05", 3: "obj_01_02",
                 4: "obj_01_06", 5: "obj_01_03", 6: "obj_01_04"},
    "skill_02": {1: "obj_02_01", 2: "obj_02_02", 3: "obj_02_03",
                 4: "obj_02_04", 5: "obj_02_05"},
    "skill_03": {1: "obj_03_01", 2: "obj_03_05", 3: "obj_03_06",
                 4: "obj_03_02", 5: "obj_03_03", 6: "obj_03_04"},
    "skill_04": {1: "obj_04_01", 2: "obj_04_02", 3: "obj_04_05",
                 4: "obj_04_06", 5: "obj_04_07", 6: "obj_04_03",
                 7: "obj_04_04"},
    # PDF objective number -> canonical id. Existing ids are reused for the
    # semantically matching content_skills objective; extra PDF objectives
    # get the supplementary ids (_05/_06) registered in agents/state.py.
    "skill_05": {1: "obj_05_03",   # Define bias
                 2: "obj_05_01",   # What all humans have in common
                 3: "obj_05_02",   # Impartiality and common humanity
                 4: "obj_05_04",   # Explicit/implicit bias, weakening it
                 5: "obj_05_05"},  # Tools to cultivate impartiality
    "skill_06": {1: "obj_06_01",   # Define forgiveness
                 2: "obj_06_02",   # Strategies to practice forgiveness
                 3: "obj_06_05",   # Thinking traps to forgiveness
                 4: "obj_06_03",   # Define gratitude
                 5: "obj_06_06",   # Strategies to cultivate gratitude
                 6: "obj_06_04"},  # Apply tools (incl. Naikan practice)
    "skill_07": {1: "obj_07_01",   # Define empathy vs sympathy
                 2: "obj_07_02",   # Affective and cognitive empathy
                 3: "obj_07_03",   # Thinking traps against empathy
                 4: "obj_07_05",   # Significance of empathic concern
                 5: "obj_07_06",   # Empathic distress strategies
                 6: "obj_07_04"},  # Sympathetic joy
    "skill_08": {1: "obj_08_01",   # Define Compassion
                 2: "obj_08_02",   # Identify Thinking Traps to Compassion
                 3: "obj_08_03",   # Recognize Compassion Is Not a Weakness
                 4: "obj_08_04",   # Explain the Three Necessary Components of Compassion
                 5: "obj_08_05"},  # Demonstrate Techniques for Different Groups
}
def _tokens(value: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", value.lower())
        if token not in STOP_WORDS and len(token) > 2
    }


def _node_text(node: dict[str, Any]) -> str:
    return " ".join(
        str(node.get(field, ""))
        for field in ("title", "content")
        if node.get(field)
    )


def _flatten_objectives(content_skills: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    objectives = []
    for skill in content_skills:
        for objective in skill.get("objectives", []):
            objectives.append({
                "skill_id": skill.get("skill_id"),
                "skill_title": skill.get("skill_title", ""),
                "key_concepts": skill.get("key_concepts", []),
                **objective,
            })
    return objectives


def _skill_id_for_node(node, nodes_by_id, skills):
    current = node
    visited = set()
    while current and current.get("id") not in visited:
        visited.add(current.get("id"))
        if current.get("type") == "chapter":
            title = current.get("title", "")
            number = re.search(r"skill\s+(\d+)", title, re.IGNORECASE)
            if number:
                candidate = f"skill_{int(number.group(1)):02d}"
                if any(skill.get("skill_id") == candidate for skill in skills):
                    return candidate
            title_tokens = _tokens(title)
            for skill in skills:
                if title_tokens & _tokens(skill.get("skill_title", "")):
                    return skill.get("skill_id")
            return None
        current = nodes_by_id.get(current.get("parent_id"))
    return None



def _pdf_objective_number(node):
    """Extract objective number from explicit or numbered PDF objectives."""
    text = str(node.get("title", "") or node.get("content", ""))
    match_comb = re.search(
        r"\bobjective\s+(\d+)\s*(?:&|and)\s*objective\s+(\d+)\b",
        text,
        re.IGNORECASE,
    )
    if match_comb:
        return int(match_comb.group(1))
    match = re.search(r"\bobjective\s+(\d+)\b", text, re.IGNORECASE)
    if not match:
        match = re.match(r"\s*(\d+)[.)]\s+", text)
    return int(match.group(1)) if match else None


def _is_explicit_pdf_objective(node):
    text = str(node.get("title", "") or node.get("content", ""))
    return bool(re.search(r"\bobjective\s+\d+\b", text, re.IGNORECASE))


def _objective_id_for_number(skill_id: str | None, number: int | None) -> str | None:
    return CANONICAL_OBJECTIVE_IDS.get(skill_id, {}).get(number)


def _nearest_objective(node, nodes_by_id):
    current = node
    visited = set()
    while current and current.get("id") not in visited:
        visited.add(current.get("id"))
        if current.get("type") == "learning_objective":
            return current
        current = nodes_by_id.get(current.get("parent_id"))
    return None


def _nearest_topic(node, nodes_by_id):
    current = node
    visited = set()
    while current and current.get("id") not in visited:
        visited.add(current.get("id"))
        if current.get("type") == "topic":
            return current
        current = nodes_by_id.get(current.get("parent_id"))
    return None


def _score_text_against_objective(text: str, objective: dict[str, Any]):
    node_tokens = _tokens(text)
    title_tokens = _tokens(objective.get("objective_title", ""))
    concept_tokens = _tokens(" ".join(objective.get("key_concepts", [])))
    title_overlap = len(node_tokens & title_tokens)
    concept_overlap = len(node_tokens & concept_tokens)
    return title_overlap * 3 + concept_overlap, title_overlap, concept_overlap


def _score(node, objective):
    return _score_text_against_objective(_node_text(node), objective)


def map_nodes_to_objectives(nodes, content_skills):
    """Annotate nodes without forcing low-confidence objective assignments."""
    skills = list(content_skills)
    objectives = _flatten_objectives(skills)
    nodes_by_id = {node.get("id"): node for node in nodes}
    objectives_by_id = {
        objective.get("objective_id"): objective
        for objective in objectives
        if objective.get("objective_id")
    }
    objectives_by_skill: dict[str, list[dict[str, Any]]] = {}
    for objective in objectives:
        sk = objective.get("skill_id")
        if sk:
            objectives_by_skill.setdefault(sk, []).append(objective)

    chapter_obj_counter: dict[str, int] = {}

    # First pass: resolve chapters, headings, and learning_objective nodes
    for node in nodes:
        node["skill_id"] = None
        node["objective_id"] = None
        node["match_status"] = "unassigned"

        skill_id = _skill_id_for_node(node, nodes_by_id, skills)

        if node.get("type") == "chapter":
            node["skill_id"] = skill_id
            node["match_status"] = "not_applicable"
            continue

        if node.get("type") in NON_CONTENT_TYPES:
            node["skill_id"] = skill_id
            node["match_status"] = "not_applicable"
            continue

        if node.get("type") == "learning_objective":
            heading_number = _pdf_objective_number(node) or node.get("objective_number")
            if heading_number is None and skill_id:
                chapter_obj_counter[skill_id] = chapter_obj_counter.get(skill_id, 0) + 1
                heading_number = chapter_obj_counter[skill_id]
            target_id = _objective_id_for_number(skill_id, heading_number)
            if target_id:
                node["skill_id"] = skill_id
                node["objective_id"] = target_id
                node["match_status"] = "matched"
                # Enrich objective title for downstream scoring if missing/different
                if target_id in objectives_by_id:
                    existing_title = objectives_by_id[target_id].get("objective_title", "")
                    node_title = str(node.get("title") or node.get("content") or "").strip()
                    if node_title and node_title.lower() not in existing_title.lower():
                        objectives_by_id[target_id] = {
                            **objectives_by_id[target_id],
                            "objective_title": f"{existing_title} {node_title}".strip(),
                        }
                        for idx, obj in enumerate(objectives_by_skill.get(skill_id, [])):
                            if obj.get("objective_id") == target_id:
                                objectives_by_skill[skill_id][idx] = objectives_by_id[target_id]
            else:
                node["skill_id"] = skill_id
                node["match_status"] = "review"
            continue

    # Second pass: resolve content/activity/practice/reflection/assessment nodes
    for node in nodes:
        if node.get("type") in ({"chapter", "learning_objective"} | NON_CONTENT_TYPES):
            continue

        skill_id = _skill_id_for_node(node, nodes_by_id, skills)
        parent_objective = _nearest_objective(node, nodes_by_id)
        if parent_objective:
            parent_skill = _skill_id_for_node(parent_objective, nodes_by_id, skills)
            objective_number = _pdf_objective_number(parent_objective) or parent_objective.get("objective_number")
            objective_id = _objective_id_for_number(parent_skill, objective_number) or parent_objective.get("objective_id")
            if objective_id:
                node["skill_id"] = parent_skill
                node["objective_id"] = objective_id
                node["match_status"] = "matched"
                continue

        if skill_id:
            node["skill_id"] = skill_id
            skill_objs = objectives_by_skill.get(skill_id, [])
            parent_topic = _nearest_topic(node, nodes_by_id)
            topic_title_norm = re.sub(r"[^a-z0-9\s]", " ", (parent_topic or {}).get("title", "").lower())
            topic_title_norm = " ".join(topic_title_norm.split())
            combined_text = _node_text(node)
            if parent_topic:
                combined_text = f"{_node_text(parent_topic)} {combined_text}"
            combined_lower = combined_text.lower()

            if skill_objs:
                scored = [
                    (_score_text_against_objective(combined_text, obj), obj)
                    for obj in skill_objs
                ]
                best_tuple, best_obj = max(scored, key=lambda item: (item[0][0], item[0][1]))
                if best_tuple[0] >= 3:
                    node["objective_id"] = best_obj.get("objective_id")
                    node["match_status"] = "matched"
                    continue

            # 2a. Explicit content rules within the verified skill (when keyword score < 3)
            rule_obj_id = None
            node_title_stripped = str(node.get("title") or "").strip().lower()
            if skill_id == "skill_06" and topic_title_norm.startswith("focus on what one has learned") and node_title_stripped in {"activity", "for example"}:
                rule_obj_id = "obj_06_04"
            if not rule_obj_id:
                for r_skill, r_phrases, r_obj in _CONTENT_OBJECTIVE_RULES:
                    if r_skill == skill_id and any(phrase in combined_lower for phrase in r_phrases):
                        if any(o.get("objective_id") == r_obj for o in skill_objs):
                            rule_obj_id = r_obj
                            break
            if rule_obj_id:
                node["objective_id"] = rule_obj_id
                node["match_status"] = "matched"
                continue

            # 2b. Authoritative topic-to-objective hints within the verified skill (when keyword score < 3)
            topic_hint_obj = None
            if topic_title_norm:
                for (h_skill, h_topic), h_obj in _TOPIC_OBJECTIVE_HINTS.items():
                    if h_skill == skill_id and (topic_title_norm == h_topic or topic_title_norm.startswith(h_topic)):
                        if any(o.get("objective_id") == h_obj for o in skill_objs):
                            topic_hint_obj = h_obj
                            break
            if topic_hint_obj:
                node["objective_id"] = topic_hint_obj
                node["match_status"] = "matched"
                continue

            node["match_status"] = "review"
            continue

    return nodes, objectives_by_id
