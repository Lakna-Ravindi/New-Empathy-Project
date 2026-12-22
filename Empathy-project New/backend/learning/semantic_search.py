import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv

try:
    from google import genai
    from google.genai import types
except ImportError:  # pragma: no cover - optional dependency in local tests
    genai = None
    types = None


BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / "backend" / ".env")
CACHE_DIR = BASE_DIR / "backend" / ".cache"
CACHE_PATH = CACHE_DIR / "semantic_search_cache.json"

_DEFAULT_MODEL = "gemini-embedding-001"
_EMBEDDING_RETRY_AFTER = 0.0
_EMBEDDING_COOLDOWN_SECONDS = 30.0
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "how", "i", "if", "in", "is", "it", "its", "me", "my",
    "of", "on", "or", "she", "that", "the", "their", "them", "they", "this",
    "to", "us", "was", "we", "what", "when", "where", "which", "who", "why",
    "with", "you", "your"
}


def _cache_dir() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR


def _stable_content_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _normalize_tokens(text: str) -> list[str]:
    if not text:
        return []
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [word for word in words if (len(word) > 2 or word.isdigit()) and word not in _STOP_WORDS]


SEARCHABLE_NODE_TYPES = {
    "content",
    "activity",
    "practice",
    "reflection",
    "assessment",
    "example",
}


def _content_text(node: dict) -> str:
    if not isinstance(node, dict):
        return ""
    parts = [node.get("title", ""), node.get("content", "")]
    return " ".join(part for part in parts if isinstance(part, str) and part.strip())


def _flatten_content(knowledge_base: Iterable[dict]) -> list[dict]:
    content_nodes = []
    for node in knowledge_base or []:
        if not isinstance(node, dict):
            continue
        if node.get("type") not in SEARCHABLE_NODE_TYPES:
            continue
        text = _content_text(node)
        if not text.strip():
            continue
        item = dict(node)
        item["_search_text"] = text.strip()
        content_nodes.append(item)
    return content_nodes


def _load_cache() -> dict:
    try:
        with CACHE_PATH.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if isinstance(payload, dict):
            return payload
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    return {}


def _save_cache(cache: dict) -> None:
    _cache_dir()
    with CACHE_PATH.open("w", encoding="utf-8") as file:
        json.dump(cache, file, ensure_ascii=False, indent=2)


def _local_vector(text: str) -> Counter:
    tokens = Counter(_normalize_tokens(text))
    if not tokens:
        return Counter()
    return tokens


def _cosine_similarity(vec_a, vec_b) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if isinstance(vec_a, Counter) and isinstance(vec_b, Counter):
        vocab = set(vec_a) | set(vec_b)
        if not vocab:
            return 0.0
        dot = sum(vec_a.get(token, 0) * vec_b.get(token, 0) for token in vocab)
        norm_a = sum(value * value for value in vec_a.values()) ** 0.5
        norm_b = sum(value * value for value in vec_b.values()) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
    if isinstance(vec_a, list) and isinstance(vec_b, list) and len(vec_a) == len(vec_b):
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = sum(a * a for a in vec_a) ** 0.5
        norm_b = sum(b * b for b in vec_b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
    return 0.0


def _is_valid_dense_embedding(vec) -> bool:
    return (
        isinstance(vec, list)
        and len(vec) >= 64
        and all(isinstance(v, (int, float)) for v in vec[:8])
    )


def _get_embedding(model_name: str, text: str, cache: dict, *, task_type: str = "RETRIEVAL_DOCUMENT"):
    cache_key = f"{model_name}:{task_type}:{_stable_content_hash(text)}"
    legacy_key = f"{model_name}:{_stable_content_hash(text)}"
    if cache_key in cache and _is_valid_dense_embedding(cache[cache_key]):
        return cache[cache_key]
    if task_type == "RETRIEVAL_DOCUMENT" and legacy_key in cache and _is_valid_dense_embedding(cache[legacy_key]):
        return cache[legacy_key]

    global _EMBEDDING_RETRY_AFTER
    import time
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key and genai is not None and time.monotonic() >= _EMBEDDING_RETRY_AFTER:
        try:
            timeout_ms = int(os.getenv("GEMINI_EMBEDDING_TIMEOUT_MS", os.getenv("GEMINI_TIMEOUT_MS", "5000")))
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
            response = client.models.embed_content(
                model=model_name,
                contents=text,
                config={"task_type": task_type},
            )
            values = response.embeddings[0].values if getattr(response, "embeddings", None) else None
            if _is_valid_dense_embedding(values):
                cache[cache_key] = list(values)
                return cache[cache_key]
        except Exception as err:
            if "getaddrinfo" in str(err).lower() or "connect" in type(err).__name__.lower():
                _EMBEDDING_RETRY_AFTER = time.monotonic() + _EMBEDDING_COOLDOWN_SECONDS

    # Return sparse Counter directly for local lexical fallback without poisoning the dense embedding cache.
    return _local_vector(text)


def _get_embeddings_batch(
    model_name: str,
    texts: list[str],
    cache: dict,
    *,
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> list:
    """Fetch embeddings for multiple texts, using cache and batching uncached API calls."""
    results = [None] * len(texts)
    missing_indices = []
    missing_texts = []

    for idx, text in enumerate(texts):
        cache_key = f"{model_name}:{task_type}:{_stable_content_hash(text)}"
        legacy_key = f"{model_name}:{_stable_content_hash(text)}"
        if cache_key in cache and _is_valid_dense_embedding(cache[cache_key]):
            results[idx] = cache[cache_key]
        elif task_type == "RETRIEVAL_DOCUMENT" and legacy_key in cache and _is_valid_dense_embedding(cache[legacy_key]):
            results[idx] = cache[legacy_key]
        else:
            missing_indices.append(idx)
            missing_texts.append(text)

    global _EMBEDDING_RETRY_AFTER
    import time
    if missing_texts:
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key and genai is not None and time.monotonic() >= _EMBEDDING_RETRY_AFTER:
            try:
                timeout_ms = int(os.getenv("GEMINI_EMBEDDING_TIMEOUT_MS", os.getenv("GEMINI_TIMEOUT_MS", "8000")))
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
                # Batch in chunks of 50 to stay well within API limits
                for start in range(0, len(missing_texts), 50):
                    chunk_texts = missing_texts[start:start + 50]
                    chunk_indices = missing_indices[start:start + 50]
                    response = client.models.embed_content(
                        model=model_name,
                        contents=chunk_texts,
                        config={"task_type": task_type},
                    )
                    embeddings = getattr(response, "embeddings", None) or []
                    for offset, emb in enumerate(embeddings):
                        values = getattr(emb, "values", None)
                        orig_idx = chunk_indices[offset]
                        if _is_valid_dense_embedding(values):
                            vec = list(values)
                            cache_key = f"{model_name}:{task_type}:{_stable_content_hash(chunk_texts[offset])}"
                            cache[cache_key] = vec
                            results[orig_idx] = vec
            except Exception as err:
                if "getaddrinfo" in str(err).lower() or "connect" in type(err).__name__.lower():
                    _EMBEDDING_RETRY_AFTER = time.monotonic() + _EMBEDDING_COOLDOWN_SECONDS

    for idx, text in enumerate(texts):
        if results[idx] is None:
            results[idx] = _local_vector(text)

    return results


def _belongs_to_skill(node: dict, skill_id: str, nodes_by_id: dict) -> bool:
    if not node or not skill_id:
        return False
    current = node
    visited = set()
    while current and current.get("id") not in visited:
        visited.add(current.get("id"))
        if current.get("id") == skill_id:
            return True
        current = nodes_by_id.get(current.get("parent_id"))
    return False


def _pair_similarity(
    query_text: str,
    query_vector,
    candidate_text: str,
    candidate_vector,
) -> float:
    """Compute similarity using dense embeddings when both are dense, else local lexical vectors."""
    if _is_valid_dense_embedding(query_vector) and _is_valid_dense_embedding(candidate_vector):
        return _cosine_similarity(query_vector, candidate_vector)
    q_local = query_vector if isinstance(query_vector, Counter) else _local_vector(query_text)
    c_local = candidate_vector if isinstance(candidate_vector, Counter) else _local_vector(candidate_text)
    return _cosine_similarity(q_local, c_local)


def rank_texts_semantically(
    query: str,
    items: list[dict],
    *,
    text_key: str = "text",
    limit: int = 10,
) -> list[dict]:
    """Rank arbitrary dict items by semantic similarity of item[text_key] to query."""
    query_text = (query or "").strip()
    if not query_text or not items:
        return []

    model_name = os.getenv("GEMINI_EMBEDDING_MODEL") or _DEFAULT_MODEL
    cache = _load_cache()
    cache_before = len(cache)

    query_vector = _get_embedding(model_name, query_text, cache, task_type="RETRIEVAL_QUERY")
    texts = [str(item.get(text_key) or "").strip() for item in items]
    candidate_vectors = _get_embeddings_batch(model_name, texts, cache, task_type="RETRIEVAL_DOCUMENT")

    scored = []
    for item, cand_text, cand_vec in zip(items, texts, candidate_vectors):
        if not cand_text:
            continue
        sim = _pair_similarity(query_text, query_vector, cand_text, cand_vec)
        enriched = dict(item)
        enriched["semantic_score"] = float(sim)
        scored.append(enriched)

    if len(cache) > cache_before:
        _save_cache(cache)

    scored.sort(key=lambda x: -x["semantic_score"])
    return scored[:limit]


def semantic_search(
    question: str,
    knowledge_base: list[dict],
    *,
    limit: int = 5,
    skill_id: str = None,
    objective_id: str = None,
):
    """Return relevant approved content nodes using Gemini embeddings when available,
    with a conservative local lexical fallback when no API key or model is configured.
    """
    if not question or not knowledge_base:
        return []

    model_name = os.getenv("GEMINI_EMBEDDING_MODEL") or _DEFAULT_MODEL
    cache = _load_cache()
    cache_before = len(cache)
    query_text = (question or "").strip()
    if not query_text:
        return []

    query_vector = _get_embedding(model_name, query_text, cache, task_type="RETRIEVAL_QUERY")
    if not query_vector:
        return []

    nodes_by_id = {node.get("id"): node for node in knowledge_base if isinstance(node, dict) and node.get("id")}

    filtered_nodes = []
    for node in _flatten_content(knowledge_base):
        if skill_id and not (
            node.get("id") == skill_id
            or node.get("skill_id") == skill_id
            or _belongs_to_skill(node, skill_id, nodes_by_id)
        ):
            continue
        if objective_id and node.get("objective_id") != objective_id:
            continue
        filtered_nodes.append(node)

    if not filtered_nodes:
        return []

    candidate_texts = [node.get("_search_text", "") for node in filtered_nodes]
    candidate_vectors = _get_embeddings_batch(model_name, candidate_texts, cache, task_type="RETRIEVAL_DOCUMENT")

    candidates = []
    for node, candidate_text, candidate_vector in zip(filtered_nodes, candidate_texts, candidate_vectors):
        if not candidate_vector:
            continue
        similarity = _pair_similarity(query_text, query_vector, candidate_text, candidate_vector)
        if similarity <= 0:
            continue
        candidates.append({
            "id": node.get("id"),
            "type": node.get("type"),
            "title": node.get("title"),
            "content": node.get("content"),
            "page": node.get("page"),
            "skill_id": node.get("skill_id"),
            "objective_id": node.get("objective_id"),
            "source": node.get("source"),
            "score": similarity,
        })

    if len(cache) > cache_before:
        _save_cache(cache)

    if not candidates:
        return []

    candidates.sort(key=lambda item: (-float(item["score"]), item.get("id", "")))
    return candidates[:limit]
