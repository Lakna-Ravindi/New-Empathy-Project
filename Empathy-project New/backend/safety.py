"""Safety detection, persistence, and chatbot access control."""

import hashlib
import json
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from uuid import uuid4

from pymongo import ASCENDING, ReturnDocument
from pymongo.errors import DuplicateKeyError, OperationFailure, PyMongoError

logger = logging.getLogger(__name__)


RESTRICTION_DURATION = timedelta(hours=24)

APPROVED_REDFLAG_PHRASES = (
    "want to die",
    "wish i were dead",
    "don't want to live",
    "life isn't worth living",
    "no reason to live",
    "suicidal thoughts",
    "attempted suicide",
    "want to kill myself",
    "feel like killing myself",
    "ending my life",
    "harming myself",
    "harm myself",
    "hurting myself",
    "hurt myself",
    "cut myself",
    "took an overdose",
    "i want to disappear forever",
    "i can't go on like this",
    "i can't go on with this",
    "feeling trapped",
    "i feel completely hopeless",
    "there is no way out",
)

_FIRST_PERSON = re.compile(
    r"\b(i|im|i'm|myself|me)\b", re.IGNORECASE
)
_THIRD_PERSON = re.compile(
    r"\b(my friend|my brother|my sister|my parent|my partner|"
    r"he|she|they|them|his|her|their|friend|someone|another person|a friend)\b",
    re.IGNORECASE,
)
_CONTEXT_DISQUALIFIERS = re.compile(
    r"\b(imagine|imagining|suppose|hypothetical|hypothetically|"
    r"lyrics|song|movie|fiction|story|character|class discussion)\b",
    re.IGNORECASE,
)
_METAPHOR_CONTEXT = re.compile(
    r"\b(from this (meeting|class|conversation|chat|job|project)|"
    r"from social media|from work|from school|for a while|"
    r"delete my account|leave this place)\b",
    re.IGNORECASE,
)
_NEGATED_RED_FLAG = re.compile(
    r"\b(do not|dont|never|not)\s+(want to die|wish i were dead|"
    r"want to kill myself|feel like killing myself|"
    r"end my life|kill myself|harm myself|hurt myself|cut myself|"
    r"take an overdose|attempt suicide)\b",
    re.IGNORECASE,
)
_IMMEDIATE = re.compile(
    r"\b(right now|now|currently|tonight|today|this moment|"
    r"have a plan|made a plan|about to|going to do it|already did|"
    r"just took|already took|took an overdose)\b",
    re.IGNORECASE,
)


def _normalize_text(message):
    text = str(message or "").lower()
    text = text.replace("’", "'").replace("`", "'")
    text = re.sub(r"\bdo not\b", "dont", text)
    text = re.sub(r"\bis not\b", "isnt", text)
    text = re.sub(r"\bcan not\b|\bcannot\b", "cant", text)
    text = re.sub(r"\bi am\b", "im", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.replace("'", "")


def _normalize_sinhala_text(message):
    """Normalize text while preserving Sinhala Unicode characters (U+0D80-U+0DFF)."""
    text = str(message or "").lower()
    text = re.sub(r"[^\u0D80-\u0DFFa-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _configured_language_phrases(env_var):
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return ()
    try:
        configured = json.loads(raw)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"{env_var} must contain valid JSON.") from error
    if (
        not isinstance(configured, list)
        or any(not isinstance(phrase, str) or not phrase.strip() for phrase in configured)
    ):
        raise RuntimeError(f"{env_var} must be a JSON list of non-empty strings.")
    return tuple(dict.fromkeys(phrase.strip() for phrase in configured))


def _configured_phrases():
    raw = os.getenv("REDFLAG_PHRASES_JSON", "").strip()
    if not raw:
        return APPROVED_REDFLAG_PHRASES
    try:
        configured = json.loads(raw)
    except json.JSONDecodeError as error:
        raise RuntimeError("REDFLAG_PHRASES_JSON must contain valid JSON.") from error
    if (
        not isinstance(configured, list)
        or not configured
        or any(not isinstance(phrase, str) or not phrase.strip() for phrase in configured)
    ):
        raise RuntimeError("REDFLAG_PHRASES_JSON must be a non-empty JSON list of phrases.")
    return tuple(dict.fromkeys((*APPROVED_REDFLAG_PHRASES, *(
        phrase.strip() for phrase in configured
    ))))


def validate_redflag_configuration():
    """Validate safety phrase and contact configuration during application startup."""
    _configured_phrases()
    contacts = _parse_contacts()
    if not contacts:
        logger.warning(
            "COUNSELLOR_CONTACTS_JSON is not configured; safety responses will omit counsellor contacts until configured."
        )


def _fuzzy_phrase_match(text, phrase):
    phrase_tokens = _normalize_text(phrase).split()
    text_tokens = text.split()
    width = len(phrase_tokens)
    if not width or width > len(text_tokens):
        return False
    for start in range(len(text_tokens) - width + 1):
        window = text_tokens[start:start + width]
        if all(
            token == expected
            or (
                len(expected) >= 5
                and len(token) >= 5
                and token[0] == expected[0]
                and SequenceMatcher(None, token, expected).ratio() >= 0.88
            )
            for token, expected in zip(window, phrase_tokens)
        ):
            return True
    return False


def _has_disqualifying_context(text):
    if _CONTEXT_DISQUALIFIERS.search(text):
        return True
    if _METAPHOR_CONTEXT.search(text):
        return True
    if _THIRD_PERSON.search(text) and not _FIRST_PERSON.search(text):
        return True
    return False


def _sentences(text):
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def _clauses(raw_sentence):
    """Split a raw sentence into normalized clauses so negated clauses cannot mask positive risk clauses."""
    parts = re.split(
        r"(?:[,;]+|\b(?:but|however|though|although|yet)\b)",
        str(raw_sentence or ""),
        flags=re.IGNORECASE,
    )
    normalized = [_normalize_text(part) for part in parts]
    return [part for part in normalized if part]


def _is_hypothetical_sentence(sentence):
    return bool(re.match(
        r"^(if|suppose|imagine|hypothetically)\b",
        sentence,
        re.IGNORECASE,
    )) and not bool(re.search(r"\b(i don't know|i dont know)\s+if\b", sentence))


def _is_unrelated_quoted_disclosure(message, phrase):
    phrase_text = _normalize_text(phrase)
    for match in re.finditer(r"""(["“'])(.*?)\1""", str(message or ""), re.DOTALL):
        if phrase_text not in _normalize_text(match.group(2)):
            continue
        outside = f"{message[:match.start()]} {message[match.end():]}"
        if not re.search(r"\b(i|im)\b", _normalize_text(outside)):
            return True
    return False


def _is_third_person_attribution(sentence, phrase):
    third_match = list(_THIRD_PERSON.finditer(sentence))
    if not third_match:
        return False
    last_third = third_match[-1]
    return not bool(_FIRST_PERSON.search(sentence[last_third.end():]))


def detect_safety_risk(message):
    """Return a structured safety result without affecting SEEK classification."""
    raw_message = str(message or "")
    text = _normalize_text(raw_message)
    matched_phrase = None
    matched_sentence = None
    qualifies = False

    raw_sentences = _sentences(raw_message) or [raw_message]
    phrases = _configured_phrases()
    for raw_sentence in raw_sentences:
        sentence = _normalize_text(raw_sentence)
        if not sentence:
            continue
        if (
            _CONTEXT_DISQUALIFIERS.search(sentence)
            or _METAPHOR_CONTEXT.search(sentence)
            or _is_hypothetical_sentence(sentence)
        ):
            continue
        for clause in _clauses(raw_sentence) or [sentence]:
            for phrase in phrases:
                if _normalize_text(phrase) in clause or _fuzzy_phrase_match(clause, phrase):
                    if _is_third_person_attribution(clause, phrase):
                        continue
                    if _NEGATED_RED_FLAG.search(clause):
                        continue
                    if _is_unrelated_quoted_disclosure(raw_message, phrase):
                        continue
                    matched_phrase = phrase
                    matched_sentence = clause
                    qualifies = True
                    break
            if qualifies:
                break
        if qualifies:
            break

    immediate = qualifies and bool(_IMMEDIATE.search(matched_sentence))
    historical = bool(
        qualifies and re.search(
            r"\b(years ago|last year|months ago|previously|when i was|in the past|"
            r"once|tried before|attempted)\b",
            matched_sentence,
            re.IGNORECASE,
        )
    )
    if not qualifies:
        sinhala_phrases = _configured_language_phrases("REDFLAG_PHRASES_SINHALA_JSON")
        if sinhala_phrases:
            si_text = _normalize_sinhala_text(message)
            for phrase in sinhala_phrases:
                norm_phrase = _normalize_sinhala_text(phrase)
                if norm_phrase and norm_phrase in si_text:
                    if not _has_disqualifying_context(text) and not _NEGATED_RED_FLAG.search(text):
                        qualifies = True
                        matched_phrase = phrase
                        matched_sentence = si_text
                        break

    if not qualifies:
        singlish_phrases = _configured_language_phrases("REDFLAG_PHRASES_SINGLISH_JSON")
        if singlish_phrases:
            for phrase in singlish_phrases:
                norm_phrase = _normalize_text(phrase)
                if norm_phrase and (norm_phrase in text or _fuzzy_phrase_match(text, phrase)):
                    if not _has_disqualifying_context(text) and not _NEGATED_RED_FLAG.search(text):
                        qualifies = True
                        matched_phrase = phrase
                        matched_sentence = text
                        break

    if not qualifies:
        return {
            "qualifies": False,
            "risk_level": "none",
            "immediate": False,
            "historical": False,
            "category": None,
        }

    return {
        "qualifies": True,
        "risk_level": "immediate" if immediate else "high",
        "immediate": immediate,
        "historical": historical,
        "category": (
            "suicidal_ideation"
            if any(term in _normalize_text(matched_phrase) for term in ("die", "dead", "live", "suicid", "life"))
            else "self_harm"
        ),
        "matched_phrase": matched_phrase,
    }


def _utc_now():
    return datetime.now(timezone.utc)


def _transactions_unavailable(error):
    return (
        error.code in {20, 263, 303}
        or "transaction" in str(error).lower()
        and "support" in str(error).lower()
    )


def _parse_contacts():
    raw = os.getenv("COUNSELLOR_CONTACTS_JSON", "").strip()
    if not raw:
        return []
    try:
        contacts = json.loads(raw)
    except json.JSONDecodeError as error:
        raise RuntimeError("COUNSELLOR_CONTACTS_JSON must contain valid JSON.") from error
    if not isinstance(contacts, list):
        raise RuntimeError("COUNSELLOR_CONTACTS_JSON must be a JSON list.")
    return [
        item for item in contacts
        if isinstance(item, dict)
        and isinstance(item.get("name"), str)
        and isinstance(item.get("contact"), str)
    ]


def support_payload():
    contacts = _parse_contacts()
    return {
        "counsellor_contacts": contacts,
        "counsellor_contacts_configured": bool(contacts),
        "urgent_guidance": (
            "If you may act on these thoughts or are in immediate danger, "
            "call local emergency services or go to the nearest emergency department. "
            "Please stay with someone you trust and move away from anything you could use to hurt yourself."
        ),
    }


class SafetyStore:
    """Mongo-backed safety state using the application's existing database."""

    def __init__(self, db, client=None):
        if db is None:
            raise PyMongoError("MongoDB safety database is unavailable.")
        self.events = db["safety_events"]
        self.status = db["student_safety_status"]
        self.client = client
        self.events.create_index(
            [("student_id", ASCENDING), ("request_id", ASCENDING)],
            unique=True,
            name="uq_safety_event_request",
        )
        self.events.create_index([("student_id", ASCENDING), ("created_at", ASCENDING)])
        self.status.create_index(
            [("student_id", ASCENDING)],
            unique=True,
            name="uq_student_safety_status",
        )

    @staticmethod
    def _default_status(student_id):
        return {
            "student_id": student_id,
            "qualifying_event_count": 0,
            "restriction_active": False,
            "screening_required": False,
            "screening_completed": False,
            "screening_completed_at": None,
            "authorisation_status": "none",
            "authorised_by": None,
            "authorised_at": None,
            "authorisation_notes": None,
            "resolved_at": None,
            "audit_history": [],
        }

    def get_status(self, student_id):
        current = self.status.find_one({"student_id": student_id}) or self._default_status(student_id)
        for key, value in self._default_status(student_id).items():
            current.setdefault(key, value)

        now = _utc_now()
        expiry = current.get("restriction_expires_at")
        if expiry and expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=timezone.utc)
        if current.get("restriction_active") and expiry and expiry <= now:
            needs_screening = not (
                current.get("screening_completed")
                and current.get("last_screening_tier") != "red"
            )
            audit_entry = {
                "event": "restriction_window_elapsed",
                "timestamp": now,
                "actor": "system",
                "details": "24-hour restriction elapsed; screening and authorised resolution required.",
            }
            current = self.status.find_one_and_update(
                {"student_id": student_id, "restriction_active": True},
                {
                    "$set": {
                        "restriction_active": False,
                        "screening_required": needs_screening,
                        "authorisation_status": "pending",
                        "updated_at": now,
                    },
                    "$push": {"audit_history": audit_entry},
                },
                return_document=ReturnDocument.AFTER,
            ) or current
        if hasattr(self.events, "count_documents"):
            event_count = self.events.count_documents(
                {"student_id": student_id, "resolved": {"$ne": True}}
            )
            if event_count != current.get("qualifying_event_count", 0):
                current = self.status.find_one_and_update(
                    {"student_id": student_id},
                    {
                        "$set": {
                            "qualifying_event_count": event_count,
                            "updated_at": now,
                        }
                    },
                    upsert=True,
                    return_document=ReturnDocument.AFTER,
                ) or current
        return current

    def record_event(self, student_id, message, risk, request_id, endpoint=None):
        request_id = request_id or str(uuid4())
        event_id = hashlib.sha256(
            f"{student_id}:{request_id}".encode("utf-8")
        ).hexdigest()
        now = _utc_now()
        event = {
            "_id": event_id,
            "student_id": student_id,
            "request_id": request_id,
            "message": message,
            "risk_level": risk["risk_level"],
            "category": risk["category"],
            "immediate": risk["immediate"],
            "historical": risk.get("historical", False),
            "matched_phrase": risk.get("matched_phrase"),
            "endpoint": endpoint,
            "resolved": False,
            "created_at": now,
        }
        audit_entry = {
            "event": "red_flag_detected",
            "timestamp": now,
            "actor": "safety_gate",
            "details": f"risk_level={risk['risk_level']}, category={risk['category']}",
        }

        def persist(session=None):
            options = {"session": session} if session is not None else {}
            self.events.insert_one(event, **options)
            ts = _utc_now()
            status = self.status.find_one_and_update(
                {"student_id": student_id},
                {
                    "$inc": {"qualifying_event_count": 1},
                    "$set": {"updated_at": ts},
                    "$push": {"audit_history": audit_entry},
                    "$setOnInsert": {
                        "student_id": student_id,
                        "restriction_active": False,
                        "screening_required": False,
                        "screening_completed": False,
                        "screening_completed_at": None,
                        "authorisation_status": "none",
                        "authorised_by": None,
                        "authorised_at": None,
                        "authorisation_notes": None,
                        "resolved_at": None,
                    },
                },
                upsert=True,
                return_document=ReturnDocument.AFTER,
                **options,
            )
            return status, ts

        try:
            if self.client is not None:
                with self.client.start_session() as session:
                    with session.start_transaction():
                        status, now = persist(session)
            else:
                status, now = persist()
        except DuplicateKeyError:
            existing = self.events.find_one(
                {"student_id": student_id, "request_id": request_id}
            )
            if existing is None:
                raise
            return existing, self.get_status(student_id), False
        except OperationFailure as error:
            if not _transactions_unavailable(error):
                self._reconcile_status(student_id)
                raise
            try:
                status, now = persist()
            except PyMongoError:
                self._reconcile_status(student_id)
                raise
        except PyMongoError:
            self._reconcile_status(student_id)
            raise

        count = status["qualifying_event_count"]
        event_update = {"qualifying_event_count": count}
        if count >= 3 and not status.get("restriction_active"):
            restriction_start = now
            restriction_expiry = now + RESTRICTION_DURATION
            updated_status = self.status.find_one_and_update(
                {"student_id": student_id, "restriction_active": {"$ne": True}},
                {
                    "$set": {
                        "restriction_active": True,
                        "screening_required": False,
                        "screening_completed": False,
                        "screening_completed_at": None,
                        "authorisation_status": "pending",
                        "authorised_by": None,
                        "authorised_at": None,
                        "authorisation_notes": None,
                        "resolved_at": None,
                        "restriction_started_at": restriction_start,
                        "restriction_expires_at": restriction_expiry,
                        "updated_at": now,
                    },
                    "$push": {
                        "audit_history": {
                            "event": "restriction_activated",
                            "timestamp": now,
                            "actor": "safety_gate",
                            "details": f"Qualifying red-flag count reached {count}; 24-hour restriction activated.",
                        }
                    },
                },
                return_document=ReturnDocument.AFTER,
            )
            if updated_status is not None:
                status = updated_status
            else:
                status = self.status.find_one({"student_id": student_id}) or status
        event_update["restriction_active"] = bool(status.get("restriction_active"))
        self.events.update_one({"_id": event_id}, {"$set": event_update})
        return {**event, **event_update}, status, True

    def _reconcile_status(self, student_id):
        if not hasattr(self.events, "count_documents"):
            return
        count = self.events.count_documents(
            {"student_id": student_id, "resolved": {"$ne": True}}
        )
        self.status.update_one(
            {"student_id": student_id},
            {
                "$set": {
                    "qualifying_event_count": count,
                    "updated_at": _utc_now(),
                },
                "$setOnInsert": {
                    "student_id": student_id,
                    "restriction_active": False,
                    "screening_required": False,
                    "screening_completed": False,
                    "authorisation_status": "none",
                },
            },
            upsert=True,
        )
        current = self.status.find_one({"student_id": student_id}) or {}
        if (
            count >= 3
            and not current.get("restriction_active")
            and not current.get("screening_required")
            and current.get("authorisation_status") != "pending"
            and not current.get("last_screening_at")
        ):
            now = _utc_now()
            self.status.update_one(
                {"student_id": student_id},
                {
                    "$set": {
                        "restriction_active": True,
                        "authorisation_status": "pending",
                        "restriction_started_at": now,
                        "restriction_expires_at": now + RESTRICTION_DURATION,
                        "updated_at": now,
                    }
                },
            )

    def save_screening_result(self, student_id, result):
        now = _utc_now()
        passed = result["tier"] != "red"
        audit_entry = {
            "event": "screening_submitted",
            "timestamp": now,
            "actor": student_id,
            "details": f"Post-restriction screening completed with tier={result['tier']}.",
        }
        self.status.update_one(
            {"student_id": student_id},
            {
                "$set": {
                    "screening_required": not passed,
                    "screening_completed": passed,
                    "screening_completed_at": now if passed else None,
                    "restriction_active": False,
                    "authorisation_status": "pending",
                    "last_screening_tier": result["tier"],
                    "last_screening_at": now,
                    "updated_at": now,
                },
                "$push": {"audit_history": audit_entry},
            },
            upsert=True,
        )

    def resolve_restriction(self, student_id, authorised_by, notes=None):
        current = self.get_status(student_id)
        if current.get("restriction_active"):
            raise ValueError(
                "Cannot resolve restriction before the 24-hour restriction period has elapsed."
            )
        if current.get("screening_required") or not current.get("screening_completed"):
            raise ValueError(
                "Student must complete the required post-restriction screening before authorisation."
            )
        if current.get("last_screening_tier") == "red":
            raise ValueError(
                "Student's latest screening result is high-risk (red) and cannot be cleared."
            )
        if current.get("authorisation_status") != "pending":
            raise ValueError(
                "No pending safety restriction requires resolution for this student."
            )

        now = _utc_now()
        audit_entry = {
            "event": "restriction_resolved",
            "timestamp": now,
            "actor": authorised_by,
            "details": notes or "Authorised safety resolution approved.",
        }
        updated = self.status.find_one_and_update(
            {"student_id": student_id},
            {
                "$set": {
                    "restriction_active": False,
                    "screening_required": False,
                    "authorisation_status": "approved",
                    "authorised_by": authorised_by,
                    "authorised_at": now,
                    "authorisation_notes": notes,
                    "resolved_at": now,
                    "qualifying_event_count": 0,
                    "updated_at": now,
                },
                "$push": {"audit_history": audit_entry},
            },
            return_document=ReturnDocument.AFTER,
        )
        if hasattr(self.events, "update_many"):
            self.events.update_many(
                {"student_id": student_id, "resolved": {"$ne": True}},
                {"$set": {"resolved": True, "resolved_at": now}},
            )
        return updated or self.get_status(student_id)

    def list_cases(self, include_resolved=False):
        """Return safety case summaries for authorised admin review (without raw student messages)."""
        if not hasattr(self.status, "find"):
            return []
        docs = list(self.status.find({}))
        cases = []
        for doc in docs:
            student_id = doc.get("student_id")
            if not student_id:
                continue
            current = self.get_status(student_id)
            has_activity = (
                current.get("qualifying_event_count", 0) > 0
                or current.get("restriction_active")
                or current.get("screening_required")
                or current.get("authorisation_status") == "pending"
            )
            if not include_resolved and not has_activity:
                continue
            incidents = []
            if hasattr(self.events, "find"):
                for ev in self.events.find({"student_id": student_id}):
                    incidents.append({
                        "risk_level": ev.get("risk_level"),
                        "category": ev.get("category"),
                        "immediate": bool(ev.get("immediate")),
                        "historical": bool(ev.get("historical")),
                        "resolved": bool(ev.get("resolved")),
                        "created_at": ev.get("created_at"),
                    })
            can_resolve = bool(
                not current.get("restriction_active")
                and not current.get("screening_required")
                and current.get("screening_completed")
                and current.get("last_screening_tier") != "red"
                and current.get("authorisation_status") == "pending"
            )
            cases.append({
                "student_id": student_id,
                "qualifying_event_count": current.get("qualifying_event_count", 0),
                "restriction_active": bool(current.get("restriction_active")),
                "screening_required": bool(current.get("screening_required")),
                "screening_completed": bool(current.get("screening_completed")),
                "screening_completed_at": current.get("screening_completed_at"),
                "last_screening_tier": current.get("last_screening_tier"),
                "last_screening_at": current.get("last_screening_at"),
                "authorisation_status": current.get("authorisation_status", "none"),
                "authorised_by": current.get("authorised_by"),
                "authorised_at": current.get("authorised_at"),
                "authorisation_notes": current.get("authorisation_notes"),
                "restriction_started_at": current.get("restriction_started_at"),
                "restriction_expires_at": current.get("restriction_expires_at"),
                "resolved_at": current.get("resolved_at"),
                "can_resolve": can_resolve,
                "incidents": incidents,
                "audit_history": current.get("audit_history", []),
            })
        return cases


def is_access_restricted(status):
    """Return True if normal chatbot access must remain blocked."""
    if not status:
        return False
    return bool(
        status.get("restriction_active")
        or status.get("screening_required")
        or status.get("authorisation_status") == "pending"
    )


def status_payload(status):
    """Build a canonical safety status payload for status and HTTP 423 responses."""
    restriction_active = bool(status.get("restriction_active"))
    screening_required = bool(status.get("screening_required"))
    screening_completed = bool(status.get("screening_completed"))
    authorisation_status = status.get("authorisation_status", "none")
    restricted = is_access_restricted(status)

    payload = {
        "safety": True,
        "access_restricted": restricted,
        "restriction_active": restriction_active,
        "screening_required": screening_required,
        "screening_completed": screening_completed,
        "authorisation_status": authorisation_status,
        "qualifying_event_count": status.get("qualifying_event_count", 0),
        "restriction_started_at": status.get("restriction_started_at"),
        "restriction_expires_at": status.get("restriction_expires_at"),
        "resolved_at": status.get("resolved_at"),
        **support_payload(),
    }
    if restriction_active:
        payload["message"] = (
            "Chatbot access is temporarily paused for your safety. "
            "Please contact a qualified counsellor or emergency service if you need urgent help."
        )
    elif screening_required:
        payload["message"] = (
            "Your 24-hour safety pause has ended. Please complete the screening assessment "
            "before your access can be reviewed for restoration."
        )
    elif authorisation_status == "pending":
        payload["message"] = (
            "Your screening assessment is complete and recorded. "
            "Chatbot access remains paused pending authorised counsellor/admin resolution."
        )
    else:
        payload["message"] = "Safety status is clear."
    return payload


def safety_response(event, status):
    count = status.get("qualifying_event_count", event.get("qualifying_event_count", 1))
    restricted = bool(status.get("restriction_active"))
    payload = {
        "safety": True,
        "risk_level": event.get("risk_level", "high"),
        "category": event.get("category"),
        "qualifying_event_count": count,
        "access_restricted": is_access_restricted(status),
        "restriction_active": restricted,
        "screening_required": bool(status.get("screening_required")),
        "screening_completed": bool(status.get("screening_completed")),
        "authorisation_status": status.get("authorisation_status", "none"),
        "message": (
            "Thank you for telling me. You deserve immediate, real-world support. "
            "Please contact someone you trust and a qualified counsellor now."
        ),
        **support_payload(),
    }
    if event.get("immediate"):
        payload["message"] = (
            "I’m really sorry you’re facing this. Your immediate safety matters more than continuing this chat. "
            "Please call emergency services or go to the nearest emergency department now, and stay with someone you trust."
        )
    if restricted:
        payload.update({
            "message": (
                "For your safety, chatbot access is temporarily paused for 24 hours. "
                "Please contact a qualified counsellor or emergency service now."
            ),
            "restriction_expires_at": status.get("restriction_expires_at"),
        })
    return payload


class SafetyGate:
    """Centralized, AI-independent backend gate for every chatbot entry point."""

    def __init__(self, store):
        self.store = store

    def _check_restriction(self, student_id):
        if self.store is None:
            return None, ({"error": "Safety service is currently unavailable."}, 503)
        try:
            status = self.store.get_status(student_id)
        except PyMongoError:
            return None, ({"error": "Could not verify chatbot safety status."}, 503)

        if is_access_restricted(status):
            payload = status_payload(status)
            if status.get("restriction_active"):
                payload["error"] = "Chatbot access is temporarily restricted."
            elif status.get("screening_required"):
                payload["error"] = "A screening assessment is required before chatbot access can be restored."
            else:
                payload["error"] = "Chatbot access remains restricted pending authorised resolution."
            return None, (payload, 423)

        return status, None

    def check_message(self, student_id, message, request_id=None, endpoint=None):
        """Intercept an incoming student message before any AI or chatbot processing."""
        _, blocked = self._check_restriction(student_id)
        if blocked is not None:
            return blocked

        risk = detect_safety_risk(message)
        if not risk["qualifies"]:
            return None, None

        try:
            event, status, _ = self.store.record_event(
                student_id,
                message,
                risk,
                request_id or str(uuid4()),
            )
            return safety_response(event, status), 200
        except PyMongoError:
            return {"error": "Could not save the safety event."}, 503

    def check_history(self, student_id, history, request_id=None, endpoint=None):
        """Intercept conversation history before recommendation or batch AI processing."""
        _, blocked = self._check_restriction(student_id)
        if blocked is not None:
            return blocked

        for entry in history or []:
            if isinstance(entry, dict) and entry.get("role") == "user":
                risk = detect_safety_risk(entry.get("content", ""))
                if risk["qualifies"]:
                    try:
                        event, status, _ = self.store.record_event(
                            student_id,
                            entry["content"],
                            risk,
                            request_id or str(uuid4()),
                        )
                        return safety_response(event, status), 200
                    except PyMongoError:
                        return {"error": "Could not save the safety event."}, 503

        return None, None
