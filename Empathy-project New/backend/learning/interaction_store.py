"""MongoDB persistence for learning interactions, progress, and review data."""

import os
import logging
import hashlib
from datetime import datetime, timezone
import uuid

from bson import ObjectId
from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError, PyMongoError
from mongo_config import MONGODB_DATABASE, MONGODB_URI

logger = logging.getLogger(__name__)


def is_production_mode() -> bool:
    env = (os.getenv("FLASK_ENV") or os.getenv("APP_ENV") or os.getenv("ENVIRONMENT") or "").lower()
    return env in {"production", "prod"} or os.getenv("DISABLE_IN_MEMORY_FALLBACK", "false").lower() in {"true", "1", "yes"}


class LearningStore:
    """Stores application data; it never makes learning decisions."""

    def __init__(self, uri=None, database_name=None, client=None, db=None):
        self.uri = uri or MONGODB_URI
        self.database_name = database_name or MONGODB_DATABASE
        self.is_available = False
        self.client = client
        self.db = db
        self.interactions = None
        self.progress = None
        self.evaluations = None
        self.conversations = None

        self.local_storage = {
            "interactions": [],
            "progress": {},
            "evaluations": [],
            "conversations": {},
        }

        self._connect()

    def _connect(self):
        try:
            if self.client is None:
                self.client = MongoClient(
                    self.uri,
                    serverSelectionTimeoutMS=5000,
                )
            self.client.admin.command("ping")
            self.db = self.db if self.db is not None else self.client[self.database_name]
            self.interactions = self.db["learning_interactions"]
            self.progress = self.db["student_progress"]
            self.evaluations = self.db["controller_evaluations"]
            self.conversations = self.db["conversations"]
            self.is_available = True
            self._ensure_indexes()
        except Exception as e:
            self.is_available = False
            if is_production_mode():
                logger.error("MongoDB unavailable in production mode: %s", e)
            else:
                logger.warning(
                    "MongoDB unavailable, using local fallback storage: %s",
                    e,
                )

    def _check_or_reconnect(self) -> bool:
        """Attempt to reconnect to MongoDB if marked unavailable, rate-limited to once every 5 seconds."""
        if not self.is_available:
            now = datetime.now(timezone.utc).timestamp()
            if getattr(self, "_last_reconnect_attempt", 0) + 5.0 <= now:
                self._last_reconnect_attempt = now
                self._connect()
        return self.is_available

    def _ensure_indexes(self):
        """Safely ensure required database indexes without risking existing data."""
        if not self.is_available or self.db is None:
            return
        try:
            # 1. student_progress index: (student_id ASC, skill_id ASC)
            progress_indexes = self.progress.index_information()
            has_progress_idx = any(
                tuple(idx.get("key", [])) == (("student_id", 1), ("skill_id", 1))
                for idx in progress_indexes.values()
            )
            if not has_progress_idx:
                pipeline = [
                    {"$group": {"_id": {"student_id": "$student_id", "skill_id": "$skill_id"}, "count": {"$sum": 1}}},
                    {"$match": {"count": {"$gt": 1}}}
                ]
                has_duplicates = bool(list(self.progress.aggregate(pipeline)))
                if not has_duplicates:
                    self.progress.create_index(
                        [("student_id", 1), ("skill_id", 1)],
                        unique=True,
                        name="uq_student_skill_progress",
                    )
                else:
                    logger.warning("Duplicate student_progress records detected. Creating non-unique index to preserve data.")
                    self.progress.create_index(
                        [("student_id", 1), ("skill_id", 1)],
                        unique=False,
                        name="idx_student_skill_progress",
                    )

            # 2. learning_interactions index: (student_id ASC, timestamp DESC)
            interactions_indexes = self.interactions.index_information()
            has_interactions_idx = any(
                tuple(idx.get("key", [])) == (("student_id", 1), ("timestamp", -1))
                for idx in interactions_indexes.values()
            )
            if not has_interactions_idx:
                self.interactions.create_index(
                    [("student_id", 1), ("timestamp", -1)],
                    name="idx_student_interactions_time",
                )

            has_conv_interactions_idx = any(
                tuple(idx.get("key", [])) == (("student_id", 1), ("conversation_id", 1), ("timestamp", 1))
                for idx in interactions_indexes.values()
            )
            if not has_conv_interactions_idx:
                self.interactions.create_index(
                    [("student_id", 1), ("conversation_id", 1), ("timestamp", 1)],
                    name="idx_student_conversation_interactions",
                )

            # 3. conversations indexes: (student_id, conversation_id) unique and (student_id, updated_at DESC)
            if self.conversations is not None:
                conv_indexes = self.conversations.index_information()
                has_conv_uq = any(
                    tuple(idx.get("key", [])) == (("student_id", 1), ("conversation_id", 1))
                    for idx in conv_indexes.values()
                )
                if not has_conv_uq:
                    self.conversations.create_index(
                        [("student_id", 1), ("conversation_id", 1)],
                        unique=True,
                        name="uq_student_conversation",
                    )
                has_conv_time = any(
                    tuple(idx.get("key", [])) == (("student_id", 1), ("updated_at", -1))
                    for idx in conv_indexes.values()
                )
                if not has_conv_time:
                    self.conversations.create_index(
                        [("student_id", 1), ("updated_at", -1)],
                        name="idx_student_conversations_updated",
                    )
        except PyMongoError as e:
            logger.warning("Could not verify or create MongoDB indexes: %s", e)

    @staticmethod
    def _now():
        return datetime.now(timezone.utc)

    @staticmethod
    def _normalize_conversation_id(conversation_id=None) -> str:
        if isinstance(conversation_id, str) and conversation_id.strip():
            return conversation_id.strip()
        return "default"

    @staticmethod
    def _derive_conversation_title(text: str, fallback: str = "New Chat") -> str:
        cleaned = " ".join((text or "").split()).strip()
        if not cleaned:
            return fallback
        if len(cleaned) <= 60:
            return cleaned
        return cleaned[:57].rstrip() + "..."

    # ---------------------------------------------------------
    # Conversations
    # ---------------------------------------------------------

    def create_conversation(
        self,
        student_id: str,
        conversation_id: str | None = None,
        title: str = "New Chat",
        mode: str = "unified",
    ) -> dict:
        """Create and store a new conversation record for a student."""
        conv_id = (
            conversation_id.strip()
            if isinstance(conversation_id, str) and conversation_id.strip()
            else f"conv-{uuid.uuid4().hex}"
        )
        now = self._now()
        clean_title = (title or "New Chat").strip() or "New Chat"
        doc = {
            "conversation_id": conv_id,
            "student_id": student_id,
            "title": clean_title,
            "mode": mode or "unified",
            "message_count": 0,
            "last_message": "",
            "created_at": now,
            "updated_at": now,
        }

        if not self.is_available and not self._check_or_reconnect():
            if is_production_mode():
                raise PyMongoError("MongoDB is unavailable. Cannot create conversation in production mode.")
            key = (student_id, conv_id)
            existing = self.local_storage["conversations"].get(key)
            if existing:
                return dict(existing)
            self.local_storage["conversations"][key] = dict(doc)
            return dict(doc)

        existing = self.conversations.find_one(
            {"student_id": student_id, "conversation_id": conv_id},
            {"_id": 0},
        )
        if existing:
            return existing

        self.conversations.insert_one(dict(doc))
        return doc

    @staticmethod
    def _sanitize_conversation_state(conversation_state: dict | None) -> dict:
        """Whitelist persisted conversation state fields without duplicating history."""
        if not isinstance(conversation_state, dict):
            return {}
        allowed: dict = {}
        if "no_advice_requested" in conversation_state:
            allowed["no_advice_requested"] = bool(conversation_state["no_advice_requested"])
        if "language_preference" in conversation_state:
            lang = conversation_state["language_preference"]
            allowed["language_preference"] = lang if lang in {"English", "Sinhala", "Singlish"} else None
        if "interaction_mode" in conversation_state:
            imode = conversation_state["interaction_mode"]
            if imode in {"general", "seek_learning", "mixed"}:
                allowed["interaction_mode"] = imode
        if "answer_style" in conversation_state:
            astyle = conversation_state["answer_style"]
            if astyle in {"short", "long"}:
                allowed["answer_style"] = astyle
        if "active_topic" in conversation_state:
            topic = conversation_state["active_topic"]
            allowed["active_topic"] = topic if isinstance(topic, str) and topic.strip() else None
        if "current_skill_id" in conversation_state:
            sid = conversation_state["current_skill_id"]
            allowed["current_skill_id"] = sid if isinstance(sid, str) and sid.strip() else None
        if "current_objective_id" in conversation_state:
            oid = conversation_state["current_objective_id"]
            allowed["current_objective_id"] = oid if isinstance(oid, str) and oid.strip() else None
        if "current_learning_stage" in conversation_state:
            stage = conversation_state["current_learning_stage"]
            allowed["current_learning_stage"] = stage if isinstance(stage, str) and stage.strip() else None
        for meta_key in ("pending_practice_check", "pending_reflection", "last_completed_assessment"):
            if meta_key in conversation_state:
                meta_val = conversation_state[meta_key]
                allowed[meta_key] = dict(meta_val) if isinstance(meta_val, dict) and meta_val else None
        return allowed

    @staticmethod
    def _strip_internal_conversation_fields(conv: dict | None) -> dict | None:
        if not isinstance(conv, dict):
            return conv
        cleaned = dict(conv)
        for key in ("pending_practice_check", "pending_reflection", "last_completed_assessment"):
            cleaned.pop(key, None)
        return cleaned

    def update_conversation_state(
        self,
        student_id: str,
        conversation_id: str,
        conversation_state: dict | None,
    ) -> bool:
        """Persist updated conversation-level state fields (including pending assessments)."""
        conv_id = self._normalize_conversation_id(conversation_id)
        persisted_state = self._sanitize_conversation_state(conversation_state)
        if not persisted_state:
            return True
        now = self._now()

        if not self.is_available and not self._check_or_reconnect():
            if is_production_mode():
                raise PyMongoError("MongoDB is unavailable. Cannot update conversation state in production mode.")
            key = (student_id, conv_id)
            existing = self.local_storage["conversations"].get(key)
            if existing is None:
                doc = {
                    "conversation_id": conv_id,
                    "student_id": student_id,
                    "title": "New Chat",
                    "mode": "unified",
                    "message_count": 0,
                    "last_message": "",
                    "created_at": now,
                    "updated_at": now,
                }
                doc.update(persisted_state)
                self.local_storage["conversations"][key] = doc
            else:
                existing["updated_at"] = now
                existing.update(persisted_state)
            return True

        if self.conversations is None:
            return False

        update_set = dict(persisted_state)
        update_set["updated_at"] = now
        self.conversations.update_one(
            {"student_id": student_id, "conversation_id": conv_id},
            {
                "$setOnInsert": {
                    "conversation_id": conv_id,
                    "student_id": student_id,
                    "title": "New Chat",
                    "mode": "unified",
                    "message_count": 0,
                    "last_message": "",
                    "created_at": now,
                },
                "$set": update_set,
            },
            upsert=True,
        )
        return True

    def _upsert_conversation_turn(
        self,
        student_id: str,
        conversation_id: str,
        question: str,
        response_text: str,
        mode: str = "unified",
        conversation_state: dict | None = None,
    ) -> None:
        """Update conversation metadata when a new turn is saved."""
        conv_id = self._normalize_conversation_id(conversation_id)
        now = self._now()
        derived_title = self._derive_conversation_title(question)
        last_preview = self._derive_conversation_title(
            response_text if isinstance(response_text, str) else question,
            fallback=derived_title,
        )
        persisted_state = self._sanitize_conversation_state(conversation_state)

        if not self.is_available and not self._check_or_reconnect():
            if is_production_mode():
                raise PyMongoError("MongoDB is unavailable. Cannot update conversation in production mode.")
            key = (student_id, conv_id)
            existing = self.local_storage["conversations"].get(key)
            if existing is None:
                doc = {
                    "conversation_id": conv_id,
                    "student_id": student_id,
                    "title": derived_title,
                    "mode": mode or "unified",
                    "message_count": 1,
                    "last_message": last_preview,
                    "created_at": now,
                    "updated_at": now,
                }
                doc.update(persisted_state)
                self.local_storage["conversations"][key] = doc
            else:
                if not existing.get("title") or existing.get("title") == "New Chat":
                    existing["title"] = derived_title
                existing["message_count"] = int(existing.get("message_count", 0)) + 1
                existing["last_message"] = last_preview
                existing["updated_at"] = now
                existing.update(persisted_state)
            return

        if self.conversations is None:
            return

        existing = self.conversations.find_one(
            {"student_id": student_id, "conversation_id": conv_id},
            {"title": 1},
        )
        if existing is None:
            set_fields = {
                "last_message": last_preview,
                "updated_at": now,
            }
            set_fields.update(persisted_state)
            self.conversations.update_one(
                {"student_id": student_id, "conversation_id": conv_id},
                {
                    "$setOnInsert": {
                        "conversation_id": conv_id,
                        "student_id": student_id,
                        "title": derived_title,
                        "mode": mode or "unified",
                        "created_at": now,
                    },
                    "$set": set_fields,
                    "$inc": {"message_count": 1},
                },
                upsert=True,
            )
        else:
            update_set = {
                "last_message": last_preview,
                "updated_at": now,
            }
            update_set.update(persisted_state)
            if not existing.get("title") or existing.get("title") == "New Chat":
                update_set["title"] = derived_title
            self.conversations.update_one(
                {"student_id": student_id, "conversation_id": conv_id},
                {
                    "$set": update_set,
                    "$inc": {"message_count": 1},
                },
            )

    def list_conversations(self, student_id: str, limit: int = 50) -> list:
        """List saved conversations for the authenticated student, newest first."""
        if not self.is_available and not self._check_or_reconnect():
            if is_production_mode():
                raise PyMongoError("MongoDB is unavailable. Cannot list conversations in production mode.")
            convs = [
                self._strip_internal_conversation_fields(conv)
                for (sid, _), conv in self.local_storage["conversations"].items()
                if sid == student_id
            ]
            convs.sort(key=lambda c: c.get("updated_at") or c.get("created_at") or self._now(), reverse=True)
            return convs[:limit]

        if self.conversations is None:
            return []

        return [
            self._strip_internal_conversation_fields(conv)
            for conv in self.conversations.find({"student_id": student_id}, {"_id": 0})
            .sort("updated_at", -1)
            .limit(limit)
        ]

    def get_conversation(
        self,
        student_id: str,
        conversation_id: str,
        message_limit: int = 200,
        include_internal_state: bool = False,
    ):
        """Retrieve a single conversation and ONLY the messages belonging to it."""
        conv_id = self._normalize_conversation_id(conversation_id)

        if not self.is_available and not self._check_or_reconnect():
            if is_production_mode():
                raise PyMongoError("MongoDB is unavailable. Cannot get conversation in production mode.")
            conv = self.local_storage["conversations"].get((student_id, conv_id))
            messages = [
                dict(item)
                for item in self.local_storage["interactions"]
                if item.get("student_id") == student_id
                and self._normalize_conversation_id(item.get("conversation_id")) == conv_id
            ]
            for item in messages:
                item.setdefault("interaction_id", str(item.get("_id") or ""))
            messages = messages[-message_limit:]
            if conv is None and not messages:
                return None
            if conv is None:
                conv = {
                    "conversation_id": conv_id,
                    "student_id": student_id,
                    "title": self._derive_conversation_title(messages[0].get("question", "")),
                    "mode": "unified",
                    "message_count": len(messages),
                    "created_at": messages[0].get("timestamp"),
                    "updated_at": messages[-1].get("timestamp"),
                }
            conv_out = dict(conv) if include_internal_state else self._strip_internal_conversation_fields(conv)
            return {"conversation": conv_out, "messages": messages}

        conv = None
        if self.conversations is not None:
            conv = self.conversations.find_one(
                {"student_id": student_id, "conversation_id": conv_id},
                {"_id": 0},
            )

        messages = list(
            self.interactions.find(
                {"student_id": student_id, "conversation_id": conv_id},
            )
            .sort("timestamp", 1)
            .limit(message_limit)
        )
        for item in messages:
            item["interaction_id"] = str(item.pop("_id"))

        if conv is None and not messages:
            return None

        if conv is None:
            conv = {
                "conversation_id": conv_id,
                "student_id": student_id,
                "title": self._derive_conversation_title(messages[0].get("question", "")),
                "mode": "unified",
                "message_count": len(messages),
                "created_at": messages[0].get("timestamp"),
                "updated_at": messages[-1].get("timestamp"),
            }

        return {
            "conversation": (
                conv if include_internal_state else self._strip_internal_conversation_fields(conv)
            ),
            "messages": messages,
        }

    def delete_conversation(self, student_id: str, conversation_id: str) -> bool:
        """Delete a conversation and its scoped interactions for the authenticated student."""
        conv_id = self._normalize_conversation_id(conversation_id)

        if not self.is_available and not self._check_or_reconnect():
            if is_production_mode():
                raise PyMongoError("MongoDB is unavailable. Cannot delete conversation in production mode.")
            removed_conv = self.local_storage["conversations"].pop((student_id, conv_id), None) is not None
            before_count = len(self.local_storage["interactions"])
            self.local_storage["interactions"] = [
                item
                for item in self.local_storage["interactions"]
                if not (
                    item.get("student_id") == student_id
                    and self._normalize_conversation_id(item.get("conversation_id")) == conv_id
                )
            ]
            removed_msgs = len(self.local_storage["interactions"]) < before_count
            return bool(removed_conv or removed_msgs)

        deleted_conv = False
        if self.conversations is not None:
            conv_result = self.conversations.delete_one(
                {"student_id": student_id, "conversation_id": conv_id},
            )
            deleted_conv = getattr(conv_result, "deleted_count", 0) > 0

        deleted_msgs = False
        if self.interactions is not None:
            msg_result = self.interactions.delete_many(
                {"student_id": student_id, "conversation_id": conv_id},
            )
            deleted_msgs = getattr(msg_result, "deleted_count", 0) > 0

        return bool(deleted_conv or deleted_msgs)

    # ---------------------------------------------------------
    # Learning interactions
    # ---------------------------------------------------------

    def save_interaction(
        self,
        student_id,
        learning_context,
        educational_response,
        learning_steps=None,
        conversation_id="default",
        conversation_state=None,
    ):
        """Store the controller decision and generated wording."""
        conv_id = self._normalize_conversation_id(conversation_id)

        document = {
            "student_id": student_id,
            "conversation_id": conv_id,
            "question": learning_context["student_question"],
            "detected_emotion": learning_context.get(
                "detected_emotion",
                "unknown",
            ),
            "detected_terms": learning_context.get(
                "detected_terms",
                [],
            ),
            "status": learning_context["status"],
            "selected_skill": learning_context.get("skill"),
            "learning_objective": learning_context.get(
                "learning_objective"
            ),
            "recommended_activity": learning_context.get(
                "recommended_activity"
            ),
            "response": educational_response,
            "timestamp": self._now(),
        }
        assessment_result = learning_context.get("_assessment_result")
        if isinstance(assessment_result, dict):
            document["assessment_result"] = assessment_result
        if learning_steps is not None:
            document["learning_steps"] = learning_steps

        mode = "general_empathy" if learning_context.get("status") in {"general_empathy", "emotional_support"} else "unified"

        if not self.is_available and not self._check_or_reconnect():
            if is_production_mode():
                raise PyMongoError("MongoDB is unavailable. In-memory fallback is disabled in production to prevent data loss.")
            local_id = f"local-{uuid.uuid4()}"
            document["_id"] = local_id

            self.local_storage["interactions"].append(document)
            self._upsert_conversation_turn(
                student_id=student_id,
                conversation_id=conv_id,
                question=learning_context["student_question"],
                response_text=educational_response if isinstance(educational_response, str) else "",
                mode=mode,
                conversation_state=conversation_state,
            )

            return local_id

        result = self.interactions.insert_one(document)
        self._upsert_conversation_turn(
            student_id=student_id,
            conversation_id=conv_id,
            question=learning_context["student_question"],
            response_text=educational_response if isinstance(educational_response, str) else "",
            mode=mode,
            conversation_state=conversation_state,
        )

        return str(result.inserted_id)

    def get_interaction(self, student_id, interaction_id):
        """Return a student's saved interaction, if it exists."""
        if not isinstance(interaction_id, str) or not interaction_id:
            return None

        if not self.is_available and not self._check_or_reconnect():
            if is_production_mode():
                raise PyMongoError("MongoDB is unavailable. Cannot retrieve interaction in production mode.")
            return next(
                (
                    interaction
                    for interaction in self.local_storage["interactions"]
                    if interaction.get("student_id") == student_id
                    and interaction.get("_id") == interaction_id
                ),
                None,
            )

        if not ObjectId.is_valid(interaction_id):
            return None
        return self.interactions.find_one({
            "_id": ObjectId(interaction_id),
            "student_id": student_id,
        })

    @staticmethod
    def reflection_receipt_id(student_id, skill_id, objective_id, item_id, answer_fingerprint):
        key = "\x1f".join((
            str(student_id),
            str(skill_id),
            str(objective_id),
            str(item_id),
            str(answer_fingerprint),
        ))
        return str(ObjectId(hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]))

    def get_reflection_assessment_receipt(
        self,
        student_id,
        skill_id,
        objective_id,
        item_id,
        answer_fingerprint,
    ):
        receipt_id = self.reflection_receipt_id(
            student_id,
            skill_id,
            objective_id,
            item_id,
            answer_fingerprint,
        )
        return self.get_interaction(student_id, receipt_id)

    def save_reflection_assessment_receipt(
        self,
        student_id,
        skill_id,
        objective_id,
        item_id,
        answer,
        answer_fingerprint,
        assessment_result,
        source,
    ):
        receipt_id = self.reflection_receipt_id(
            student_id,
            skill_id,
            objective_id,
            item_id,
            answer_fingerprint,
        )
        receipt_object_id = ObjectId(receipt_id)
        document = {
            "_id": receipt_object_id,
            "student_id": student_id,
            "conversation_id": f"activity-assessment-{receipt_id}",
            "question": f"Reflection: {answer}",
            "status": "assessment_evaluated",
            "selected_skill": {"id": skill_id, "skill_id": skill_id},
            "learning_objective": {
                "id": objective_id,
                "objective_id": objective_id,
            },
            "item_id": item_id,
            "source": source,
            "assessment_result": assessment_result,
            "timestamp": self._now(),
        }

        if not self.is_available and not self._check_or_reconnect():
            if is_production_mode():
                raise PyMongoError(
                    "MongoDB is unavailable. Reflection assessments cannot be persisted in production."
                )
            local_receipt_id = str(receipt_object_id)
            existing = next(
                (
                    interaction
                    for interaction in self.local_storage["interactions"]
                    if interaction.get("_id") == local_receipt_id
                    and interaction.get("student_id") == student_id
                ),
                None,
            )
            if existing is None:
                document["_id"] = local_receipt_id
                self.local_storage["interactions"].append(document)
            return local_receipt_id

        try:
            self.interactions.insert_one(document)
        except DuplicateKeyError:
            pass
        return receipt_id

    def list_interactions(self, student_id, limit=100, conversation_id=None):
        """Return the authenticated student's most recent interactions, optionally scoped to conversation_id."""
        filter_conv = conversation_id.strip() if isinstance(conversation_id, str) and conversation_id.strip() else None

        if not self.is_available and not self._check_or_reconnect():
            if is_production_mode():
                raise PyMongoError("MongoDB is unavailable. Cannot list interactions in production mode.")
            interactions = [
                interaction
                for interaction in self.local_storage["interactions"]
                if interaction.get("student_id") == student_id
                and (filter_conv is None or self._normalize_conversation_id(interaction.get("conversation_id")) == filter_conv)
            ]
            return list(reversed(interactions[-limit:]))

        query = {"student_id": student_id}
        if filter_conv is not None:
            query["conversation_id"] = filter_conv

        return list(
            self.interactions.find(
                query,
                {"_id": 0},
            )
            .sort("timestamp", -1)
            .limit(limit)
        )

    # ---------------------------------------------------------
    # Progress helpers
    # ---------------------------------------------------------

    def _default_progress(self, student_id, skill_id):
        return {
            "student_id": student_id,
            "skill_id": skill_id,
            "completed_item_ids": [],
            "completed_objective_ids": [],
            "learning_events": [],
            "quiz_scores": {},
            "quiz_attempts": [],
            "reflections": {},
            "next_recommended_learning_objective": None,
        }

    @staticmethod
    def _normalize_progress_document(document):
        """Keep legacy progress documents compatible with update operations."""
        if not isinstance(document.get("completed_item_ids"), list):
            document["completed_item_ids"] = []
        if not isinstance(document.get("completed_objective_ids"), list):
            document["completed_objective_ids"] = []
        if not isinstance(document.get("learning_events"), list):
            document["learning_events"] = []
        if not isinstance(document.get("quiz_scores"), dict):
            document["quiz_scores"] = {}
        if not isinstance(document.get("quiz_attempts"), list):
            document["quiz_attempts"] = []
        if not isinstance(document.get("reflections"), dict):
            document["reflections"] = {}
        document.setdefault("next_recommended_learning_objective", None)
        return document

    def get_progress(self, student_id, skill_id):
        """
        Return progress for one student and one skill.

        Progress is stored using completed item IDs and
        completed objective IDs.
        """

        key = f"{student_id}:{skill_id}"

        if not self.is_available and not self._check_or_reconnect():
            if is_production_mode():
                raise PyMongoError("MongoDB is unavailable. Cannot retrieve student progress in production mode.")
            return self.local_storage["progress"].get(
                key,
                self._default_progress(student_id, skill_id),
            )

        document = self.progress.find_one(
            {
                "student_id": student_id,
                "skill_id": skill_id,
            },
            {
                "_id": 0,
            },
        )

        if not document:
            return self._default_progress(
                student_id,
                skill_id,
            )

        return self._normalize_progress_document(document)

    def get_all_progress(self, student_id):
        """Return progress documents for every skill owned by a student."""

        if not self.is_available and not self._check_or_reconnect():
            if is_production_mode():
                raise PyMongoError("MongoDB is unavailable. Cannot retrieve student progress in production mode.")
            return [
                progress
                for progress in self.local_storage["progress"].values()
                if progress.get("student_id") == student_id
            ]

        documents = self.progress.find(
            {"student_id": student_id},
            {"_id": 0},
        )

        result = []
        for document in documents:
            result.append(self._normalize_progress_document(document))

        return result

    # ---------------------------------------------------------
    # Complete learning item
    # ---------------------------------------------------------

    @staticmethod
    def _merge_learning_event(
        progress,
        skill_id,
        item_id,
        objective_id,
        source,
        status,
        timestamp,
        completion_evidence=None,
    ):
        events = progress.setdefault("learning_events", [])
        event = next(
            (item for item in events if item.get("content_item_id") == item_id),
            None,
        )
        is_new_event = event is None
        was_completed = bool(event and event.get("status") == "completed")
        if event is None:
            event = {
                "skill_id": skill_id,
                "objective_id": objective_id,
                "content_item_id": item_id,
                "source": source,
                "sources": [source],
                "status": status,
                "introduced_at": timestamp,
            }
            events.append(event)
        else:
            if objective_id and not event.get("objective_id"):
                event["objective_id"] = objective_id
            event.setdefault("sources", [])
            if source not in event["sources"]:
                event["sources"].append(source)
            if status == "completed":
                event["status"] = "completed"

        if status == "completed":
            event["status"] = "completed"
            event["completed_at"] = timestamp
            if completion_evidence is not None and (is_new_event or not was_completed):
                event["completion_evidence"] = completion_evidence

    def record_learning_event(
        self,
        student_id,
        skill_id,
        item_id,
        objective_id=None,
        source="skills_page",
        status="completed",
        completion_evidence=None,
    ):
        """Record one deduplicated learning event for a curriculum item."""

        timestamp = self._now()
        key = f"{student_id}:{skill_id}"

        if not self.is_available and not self._check_or_reconnect():
            if is_production_mode():
                raise PyMongoError("MongoDB is unavailable. Learning events cannot be saved in production.")
            if key not in self.local_storage["progress"]:
                self.local_storage["progress"][key] = {
                    **self._default_progress(student_id, skill_id),
                    "created_at": timestamp,
                }
            progress = self.local_storage["progress"][key]
            self._merge_learning_event(
                progress,
                skill_id,
                item_id,
                objective_id,
                source,
                status,
                timestamp,
                completion_evidence,
            )
            if status == "completed" and item_id not in progress["completed_item_ids"]:
                progress["completed_item_ids"].append(item_id)
            progress["updated_at"] = timestamp
            return progress

        current = self.get_progress(student_id, skill_id)
        self._merge_learning_event(
            current,
            skill_id,
            item_id,
            objective_id,
            source,
            status,
            timestamp,
            completion_evidence,
        )
        update = {
            "$set": {
                "learning_events": current["learning_events"],
                "updated_at": timestamp,
            },
            "$setOnInsert": {"created_at": timestamp},
        }
        if status == "completed":
            update["$addToSet"] = {"completed_item_ids": item_id}
        self.progress.update_one(
            {"student_id": student_id, "skill_id": skill_id},
            update,
            upsert=True,
        )
        return self.get_progress(student_id, skill_id)

    def complete_item(
        self,
        student_id,
        skill_id,
        item_id,
        objective_id=None,
        next_objective=None,
        required_item_ids=None,
        objective_completion_requirements=None,
        quiz_score=None,
        source="skills_page",
        reflection_text=None,
        completion_evidence=None,
    ):
        """
        Mark a learning item as completed.

        Example item:
            activity
            practice
            assessment
            reflection
        """

        key = f"{student_id}:{skill_id}"
        now = self._now()

        if not self.is_available and not self._check_or_reconnect():
            if is_production_mode():
                raise PyMongoError("MongoDB is unavailable. Student progress cannot be recorded in production.")

            if key not in self.local_storage["progress"]:
                self.local_storage["progress"][key] = {
                    **self._default_progress(
                        student_id,
                        skill_id,
                    ),
                    "created_at": now,
                }

            progress = self.local_storage["progress"][key]

            if quiz_score is not None:
                scores = progress.setdefault("quiz_scores", {})
                previous_score = scores.get(item_id)
                scores[item_id] = (
                    max(previous_score, quiz_score)
                    if isinstance(previous_score, (int, float))
                    and not isinstance(previous_score, bool)
                    else quiz_score
                )
                progress.setdefault("quiz_attempts", []).append({
                    "item_id": item_id,
                    "score": quiz_score,
                    "timestamp": now,
                })

            if item_id not in progress["completed_item_ids"]:
                progress["completed_item_ids"].append(item_id)

            if reflection_text:
                progress.setdefault("reflections", {})[item_id] = reflection_text

            self._merge_learning_event(
                progress,
                skill_id,
                item_id,
                objective_id,
                source,
                "completed",
                now,
                completion_evidence,
            )

            requirements = objective_completion_requirements
            if requirements:
                is_objective_complete = self._objective_requirements_met(
                    requirements,
                    progress["completed_item_ids"],
                    progress.get("quiz_scores", {}),
                )
            else:
                required_item_ids = set(required_item_ids or [])
                is_objective_complete = required_item_ids.issubset(
                    progress["completed_item_ids"]
                )
            if objective_id and is_objective_complete:
                if objective_id not in progress[
                    "completed_objective_ids"
                ]:
                    progress[
                        "completed_objective_ids"
                    ].append(objective_id)

            if next_objective is not None:
                progress[
                    "next_recommended_learning_objective"
                ] = next_objective

            progress["updated_at"] = now

            return progress

        update = {
            "$addToSet": {
                "completed_item_ids": item_id,
            },
            "$set": {
                "updated_at": now,
            },
            "$setOnInsert": {
                "created_at": now,
            },
        }

        required_item_ids = set(required_item_ids or [])
        current = self.get_progress(student_id, skill_id)
        completed_item_ids = set(current.get("completed_item_ids", []))
        completed_item_ids.add(item_id)
        quiz_scores = current.get("quiz_scores", {})
        if quiz_score is not None:
            previous_score = quiz_scores.get(item_id)
            quiz_scores = {
                **quiz_scores,
                item_id: (
                    max(previous_score, quiz_score)
                    if isinstance(previous_score, (int, float))
                    and not isinstance(previous_score, bool)
                    else quiz_score
                ),
            }

        # Older documents may contain null progress fields. Repair those
        # fields before using array/map update operators below.
        self.progress.update_one(
            {
                "student_id": student_id,
                "skill_id": skill_id,
                "$or": [
                    {"completed_item_ids": {"$exists": False}},
                    {"completed_item_ids": None},
                    {"completed_objective_ids": {"$exists": False}},
                    {"completed_objective_ids": None},
                    {"learning_events": {"$exists": False}},
                    {"learning_events": None},
                    {"quiz_scores": {"$exists": False}},
                    {"quiz_scores": None},
                    {"quiz_attempts": {"$exists": False}},
                    {"quiz_attempts": None},
                ],
            },
            {
                "$set": {
                    "completed_item_ids": current["completed_item_ids"],
                    "completed_objective_ids": current["completed_objective_ids"],
                    "learning_events": current["learning_events"],
                    "quiz_scores": current["quiz_scores"],
                    "quiz_attempts": current.get("quiz_attempts", []),
                }
            },
        )

        if objective_completion_requirements:
            is_objective_complete = self._objective_requirements_met(
                objective_completion_requirements,
                completed_item_ids,
                quiz_scores,
            )
        else:
            is_objective_complete = required_item_ids.issubset(
                completed_item_ids
            )
        if objective_id and is_objective_complete:
            update["$addToSet"][
                "completed_objective_ids"
            ] = objective_id

        if next_objective is not None:
            update["$set"][
                "next_recommended_learning_objective"
            ] = next_objective

        if quiz_score is not None:
            update["$set"][f"quiz_scores.{item_id}"] = quiz_scores[item_id]
            update["$push"] = {
                "quiz_attempts": {
                    "item_id": item_id,
                    "score": quiz_score,
                    "timestamp": now,
                }
            }

        if reflection_text:
            update["$set"][f"reflections.{item_id}"] = reflection_text

        self.progress.update_one(
            {
                "student_id": student_id,
                "skill_id": skill_id,
            },
            update,
            upsert=True,
        )

        self.record_learning_event(
            student_id,
            skill_id,
            item_id,
            objective_id=objective_id,
            source=source,
            status="completed",
            completion_evidence=completion_evidence,
        )

        progress = self.get_progress(student_id, skill_id)
        if objective_id and objective_completion_requirements and self._objective_requirements_met(
            objective_completion_requirements,
            progress.get("completed_item_ids", []),
            progress.get("quiz_scores", {}),
        ):
            self.progress.update_one(
                {"student_id": student_id, "skill_id": skill_id},
                {"$addToSet": {"completed_objective_ids": objective_id}},
            )
            progress = self.get_progress(student_id, skill_id)
        return progress

    def record_reflection_reattempt(
        self,
        student_id,
        skill_id,
        item_id,
        reflection_text,
        objective_id=None,
        source="skills_page",
    ):
        """
        Persist a reflection reattempt response without modifying completion status,
        completed_item_ids, completed_objective_ids, learning_events, or course progress.
        """
        key = f"{student_id}:{skill_id}"
        now = self._now()

        if not self.is_available and not self._check_or_reconnect():
            if is_production_mode():
                raise PyMongoError(
                    "MongoDB is unavailable. Student progress cannot be recorded in production."
                )

            if key not in self.local_storage["progress"]:
                self.local_storage["progress"][key] = {
                    **self._default_progress(student_id, skill_id),
                    "created_at": now,
                }

            progress = self.local_storage["progress"][key]
            if reflection_text:
                progress.setdefault("reflections", {})[item_id] = reflection_text
            progress["updated_at"] = now
            return progress

        update = {
            "$set": {
                "updated_at": now,
            },
            "$setOnInsert": {
                "created_at": now,
                "completed_item_ids": [],
                "completed_objective_ids": [],
                "learning_events": [],
                "quiz_scores": {},
                "quiz_attempts": [],
            },
        }
        if reflection_text:
            update["$set"][f"reflections.{item_id}"] = reflection_text

        self.progress.update_one(
            {
                "student_id": student_id,
                "skill_id": skill_id,
            },
            update,
            upsert=True,
        )
        return self.get_progress(student_id, skill_id)

    def record_practice_reattempt(
        self,
        student_id,
        skill_id,
        item_id,
        practice_response=None,
        objective_id=None,
        source="skills_page",
    ):
        """
        Persist a Personal Practice repeat response without modifying completion status,
        completed_item_ids, completed_objective_ids, learning_events, or course progress.
        """
        key = f"{student_id}:{skill_id}"
        now = self._now()

        if not self.is_available and not self._check_or_reconnect():
            if is_production_mode():
                raise PyMongoError(
                    "MongoDB is unavailable. Student progress cannot be recorded in production."
                )

            if key not in self.local_storage["progress"]:
                self.local_storage["progress"][key] = {
                    **self._default_progress(student_id, skill_id),
                    "created_at": now,
                }

            progress = self.local_storage["progress"][key]
            if practice_response is not None:
                progress.setdefault("practice_responses", {})[item_id] = practice_response
            progress["updated_at"] = now
            return progress

        update = {
            "$set": {
                "updated_at": now,
            },
            "$setOnInsert": {
                "created_at": now,
                "completed_item_ids": [],
                "completed_objective_ids": [],
                "learning_events": [],
                "quiz_scores": {},
                "quiz_attempts": [],
            },
        }
        if practice_response is not None:
            update["$set"][f"practice_responses.{item_id}"] = practice_response

        self.progress.update_one(
            {
                "student_id": student_id,
                "skill_id": skill_id,
            },
            update,
            upsert=True,
        )
        return self.get_progress(student_id, skill_id)

    @staticmethod
    def _objective_requirements_met(requirements, completed_item_ids, quiz_scores):
        completed_item_ids = set(completed_item_ids or [])
        quiz_scores = quiz_scores or {}
        activity_item_ids = requirements.get("activity_item_ids", [])
        quiz_passing_scores = requirements.get("quiz_passing_scores", {})
        has_activities = bool(activity_item_ids)
        has_quizzes = bool(quiz_passing_scores)
        require_all = bool(requirements.get("require_all_activities"))
        activity_completed = (
            (
                all(
                    item_id in completed_item_ids
                    for item_id in activity_item_ids
                )
                if require_all
                else any(
                    item_id in completed_item_ids
                    for item_id in activity_item_ids
                )
            )
            if has_activities
            else has_quizzes
        )
        quiz_passed = (
            any(
                item_id in completed_item_ids
                and isinstance(quiz_scores.get(item_id), (int, float))
                and not isinstance(quiz_scores.get(item_id), bool)
                and quiz_scores[item_id] >= required_score
                for item_id, required_score in quiz_passing_scores.items()
            )
            if has_quizzes
            else has_activities
        )
        return activity_completed and quiz_passed

    def record_quiz_attempt(
        self,
        student_id,
        skill_id,
        item_id,
        score,
        objective_id=None,
        source="skills_page",
    ):
        """Persist a quiz attempt without treating a failing score as completion."""
        key = f"{student_id}:{skill_id}"
        now = self._now()
        attempt = {"item_id": item_id, "score": score, "timestamp": now}
        if not self.is_available:
            if key not in self.local_storage["progress"]:
                self.local_storage["progress"][key] = {
                    **self._default_progress(student_id, skill_id),
                    "created_at": now,
                }
            progress = self.local_storage["progress"][key]
            scores = progress.setdefault("quiz_scores", {})
            previous_score = scores.get(item_id)
            scores[item_id] = (
                max(previous_score, score)
                if isinstance(previous_score, (int, float))
                and not isinstance(previous_score, bool)
                else score
            )
            progress.setdefault("quiz_attempts", []).append(attempt)
            self._merge_learning_event(
                progress,
                skill_id,
                item_id,
                objective_id,
                source,
                "quiz_attempt",
                now,
            )
            progress["updated_at"] = now
            return progress

        current = self.get_progress(student_id, skill_id)
        scores = current.get("quiz_scores", {})
        self.progress.update_one(
            {
                "student_id": student_id,
                "skill_id": skill_id,
                "$or": [
                    {"quiz_attempts": {"$exists": False}},
                    {"quiz_attempts": None},
                ],
            },
            {"$set": {"quiz_attempts": current.get("quiz_attempts", [])}},
        )
        previous_score = scores.get(item_id)
        if isinstance(previous_score, (int, float)) and not isinstance(
            previous_score, bool
        ):
            score = max(previous_score, score)
        scores = {**scores, item_id: score}
        update = {
            "$set": {
                "quiz_scores": scores,
                "learning_events": current["learning_events"],
                "updated_at": now,
            },
            "$push": {"quiz_attempts": attempt},
            "$setOnInsert": {"created_at": now},
        }
        if objective_id:
            self._merge_learning_event(
                current,
                skill_id,
                item_id,
                objective_id,
                source,
                "quiz_attempt",
                now,
            )
            update["$set"]["learning_events"] = current["learning_events"]
        self.progress.update_one(
            {"student_id": student_id, "skill_id": skill_id},
            update,
            upsert=True,
        )
        return self.get_progress(student_id, skill_id)

    # ---------------------------------------------------------
    # Complete objective
    # ---------------------------------------------------------

    def complete_objective(
        self,
        student_id,
        skill_id,
        objective,
        next_objective,
    ):
        """
        Mark an explicitly confirmed objective as complete.

        Kept for compatibility with the existing API.
        """

        key = f"{student_id}:{skill_id}"
        now = self._now()

        objective_id = objective["id"]

        if not self.is_available:

            if key not in self.local_storage["progress"]:
                self.local_storage["progress"][key] = {
                    **self._default_progress(
                        student_id,
                        skill_id,
                    ),
                    "created_at": now,
                }

            progress = self.local_storage["progress"][key]

            if objective_id not in progress[
                "completed_objective_ids"
            ]:
                progress[
                    "completed_objective_ids"
                ].append(objective_id)

            if next_objective is not None:
                progress[
                    "next_recommended_learning_objective"
                ] = next_objective

            progress["updated_at"] = now

            return progress

        self.progress.update_one(
            {
                "student_id": student_id,
                "skill_id": skill_id,
            },
            {
                "$set": {
                    "next_recommended_learning_objective":
                        next_objective,
                    "updated_at": now,
                },
                "$addToSet": {
                    "completed_objective_ids":
                        objective_id,
                },
                "$setOnInsert": {
                    "created_at": now,
                },
            },
            upsert=True,
        )

        return self.get_progress(
            student_id,
            skill_id,
        )

    # ---------------------------------------------------------
    # Evaluation
    # ---------------------------------------------------------

    def save_evaluation(
        self,
        interaction_id,
        reviewer_id,
        evaluation,
    ):
        """Save human review data."""

        document = {
            "interaction_id": (
                ObjectId(interaction_id)
                if not interaction_id.startswith("local-")
                else interaction_id
            ),
            "reviewer_id": reviewer_id,
            "correct_skill_selected":
                evaluation["correct_skill_selected"],
            "activity_matches_emotion":
                evaluation["activity_matches_emotion"],
            "response_educationally_aligned":
                evaluation[
                    "response_educationally_aligned"
                ],
            "notes": evaluation.get("notes", ""),
            "timestamp": self._now(),
        }

        if not self.is_available:
            local_id = f"local-{uuid.uuid4()}"

            document["_id"] = local_id

            self.local_storage[
                "evaluations"
            ].append(document)

            return local_id

        result = self.evaluations.insert_one(document)

        return str(result.inserted_id)

    # ---------------------------------------------------------
    # Evaluation summary
    # ---------------------------------------------------------

    def evaluation_summary(self):
        """Return human-review percentages."""

        if not self.is_available:

            evaluations = self.local_storage[
                "evaluations"
            ]

            if not evaluations:
                return {
                    "reviewed_interactions": 0
                }

            count = len(evaluations)

            correct_count = sum(
                1
                for e in evaluations
                if e.get("correct_skill_selected")
            )

            activity_match_count = sum(
                1
                for e in evaluations
                if e.get(
                    "activity_matches_emotion"
                )
            )

            alignment_count = sum(
                1
                for e in evaluations
                if e.get(
                    "response_educationally_aligned"
                )
            )

            return {
                "reviewed_interactions": count,
                "correct_skill_selection_rate":
                    round(
                        correct_count
                        / count
                        * 100,
                        1,
                    ),
                "activity_emotion_match_rate":
                    round(
                        activity_match_count
                        / count
                        * 100,
                        1,
                    ),
                "educational_alignment_rate":
                    round(
                        alignment_count
                        / count
                        * 100,
                        1,
                    ),
            }

        pipeline = [
            {
                "$group": {
                    "_id": None,
                    "reviewed_interactions": {
                        "$sum": 1
                    },
                    "correct_skill_selection_rate": {
                        "$avg": {
                            "$cond": [
                                "$correct_skill_selected",
                                1,
                                0,
                            ]
                        }
                    },
                    "activity_emotion_match_rate": {
                        "$avg": {
                            "$cond": [
                                "$activity_matches_emotion",
                                1,
                                0,
                            ]
                        }
                    },
                    "educational_alignment_rate": {
                        "$avg": {
                            "$cond": [
                                "$response_educationally_aligned",
                                1,
                                0,
                            ]
                        }
                    },
                }
            }
        ]

        summary = next(
            self.evaluations.aggregate(pipeline),
            None,
        )

        if not summary:
            return {
                "reviewed_interactions": 0
            }

        summary.pop("_id", None)

        for key in (
            "correct_skill_selection_rate",
            "activity_emotion_match_rate",
            "educational_alignment_rate",
        ):
            summary[key] = round(
                summary[key] * 100,
                1,
            )

        return summary