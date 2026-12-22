"""Shared MongoDB configuration for all backend services."""

import os
from pathlib import Path
from threading import Lock

from dotenv import load_dotenv
from pymongo import MongoClient


BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(BACKEND_DIR / ".env")

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "empathy_learning")

_client_lock = Lock()
_shared_clients: dict[str, MongoClient] = {}


def mongo_settings() -> tuple[str, str]:
    """Return the configured URI and database name without logging secrets."""
    return MONGODB_URI, MONGODB_DATABASE


def get_mongo_client(uri: str | None = None, server_selection_timeout_ms: int = 5000) -> MongoClient:
    """Return a shared per-process MongoClient for the given URI."""
    target_uri = uri or MONGODB_URI
    with _client_lock:
        client = _shared_clients.get(target_uri)
        if client is None:
            client = MongoClient(
                target_uri,
                serverSelectionTimeoutMS=server_selection_timeout_ms,
                connectTimeoutMS=5000,
                socketTimeoutMS=15000,
                maxPoolSize=int(os.getenv("MONGODB_MAX_POOL_SIZE", "50")),
            )
            _shared_clients[target_uri] = client
        return client


def reset_mongo_clients() -> None:
    """Close and clear cached MongoClient instances (useful after fork or in tests)."""
    with _client_lock:
        for client in _shared_clients.values():
            try:
                client.close()
            except Exception:
                pass
        _shared_clients.clear()
