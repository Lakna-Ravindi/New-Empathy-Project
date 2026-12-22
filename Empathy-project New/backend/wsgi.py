"""WSGI entry point for production Gunicorn deployment."""

from server import app

application = app
