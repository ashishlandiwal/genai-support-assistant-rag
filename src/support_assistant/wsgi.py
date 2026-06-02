"""WSGI entrypoint for production servers (e.g. gunicorn support_assistant.wsgi:app)."""
from .app import create_app

app = create_app()
