"""Vercel serverless entry point.

Vercel provides only temporary writable storage. For durable production storage,
configure an external database and object store instead of this demo adapter.
"""
import os

os.environ.setdefault("NEUROWRITER_DATA_DIR", "/tmp/neurowriter-data")
os.environ.setdefault("NEUROWRITER_ENV", "development")
os.environ.setdefault("NEUROWRITER_SESSION_SECRET", os.getenv("NEUROWRITER_SESSION_SECRET", "vercel-demo-secret-key-1234567890ab"))

from neurowriter.main import app

__all__ = ["app"]
