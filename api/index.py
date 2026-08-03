"""Vercel serverless entry point.

Vercel provides only temporary writable storage. For durable production storage,
configure an external database and object store instead of this demo adapter.
"""
import os

os.environ.setdefault("NEUROWRITER_DATA_DIR", "/tmp/neurowriter-data")
os.environ.setdefault("NEUROWRITER_ENV", "production")

from neurowriter.main import app

__all__ = ["app"]
