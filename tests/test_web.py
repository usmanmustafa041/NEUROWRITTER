from io import BytesIO
from uuid import uuid4
from fastapi.testclient import TestClient
from sqlalchemy import delete
from neurowriter.main import app
from neurowriter.db import SessionLocal, User


def test_authentication_rbac_and_invalid_upload():
    with TestClient(app) as anonymous:
        assert anonymous.get("/health").status_code == 200
        assert anonymous.get("/dashboard").status_code == 401
        assert anonymous.post("/login", data={"username": "admin", "password": "wrong"}).status_code == 401

    username = f"analyst_{uuid4().hex[:8]}"
    with TestClient(app) as admin:
        assert admin.post("/login", data={"username": "admin", "password": "admin123"}).status_code == 200
        created = admin.post("/users", data={"username": username, "password": "strongpass", "role": "analyst"})
        assert created.status_code == 200

    with TestClient(app) as analyst:
        assert analyst.post("/login", data={"username": username, "password": "strongpass"}).status_code == 200
        assert analyst.get("/users").status_code == 403
        invalid = analyst.post("/upload", files={"eeg_file": ("notes.txt", BytesIO(b"not edf"), "text/plain")})
        assert invalid.status_code == 400

    with SessionLocal() as db:
        db.execute(delete(User).where(User.username == username)); db.commit()
