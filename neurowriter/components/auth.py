from passlib.context import CryptContext
from sqlalchemy import select
from sqlalchemy.orm import Session
from ..db import User
from ..config import settings


class AuthService:
    """Owns credential hashing and user lifecycle; UI/API never handles hashes."""

    def __init__(self) -> None:
        self.passwords = CryptContext(schemes=["bcrypt"], deprecated="auto")

    def seed_admin(self, db: Session) -> None:
        if db.scalar(select(User).where(User.username == settings.admin_username)) is None:
            db.add(User(username=settings.admin_username, password_hash=self.passwords.hash(settings.admin_password), role="admin"))
            db.commit()

    def authenticate(self, db: Session, username: str, password: str) -> User | None:
        user = db.scalar(select(User).where(User.username == username.strip()))
        if not user or not user.enabled or not self.passwords.verify(password, user.password_hash):
            return None
        return user

    def create_user(self, db: Session, username: str, password: str, role: str) -> User:
        username = username.strip()
        if not username or len(password) < 8 or role not in {"admin", "analyst"}:
            raise ValueError("Please fill all required fields correctly.")
        if db.scalar(select(User).where(User.username == username)):
            raise ValueError("Username already exists.")
        user = User(username=username, password_hash=self.passwords.hash(password), role=role)
        db.add(user)
        db.commit()
        db.refresh(user)
        return user

    def update_user(self, db: Session, user: User, role: str, password: str | None = None) -> User:
        """Update account access without exposing or storing a plain-text password."""
        if role not in {"admin", "analyst"}:
            raise ValueError("Select a valid role.")
        if password and len(password) < 8:
            raise ValueError("A replacement password must be at least 8 characters.")
        user.role = role
        if password:
            user.password_hash = self.passwords.hash(password)
        db.commit()
        db.refresh(user)
        return user
