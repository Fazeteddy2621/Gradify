"""Authentication: scrypt password hashing, opaque session tokens, CSRF.

Session tokens are random 256-bit values stored only as SHA-256 hashes, so a
database leak does not reveal live sessions. The cookie is HttpOnly and
SameSite=Lax; state-changing requests must also send the per-session CSRF
token in the `X-CSRF-Token` header.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from datetime import timedelta
from typing import Optional

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import settings
from .db import get_db
from .models import AuthSession, User, utcnow

COOKIE_NAME = "gradify_session"
_SCRYPT = dict(n=2**14, r=8, p=1, dklen=32)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)
    return "scrypt$" + base64.b64encode(salt).decode() + "$" + base64.b64encode(dk).decode()


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, salt_b64, dk_b64 = stored.split("$")
        if algo != "scrypt":
            return False
        dk = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt_b64), **_SCRYPT)
        return hmac.compare_digest(dk, base64.b64decode(dk_b64))
    except Exception:
        return False


def validate_password_strength(password: str) -> Optional[str]:
    if len(password) < 10:
        return "Password must be at least 10 characters."
    if password.lower() == password and password.upper() == password and not any(c.isdigit() for c in password):
        return "Password must contain letters or digits."
    return None


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(db: Session, user: User) -> tuple[str, str]:
    token = secrets.token_urlsafe(32)
    csrf = secrets.token_urlsafe(24)
    db.add(AuthSession(token_hash=_token_hash(token), user_id=user.id, csrf_token=csrf,
                       expires_at=utcnow() + timedelta(hours=settings.session_hours)))
    db.commit()
    return token, csrf


def destroy_session(db: Session, token: str) -> None:
    s = db.get(AuthSession, _token_hash(token))
    if s:
        db.delete(s)
        db.commit()


def _load_session(db: Session, request: Request) -> Optional[AuthSession]:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return None
    s = db.get(AuthSession, _token_hash(token))
    if not s:
        return None
    if s.expires_at < utcnow():
        db.delete(s)
        db.commit()
        return None
    return s


SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def current_user(request: Request, db: Session = Depends(get_db)) -> User:
    s = _load_session(db, request)
    if not s:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not signed in.")
    if request.method not in SAFE_METHODS:
        sent = request.headers.get("x-csrf-token", "")
        if not hmac.compare_digest(sent, s.csrf_token):
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Missing or invalid CSRF token.")
    user = db.get(User, s.user_id)
    if not user:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not signed in.")
    request.state.csrf = s.csrf_token
    return user


def session_csrf(db: Session, request: Request) -> Optional[str]:
    s = _load_session(db, request)
    return s.csrf_token if s else None


def purge_expired_sessions(db: Session) -> int:
    rows = db.scalars(select(AuthSession).where(AuthSession.expires_at < utcnow())).all()
    for r in rows:
        db.delete(r)
    db.commit()
    return len(rows)
