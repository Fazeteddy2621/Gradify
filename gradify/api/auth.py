from __future__ import annotations

import re
import threading
import time
from collections import defaultdict

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import storage
from ..config import settings
from ..db import get_db
from ..models import AuthSession, User
from ..security import (COOKIE_NAME, create_session, current_user, destroy_session, hash_password, session_csrf,
                        validate_password_strength, verify_password)

router = APIRouter(prefix="/api/auth", tags=["auth"])

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_attempts: dict[str, list[float]] = defaultdict(list)
_lock = threading.Lock()
WINDOW, MAX_ATTEMPTS = 300, 8


def _throttle(key: str) -> None:
    now = time.time()
    with _lock:
        _attempts[key] = [t for t in _attempts[key] if now - t < WINDOW]
        if len(_attempts[key]) >= MAX_ATTEMPTS:
            raise HTTPException(429, "Too many sign-in attempts. Please wait a few minutes.")
        _attempts[key].append(now)


class RegisterIn(BaseModel):
    email: str = Field(max_length=255)
    name: str = Field(min_length=1, max_length=200)
    password: str = Field(min_length=1, max_length=200)
    school: str | None = Field(default=None, max_length=200)


class LoginIn(BaseModel):
    email: str = Field(max_length=255)
    password: str = Field(max_length=200)


def _set_cookie(resp: Response, token: str) -> None:
    resp.set_cookie(COOKIE_NAME, token, httponly=True, samesite="lax", secure=settings.secure_cookies,
                    max_age=settings.session_hours * 3600, path="/")


def _user_out(u: User, csrf: str | None) -> dict:
    return {"id": u.id, "email": u.email, "name": u.name, "school": u.school, "csrf_token": csrf}


@router.post("/register")
def register(body: RegisterIn, response: Response, request: Request, db: Session = Depends(get_db)):
    if not settings.allow_registration:
        raise HTTPException(403, "Registration is disabled on this server.")
    _throttle("reg:" + (request.client.host if request.client else "?"))
    email = body.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(422, "Enter a valid email address.")
    err = validate_password_strength(body.password)
    if err:
        raise HTTPException(422, err)
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(409, "An account with this email already exists.")
    u = User(email=email, name=body.name.strip(), school=(body.school or "").strip() or None, password_hash=hash_password(body.password))
    db.add(u)
    db.commit()
    token, csrf = create_session(db, u)
    _set_cookie(response, token)
    return _user_out(u, csrf)


@router.post("/login")
def login(body: LoginIn, response: Response, request: Request, db: Session = Depends(get_db)):
    email = body.email.strip().lower()
    _throttle("login:" + email)
    _throttle("ip:" + (request.client.host if request.client else "?"))
    u = db.scalar(select(User).where(User.email == email))
    if not u or not verify_password(body.password, u.password_hash):
        raise HTTPException(401, "Incorrect email or password.")
    token, csrf = create_session(db, u)
    _set_cookie(response, token)
    return _user_out(u, csrf)


@router.post("/logout")
def logout(request: Request, response: Response, db: Session = Depends(get_db), user: User = Depends(current_user)):
    tok = request.cookies.get(COOKIE_NAME)
    if tok:
        destroy_session(db, tok)
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"ok": True}


@router.get("/me")
def me(request: Request, db: Session = Depends(get_db), user: User = Depends(current_user)):
    return _user_out(user, session_csrf(db, request))


class DeleteAccountIn(BaseModel):
    password: str


@router.post("/delete-account")
def delete_account(body: DeleteAccountIn, response: Response, db: Session = Depends(get_db), user: User = Depends(current_user)):
    """Delete the teacher account and ALL associated student data and files."""
    if not verify_password(body.password, user.password_hash):
        raise HTTPException(403, "Password is incorrect.")
    storage.delete_owner_tree(user.id)
    for s in db.scalars(select(AuthSession).where(AuthSession.user_id == user.id)).all():
        db.delete(s)
    db.delete(user)
    db.commit()
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"ok": True}
