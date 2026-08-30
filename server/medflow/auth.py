from datetime import datetime, timedelta, timezone

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Cookie, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import Settings, get_settings
from .db import get_db
from .models import User

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login", auto_error=False)
ALGORITHM = "HS256"
password_hasher = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=2)


def hash_password(password: str) -> str:
    return password_hasher.hash(password)


def authenticate(db: Session, username: str, password: str) -> User | None:
    user = db.scalar(select(User).where(User.username == username))
    if not user or not user.active:
        return None
    try:
        if not password_hasher.verify(user.password_hash, password):
            return None
    except (VerifyMismatchError, InvalidHashError):
        return None
    if password_hasher.check_needs_rehash(user.password_hash):
        user.password_hash = hash_password(password)
        db.commit()
    return user


def create_token(subject: str, settings: Settings, token_type: str = "access") -> str:
    lifetime = timedelta(minutes=settings.jwt_expire_minutes) if token_type == "access" else timedelta(days=settings.refresh_expire_days)
    expires = datetime.now(timezone.utc) + lifetime
    return jwt.encode({"sub": subject, "type": token_type, "exp": expires}, settings.jwt_secret, algorithm=ALGORITHM)


def decode_token(token: str, settings: Settings, expected_type: str = "access") -> str:
    payload = jwt.decode(token, settings.jwt_secret, algorithms=[ALGORITHM])
    subject = payload.get("sub")
    if not subject or payload.get("type") != expected_type:
        raise ValueError("invalid token claims")
    return str(subject)


def current_user(
    bearer_token: str | None = Depends(oauth2_scheme),
    access_token: str | None = Cookie(default=None),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db),
) -> str:
    token = bearer_token or access_token
    if not settings.auth_required and not token:
        return settings.admin_username
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing access token")
    try:
        username = decode_token(token, settings)
    except (JWTError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid access token") from exc
    user = db.scalar(select(User).where(User.username == username))
    if not user or not user.active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Account unavailable")
    return username
