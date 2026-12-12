
import os
import re
import hashlib
import secrets
from pathlib import Path
from datetime import datetime, timezone

from dotenv import load_dotenv
from authlib.integrations.starlette_client import OAuth
from bson import ObjectId
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from backend.db import users

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

FRONTEND_URL = "http://127.0.0.1:5173"

GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET")
GOOGLE_REDIRECT_URI = os.getenv(
    "GOOGLE_REDIRECT_URI",
    "http://127.0.0.1:8000/auth/callback"
)

router = APIRouter()

oauth = OAuth()

if GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET:
    oauth.register(
        name="google",
        client_id=GOOGLE_CLIENT_ID,
        client_secret=GOOGLE_CLIENT_SECRET,
        server_metadata_url=(
            "https://accounts.google.com/"
            ".well-known/openid-configuration"
        ),
        client_kwargs={"scope": "openid email profile"},
    )


class SignupBody(BaseModel):
    name: str
    email: str
    password: str


class LoginBody(BaseModel):
    email: str
    password: str


def hash_password(password, salt=None):
    salt = salt or secrets.token_bytes(16)

    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        200_000
    )

    return salt.hex(), digest.hex()


def check_password(password, salt_hex, hash_hex):
    _, digest = hash_password(
        password,
        bytes.fromhex(salt_hex)
    )

    return secrets.compare_digest(digest, hash_hex)


def public_user(user):
    return {
        "id": str(user["_id"]),
        "name": user.get("name", ""),
        "email": user.get("email", ""),
        "picture": user.get("picture", "")
    }


def get_current_user(request: Request):
    user_id = request.session.get("user_id")

    if not user_id:
        return None

    try:
        user = users.find_one({"_id": ObjectId(user_id)})
    except Exception:
        user = None

    if not user:
        request.session.clear()

    return user


@router.post("/api/signup")
def signup(body: SignupBody, request: Request):
    name = body.name.strip()
    email = body.email.strip().lower()
    password = body.password

    if len(name) < 2:
        raise HTTPException(400, "Please enter your name.")

    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
        raise HTTPException(400, "Enter a valid email address.")

    if len(password) < 8:
        raise HTTPException(
            400,
            "Password must contain at least 8 characters."
        )

    if users.find_one({"email": email}):
        raise HTTPException(409, "Email already registered.")

    salt, password_hash = hash_password(password)

    user = {
        "name": name,
        "email": email,
        "password_salt": salt,
        "password_hash": password_hash,
        "picture": "",
        "created_at": datetime.now(timezone.utc),
        "last_login": datetime.now(timezone.utc)
    }

    result = users.insert_one(user)

    request.session.clear()
    request.session["user_id"] = str(result.inserted_id)

    return {
        "success": True,
        "user": public_user({
            **user,
            "_id": result.inserted_id
        })
    }


@router.post("/api/login")
def login(body: LoginBody, request: Request):
    email = body.email.strip().lower()

    user = users.find_one({"email": email})

    if not user or not user.get("password_hash"):
        raise HTTPException(401, "Invalid email or password.")

    if not check_password(
        body.password,
        user["password_salt"],
        user["password_hash"]
    ):
        raise HTTPException(401, "Invalid email or password.")

    users.update_one(
        {"_id": user["_id"]},
        {"$set": {"last_login": datetime.now(timezone.utc)}}
    )

    request.session.clear()
    request.session["user_id"] = str(user["_id"])

    return {
        "success": True,
        "user": public_user(user)
    }


@router.get("/api/me")
def me(request: Request):
    user = get_current_user(request)

    if not user:
        return {"authenticated": False}

    return {
        "authenticated": True,
        "user": public_user(user)
    }


@router.get("/auth/login")
async def google_login(request: Request):
    if not GOOGLE_CLIENT_ID or not GOOGLE_CLIENT_SECRET:
        raise HTTPException(
            503,
            "Google login is not configured."
        )

    redirect_uri = GOOGLE_REDIRECT_URI

    return await oauth.google.authorize_redirect(
        request,
        redirect_uri
    )


@router.get("/auth/callback")
async def google_callback(request: Request):
    try:
        token = await oauth.google.authorize_access_token(request)

        google_user = token.get("userinfo")

        if not google_user:
            google_user = await oauth.google.userinfo(token=token)

        google_sub = google_user.get("sub")
        email = google_user.get("email", "").lower()
        name = google_user.get("name", "User")
        picture = google_user.get("picture", "")

        if not google_sub or not email:
            raise HTTPException(
                400,
                "Google did not provide the required account details."
            )

        user = users.find_one({
            "$or": [
                {"google_sub": google_sub},
                {"email": email}
            ]
        })

        now = datetime.now(timezone.utc)

        if user:
            users.update_one(
                {"_id": user["_id"]},
                {
                    "$set": {
                        "google_sub": google_sub,
                        "name": name,
                        "picture": picture,
                        "last_login": now
                    }
                }
            )
            user_id = user["_id"]

        else:
            result = users.insert_one({
                "google_sub": google_sub,
                "name": name,
                "email": email,
                "picture": picture,
                "created_at": now,
                "last_login": now
            })
            user_id = result.inserted_id

        request.session.clear()
        request.session["user_id"] = str(user_id)

        return RedirectResponse(
            url=f"{FRONTEND_URL}/?login=success"
        )

    except HTTPException:
        raise
    except Exception:
        return RedirectResponse(
            url=f"{FRONTEND_URL}/?login=failed"
        )


@router.get("/auth/logout")
def logout(request: Request):
    request.session.clear()

    return RedirectResponse(
        url=f"{FRONTEND_URL}/"
    )
