
import os
from pathlib import Path

from dotenv import load_dotenv
from pymongo import MongoClient, DESCENDING

# Load .env from the project root
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

MONGODB_URI = os.getenv("MONGODB_URI")
# print("URI found:", bool(uri))
MONGODB_DB = os.getenv("MONGODB_DB", "isl_translator")

if not MONGODB_URI:
    raise RuntimeError("MONGODB_URI is missing from the project .env file")

client = MongoClient(
    MONGODB_URI,
    serverSelectionTimeoutMS=8000
)

db = client[MONGODB_DB]

users = db["users"]
conversations = db["conversations"]
messages = db["messages"]
contacts = db["contacts"]

# Authentication indexes
users.create_index("email", unique=True)
users.create_index("google_sub", unique=True, sparse=True)

# Existing project indexes
conversations.create_index([
    ("user_id", 1),
    ("updated_at", DESCENDING)
])

messages.create_index([
    ("conversation_id", 1),
    ("created_at", 1)
])
