
import os
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from starlette.middleware.sessions import SessionMiddleware


# =======================================
# ENVIRONMENT CONFIGURATION
# =======================================

ROOT_DIR = Path(__file__).resolve().parent.parent

load_dotenv(ROOT_DIR / ".env")

SESSION_SECRET = os.getenv("SESSION_SECRET")

if not SESSION_SECRET:
    raise RuntimeError(
        "SESSION_SECRET is missing from the project-root .env file"
    )


# =======================================
# AUTHENTICATION ROUTER
# =======================================

from backend.auth import router as auth_router


# =======================================
# PATHS AND CONFIGURATION
# =======================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

CHECKPOINT_PATH = MODEL_DIR / "best_attention_gru.pth"
PREPROCESS_PATH = MODEL_DIR / "preprocessing.npz"
LABELS_PATH = MODEL_DIR / "class_labels.json"

DEVICE = torch.device("cpu")


# =======================================
# ATTENTION-GRU ARCHITECTURE
# Must match the training architecture
# =======================================

class AttentionGRU(nn.Module):

    def __init__(
        self,
        input_size=227,
        hidden_size=64,
        num_classes=28
    ):
        super().__init__()

        self.input_dropout = nn.Dropout(0.2)

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )

        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(0.2),
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        x = self.input_dropout(x)

        output, _ = self.gru(x)

        scores = self.attention(output)

        weights = torch.softmax(scores, dim=1)

        context = torch.sum(
            output * weights,
            dim=1
        )

        return self.classifier(context)


# =======================================
# LOAD MODEL AND PREPROCESSING
# =======================================

for path in [
    CHECKPOINT_PATH,
    PREPROCESS_PATH,
    LABELS_PATH
]:

    if not path.exists():
        raise FileNotFoundError(
            f"Missing file: {path}"
        )


checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)


model = AttentionGRU(
    input_size=checkpoint["input_size"],
    hidden_size=checkpoint["hidden_size"],
    num_classes=checkpoint["num_classes"]
).to(DEVICE)


model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


preprocessing = np.load(PREPROCESS_PATH)


with open(LABELS_PATH, "r", encoding="utf-8") as f:
    labels = json.load(f)


# =======================================
# FASTAPI APPLICATION
# =======================================

app = FastAPI(
    title="ISL Live Translator API",
    description="Indian Sign Language Recognition and Translation",
    version="1.0"
)


# =======================================
# SESSION MIDDLEWARE
# =======================================

app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET,
    same_site="lax",
    https_only=False  # Local development only
)


# =======================================
# CORS CONFIGURATION
# =======================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# =======================================
# REGISTER AUTHENTICATION ROUTER
# =======================================

app.include_router(auth_router)


# =======================================
# PREDICTION REQUEST
# =======================================

class PredictionRequest(BaseModel):

    frames: list[list[float]]


# =======================================
# PREPROCESSING
#
# Raw input: (32, 225)
# Model input: (1, 32, 227)
# =======================================

def preprocess_frames(frames):

    raw = np.asarray(
        frames,
        dtype=np.float32
    )

    if raw.shape != (32, 225):

        raise ValueError(
            f"Expected (32, 225), received {raw.shape}"
        )

    if not np.isfinite(raw).all():

        raise ValueError(
            "Input contains NaN or infinity"
        )


    # Split landmarks

    pose = raw[:, 0:99].copy()

    left = raw[:, 99:162].copy()

    right = raw[:, 162:225].copy()


    # Detect hand visibility

    left_visible = np.any(
        np.abs(left) > 1e-8,
        axis=1
    )

    right_visible = np.any(
        np.abs(right) > 1e-8,
        axis=1
    )


    # Load normalization values

    pose_mean = preprocessing["pose_mean"]

    pose_std = np.maximum(
        preprocessing["pose_std"],
        1e-6
    )

    left_mean = preprocessing["left_mean"]

    left_std = np.maximum(
        preprocessing["left_std"],
        1e-6
    )

    right_mean = preprocessing["right_mean"]

    right_std = np.maximum(
        preprocessing["right_std"],
        1e-6
    )


    # Normalize pose

    pose = (
        pose - pose_mean
    ) / pose_std


    # Normalize visible hands

    left_normalized = np.zeros_like(left)

    right_normalized = np.zeros_like(right)


    left_normalized[left_visible] = (
        left[left_visible] - left_mean
    ) / left_std


    right_normalized[right_visible] = (
        right[right_visible] - right_mean
    ) / right_std


    # Keep invisible hands as zero

    left_normalized[~left_visible] = 0

    right_normalized[~right_visible] = 0


    # Visibility flags

    left_flag = left_visible.astype(
        np.float32
    )[:, None]

    right_flag = right_visible.astype(
        np.float32
    )[:, None]


    # Combine all features

    features = np.concatenate(
        [
            pose,
            left_normalized,
            right_normalized,
            left_flag,
            right_flag
        ],
        axis=1
    )


    # Convert to PyTorch tensor

    return torch.tensor(
        features,
        dtype=torch.float32
    ).unsqueeze(0)


# =======================================
# HEALTH CHECK
# =======================================

@app.get("/health")
def health():

    return {
        "status": "running",
        "model": "Attention-GRU",
        "classes": len(labels),
        "device": str(DEVICE)
    }


# =======================================
# SIGN PREDICTION
# =======================================

@app.post("/predict")
def predict(
    request: PredictionRequest,
    http_request: Request
):
    # Require an authenticated session.
    if not http_request.session.get("user_id"):
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Please log in to use sign recognition."
        )

    try:

        features = preprocess_frames(
            request.frames
        )

        with torch.inference_mode():

            logits = model(features)

            probabilities = torch.softmax(
                logits,
                dim=1
            )[0]

            top_values, top_indices = torch.topk(
                probabilities,
                k=5
            )


        results = []

        for score, index in zip(
            top_values.tolist(),
            top_indices.tolist()
        ):

            results.append({

                "label": labels[index],

                "class_id": index,

                "confidence": round(
                    score,
                    4
                )

            })


        return {

            "prediction": results[0]["label"],

            "confidence": results[0]["confidence"],

            "top_5": results

        }


    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


# =======================================
# ROOT ENDPOINT
# =======================================

@app.get("/")
def root():

    return {
        "message": "ISL Live Translator API is running",
        "documentation": "/docs",
        "health": "/health"
    }
