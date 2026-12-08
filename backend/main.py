
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="ISL Live Translator",
    description=(
        "Real-time Indian Sign Language "
        "Recognition and Translation System"
    ),
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "project": "ISL Live Translator",
        "status": "running",
        "version": "1.0.0"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": False,
        "translation_mode": [
            "individual",
            "continuous"
        ],
        "output_language": "English"
    }
