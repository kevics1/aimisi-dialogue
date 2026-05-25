from __future__ import annotations

from dotenv import load_dotenv
from fastapi import FastAPI

from src.api.routes.dialogue import router as dialogue_router

load_dotenv()


def create_app() -> FastAPI:
    app = FastAPI(title="AIMISI Dialogue API", version="0.1.0")
    app.include_router(dialogue_router)
    return app


app = create_app()

