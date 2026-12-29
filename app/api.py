"""Local FastAPI backend for MyOwnAI.

The server is intended to bind to 127.0.0.1 only. It serves the static web UI
and exposes a tiny JSON API for model status and text generation.
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import PROJECT_ROOT
from src.generate import generate_text, load_for_inference

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "artifacts" / "model.pt"
MODEL_DESCRIPTION = (
    "Experimental decoder-only Transformer trained from scratch on a local corpus. "
    "It is not ChatGPT and has no external knowledge or safety tuning."
)


def default_checkpoint() -> Optional[str]:
    """Use MYOWNAI_CHECKPOINT if set, otherwise artifacts/model.pt when it exists."""
    env_path = os.environ.get("MYOWNAI_CHECKPOINT")
    if env_path:
        return env_path
    return str(DEFAULT_CHECKPOINT) if DEFAULT_CHECKPOINT.exists() else None


class GenerateRequest(BaseModel):
    prompt: str = Field(default="", max_length=2000)
    max_new_tokens: int = Field(default=128, ge=1, le=512)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k: Optional[int] = Field(default=40, ge=0, le=1000)
    seed: Optional[int] = Field(default=None, ge=0, le=2**31 - 1)


class GenerateResponse(BaseModel):
    text: str
    full_text: str
    prompt: str
    generated_tokens: int
    device: str
    model: str = MODEL_DESCRIPTION


class ModelStatus(BaseModel):
    loaded: bool
    checkpoint: Optional[str] = None
    step: Optional[int] = None
    device: Optional[str] = None
    parameters_total: Optional[int] = None
    vocab_size: Optional[int] = None
    block_size: Optional[int] = None
    config: Optional[dict] = None
    description: str = MODEL_DESCRIPTION
    error: Optional[str] = None


class ModelService:
    """Owns the loaded model and serializes inference calls."""

    def __init__(self, checkpoint_path: Optional[str] = None, device: str = "auto"):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.model = None
        self.tokenizer = None
        self.payload: Optional[dict] = None
        self.load_error: Optional[str] = None
        self.lock = threading.Lock()

    def load(self) -> None:
        self.load_error = None
        if not self.checkpoint_path:
            self.load_error = (
                "No checkpoint configured. Start the app with --checkpoint PATH "
                "or set MYOWNAI_CHECKPOINT."
            )
            return
        try:
            model, tokenizer, payload, torch_device = load_for_inference(
                self.checkpoint_path, self.device
            )
        except Exception as exc:  # surfaced through /api/model/status
            self.load_error = str(exc)
            return
        self.model = model
        self.tokenizer = tokenizer
        self.payload = payload
        self.device = str(torch_device)

    @property
    def loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def status(self) -> dict:
        if not self.loaded:
            return {
                "loaded": False,
                "checkpoint": self.checkpoint_path,
                "error": self.load_error,
            }
        assert self.payload is not None
        config = self.model.config.to_dict()
        return {
            "loaded": True,
            "checkpoint": self.checkpoint_path,
            "step": self.payload.get("step"),
            "device": self.device,
            "parameters_total": sum(p.numel() for p in self.model.parameters()),
            "vocab_size": config["vocab_size"],
            "block_size": config["block_size"],
            "config": config,
            "error": None,
        }

    def generate(self, request: GenerateRequest) -> dict:
        if not self.loaded:
            raise RuntimeError(self.load_error or "Model is not loaded")
        with self.lock, torch.no_grad():
            return generate_text(
                self.model,
                self.tokenizer,
                request.prompt,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=None if request.top_k in (None, 0) else request.top_k,
                seed=request.seed,
                device=self.device,
            )


def create_app(
    service: Optional[ModelService] = None,
    autoload: bool = True,
    static_dir: Path = STATIC_DIR,
) -> FastAPI:
    service = service or ModelService(
        checkpoint_path=default_checkpoint(),
        device=os.environ.get("MYOWNAI_DEVICE", "auto"),
    )
    started_at = time.time()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if autoload:
            service.load()
        yield

    app = FastAPI(title="MyOwnAI", version="1.0.0", lifespan=lifespan)
    app.state.service = service
    app.state.started_at = started_at

    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        index_path = static_dir / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=500, detail="Web UI files are missing")
        return FileResponse(index_path)

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "uptime_seconds": round(time.time() - started_at, 1),
            "model_loaded": service.loaded,
        }

    @app.get("/api/model/status", response_model=ModelStatus)
    def model_status():
        return service.status()

    @app.post("/api/generate", response_model=GenerateResponse)
    def generate(request: GenerateRequest):
        if not service.loaded:
            raise HTTPException(
                status_code=503,
                detail=service.load_error
                or "No model checkpoint is loaded. Train a model first.",
            )
        try:
            result = service.generate(request)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return GenerateResponse(**result)

    return app


app = create_app()


def main() -> None:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run the MyOwnAI web app.")
    parser.add_argument("--checkpoint", default=default_checkpoint())
    parser.add_argument("--device", default=os.environ.get("MYOWNAI_DEVICE", "auto"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print("Warning: binding to a non-local address exposes the app to your network.")

    application = create_app(ModelService(args.checkpoint, args.device))
    uvicorn.run(application, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
