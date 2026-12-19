import json
import logging
from contextlib import asynccontextmanager
from os import getenv
from time import perf_counter
from uuid import uuid4

import mlflow
import mlflow.sklearn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from mlflow import MlflowClient
from pydantic import BaseModel, StrictStr

from release_pipeline import ACTIVE_ALIAS, MODEL_NAME
from train import validate_text


class PredictionRequest(BaseModel):
    text: StrictStr


class PredictionResponse(BaseModel):
    category: str
    model_version: str
    request_id: str


class VersionResponse(BaseModel):
    model_version: str
    registry_version: str
    run_id: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    client = MlflowClient()
    registered = client.get_model_version_by_alias(MODEL_NAME, ACTIVE_ALIAS)
    run = client.get_run(registered.run_id)
    app.state.model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{registered.version}")
    app.state.version = VersionResponse(
        model_version=run.data.tags["model_version"],
        registry_version=str(registered.version),
        run_id=registered.run_id,
    )
    yield


app = FastAPI(title="Классификатор обращений", lifespan=lifespan)
request_log = logging.getLogger("uvicorn.error")


@app.middleware("http")
async def log_request(request: Request, call_next):
    started = perf_counter()
    request.state.request_id = uuid4().hex
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request.state.request_id
        return response
    finally:
        version = request.app.state.version
        request_log.info(json.dumps({
            "event": "request",
            "request_id": request.state.request_id,
            "route": getattr(request.scope.get("route"), "path", None),
            "status_code": status_code,
            "duration_ms": round((perf_counter() - started) * 1000, 3),
            "model_version": version.model_version,
            "registry_version": version.registry_version,
            "input_chars": getattr(request.state, "input_chars", None),
            "inference_ms": getattr(request.state, "inference_ms", None),
            "category": getattr(request.state, "category", None),
        }, ensure_ascii=False))


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, _error: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": "Передайте текст в поле text"})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def version(request: Request) -> VersionResponse:
    return request.app.state.version


@app.post("/predict")
def predict(body: PredictionRequest, request: Request) -> PredictionResponse:
    text = body.text.strip()
    request.state.input_chars = len(text)
    error = validate_text(body.text)
    if error:
        raise HTTPException(status_code=422, detail=error)

    started = perf_counter()
    category = str(request.app.state.model.predict([text])[0])
    request.state.inference_ms = round((perf_counter() - started) * 1000, 3)
    request.state.category = category
    return PredictionResponse(
        category=category,
        model_version=request.app.state.version.model_version,
        request_id=request.state.request_id,
    )
