from contextlib import asynccontextmanager
from os import getenv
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
    error = validate_text(body.text)
    if error:
        raise HTTPException(status_code=422, detail=error)

    category = request.app.state.model.predict([body.text.strip()])[0]
    return PredictionResponse(
        category=str(category),
        model_version=request.app.state.version.model_version,
        request_id=uuid4().hex,
    )
