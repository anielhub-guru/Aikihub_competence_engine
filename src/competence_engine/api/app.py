"""FastAPI application providing the REST surface for Competence Engine."""

from typing import Any

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from competence_engine import __version__
from competence_engine.engine import CompetenceEngine
from competence_engine.packs import get_demonstration_pack, get_drill_pack
from competence_engine.providers.config import ProviderSettings
from competence_engine.providers.errors import ProviderError
from competence_engine.providers.factory import create_provider
from competence_engine.schemas.evaluation import CompletedEvaluation
from competence_engine.schemas.framework import CompetencyPack
from competence_engine.schemas.interview import InterviewSession
from competence_engine.schemas.responses import TurnFeedback
from competence_engine.storage.sqlite import SQLiteSessionStore

app = FastAPI(
    title="Aikihub Competence Engine API",
    description="Adaptive, evidence-grounded conversational competency evaluation engine.",
    version=__version__,
)

# Initialize one environment-selected provider for the process.
default_store = SQLiteSessionStore("competence_engine.db")
provider_settings = ProviderSettings.from_env()
default_provider = create_provider(provider_settings)
engine = CompetenceEngine(provider=default_provider, store=default_store)

# Register demonstration pack on startup
engine.register_pack(get_demonstration_pack())
engine.register_pack(get_drill_pack())


class StartInterviewRequest(BaseModel):
    framework_id: str = Field(..., description="Framework ID")
    participant_id: str = Field("anonymous", description="Participant ID")
    context: str = Field("", description="What the participant said about themselves and their goal")
    questions: list[str] = Field(
        default_factory=list,
        description="Retake: ask exactly these questions, in order, instead of writing new ones",
    )


class SubmitResponseRequest(BaseModel):
    text: str = Field(..., description="Participant text response")


def _provider_http_error(e: ProviderError) -> HTTPException:
    provider_status = {
        "rate_limited": status.HTTP_503_SERVICE_UNAVAILABLE,
        "timeout": status.HTTP_504_GATEWAY_TIMEOUT,
        "unavailable": status.HTTP_503_SERVICE_UNAVAILABLE,
    }.get(e.code, status.HTTP_502_BAD_GATEWAY)
    return HTTPException(
        status_code=provider_status,
        detail={"error": f"PROVIDER_{e.code.upper()}", "message": str(e)},
    )


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/api/v1/frameworks/validate", tags=["Frameworks"])
def validate_framework(pack_data: dict[str, Any]) -> dict[str, Any]:
    try:
        pack = CompetencyPack.model_validate(pack_data)
        indicator_count = sum(len(dim.indicators) for dim in pack.dimensions)
        return {
            "valid": True,
            "pack_id": pack.id,
            "dimension_count": len(pack.dimensions),
            "indicator_count": indicator_count,
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "INVALID_COMPETENCY_PACK", "message": str(e)},
        ) from e


@app.post("/api/v1/interviews", status_code=status.HTTP_201_CREATED, tags=["Interviews"])
async def start_interview(req: StartInterviewRequest) -> InterviewSession:
    try:
        return await engine.start_interview(
            framework_id=req.framework_id,
            participant_id=req.participant_id,
            context=req.context,
            questions=req.questions,
        )
    except KeyError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "FRAMEWORK_NOT_FOUND", "message": str(e)},
        ) from e
    except ProviderError as e:
        raise _provider_http_error(e) from e


@app.get("/api/v1/interviews/{session_id}", tags=["Interviews"])
def get_interview(session_id: str) -> InterviewSession:
    session = engine.store.get_session(session_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "SESSION_NOT_FOUND", "message": f"Session '{session_id}' not found."},
        )
    return session


@app.post("/api/v1/interviews/{session_id}/responses", tags=["Interviews"])
async def submit_response(session_id: str, req: SubmitResponseRequest) -> TurnFeedback:
    try:
        return await engine.submit_response(session_id, req.text)
    except KeyError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "SESSION_NOT_FOUND", "message": str(e)},
        ) from e
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "SESSION_CLOSED", "message": str(e)},
        ) from e
    except ProviderError as e:
        raise _provider_http_error(e) from e


@app.post("/api/v1/interviews/{session_id}/complete", tags=["Interviews"])
def complete_interview(session_id: str) -> InterviewSession:
    try:
        return engine.complete_interview(session_id)
    except KeyError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "SESSION_NOT_FOUND", "message": str(e)},
        ) from e


@app.get("/api/v1/interviews/{session_id}/evaluation", tags=["Evaluations"])
async def get_evaluation(session_id: str) -> CompletedEvaluation:
    try:
        return await engine.compute_evaluation_async(session_id)
    except KeyError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "SESSION_NOT_FOUND", "message": str(e)},
        ) from e
