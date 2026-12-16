"""HTTP API. Run: uvicorn rag.api:create_app --factory --port 8000"""
import hmac
import os

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from .config import Settings, load_env_file
from .schemas import ServiceResponse
from .service import MAX_QUERY_CHARS, GroundedQAService


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)


def create_app(service: GroundedQAService | None = None, api_key: str | None = None) -> FastAPI:
    if service is None:
        load_env_file()
        service = GroundedQAService(Settings())
    key = api_key if api_key is not None else os.getenv("SERVICE_API_KEY", "")
    if not key:  # Never expose the service without access control.
        raise RuntimeError("Set SERVICE_API_KEY (a password you choose for callers of this API)")
    header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def authorise(supplied: str | None = Depends(header)) -> None:
        if not supplied or not hmac.compare_digest(supplied.encode(), key.encode()):
            raise HTTPException(401, "Missing or invalid X-API-Key")

    app = FastAPI(title="Grounded Clinical/Policy QA", version="1.0.0")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "chunks": len(service.store.chunks)}

    # A plain "def" runs in a thread pool, so slow model calls do not block other requests.
    @app.post("/ask", response_model=ServiceResponse, dependencies=[Depends(authorise)])
    def ask(request: AskRequest, response: Response):
        result = service.ask(request.query)
        if result.status == "error":  # model unavailable or unusable output
            response.status_code = 502 if request.query.strip() else 422
        return result

    return app
