import hmac
import logging
from functools import lru_cache

from fastapi import Depends, FastAPI, Header, HTTPException

from sepsis_app.config import get_settings
from sepsis_app.pipeline import NotConfigured, SepsisAssistant
from sepsis_app.schemas import Answer, AskRequest, PartialSOFA, Patient
from sepsis_app.sofa import partial_sofa

log = logging.getLogger("sepsis_app")
app = FastAPI(title="Sepsis-Sentinel", description="Educational demo. Not for clinical use.", version="3.0.0")


@lru_cache
def get_assistant() -> SepsisAssistant:
    return SepsisAssistant.from_settings()


def require_key(x_api_key: str = Header(default="")):
    expected = get_settings().api_key
    if not expected:
        raise HTTPException(503, "Server has no API_KEY configured")
    if not hmac.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "Invalid or missing X-API-Key")


def _run(fn, *args):
    try:
        return fn(get_assistant(), *args)
    except NotConfigured as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        log.exception("request failed")
        raise HTTPException(502, "The AI request failed. See server logs.") from exc


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/sofa", response_model=PartialSOFA)
def sofa(patient: Patient):
    return partial_sofa(patient)


@app.post("/analyze", response_model=Answer, dependencies=[Depends(require_key)])
def analyze(patient: Patient):
    return _run(SepsisAssistant.analyze, patient)


@app.post("/ask", response_model=Answer, dependencies=[Depends(require_key)])
def ask(request: AskRequest):
    return _run(SepsisAssistant.ask, request)
