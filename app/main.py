from __future__ import annotations

from pathlib import Path
import os

import httpx

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.cases import CASES, INSTITUTIONS, get_case, list_cases
from app.mpc.confidential_credit_export import SYSTEM_PROMPTS
from app.live_pipeline import review_case, NativeUnavailable
from app.policy import PolicyError, authorize_review, refuse_interrogation_message
from app.schemas import ReviewRequest

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Umbraind",
    description="Confidential multi-party credit decision & logic engine",
    version="0.2.0",
)


@app.get("/api/health")
def health() -> dict:
    from app.gemma.config import HF_MODEL_ID

    native_url = os.environ.get("UMBRA_NATIVE_URL")
    native_status = {"reachable": False, "status": "not_configured"}
    if native_url:
        try:
            response = httpx.get(native_url.rstrip("/") + "/health", timeout=2, trust_env=False)
            response.raise_for_status()
            native_status = {"reachable": True, **response.json()}
        except (httpx.HTTPError, ValueError):
            native_status = {"reachable": False, "status": "unavailable"}

    return {
        "ok": True,
        "service": "umbraind",
        "theme": "BFSI: Intelligent Risk, Fraud & Financial Experiences",
        "joint_model": HF_MODEL_ID,
        "confidential_credit_architecture": "secret-target-p0/secret-sysprompt-all3/secret-ref-all3/p0-only-reveal",
        "stack": "fastapi",
        "runtime_mode": "live_frozen270m_native_mpc_integer_yen",
        "native_worker_configured": bool(native_url),
        "native_worker": native_status,
    }


@app.get("/api/cases")
def cases() -> dict:
    return {"theme": "BFSI: Intelligent Risk, Fraud & Financial Experiences", "cases": list_cases()}


@app.get("/api/cases/{case_id}")
def case_detail(case_id: str) -> dict:
    try:
        case = get_case(case_id)
    except KeyError as exc:
        raise HTTPException(404, "unknown case") from exc
    return {
        "id": case.id,
        "title": case.title,
        "summary": case.summary,
        "query": case.query.model_dump(),
        "credit_target_owner": "harbor",
        "institutions": INSTITUTIONS,
        "files": [
            {
                "institution_id": item.institution_id,
                "name": INSTITUTIONS[item.institution_id]["name"],
                "role": INSTITUTIONS[item.institution_id]["role"],
                "title": item.title,
                "document": item.body,
                "structured_reference": item.fallback.model_dump(),
                "system_prompt": SYSTEM_PROMPTS.get(item.institution_id, ""),
                "inputs_credit_target": item.institution_id == "harbor",
                "inputs_reference_data": True,
                "inputs_system_prompt": True,
                "receives_reveal": item.institution_id == "harbor",
            }
            for item in case.files
        ],
    }


@app.post("/api/review")
def review(request: ReviewRequest) -> dict:
    if request.case_id not in CASES:
        raise HTTPException(404, "unknown case")
    try:
        policy = authorize_review(request)
    except PolicyError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    try:
        payload = review_case(request.case_id, inspector=request.inspector)
    except NativeUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    payload["policy"] = policy
    return payload


@app.post("/api/ask")
@app.post("/api/interrogate")
def refuse_interrogation() -> dict:
    raise HTTPException(403, refuse_interrogation_message())


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
