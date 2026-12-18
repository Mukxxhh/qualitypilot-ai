"""QualityPilot AI REST API."""

from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import cv2
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select
from sqlalchemy.orm import Session

from qualitypilot.config import DEFAULT_REFERENCE_IMAGE, MAX_UPLOAD_MB, UPLOAD_DIR
from qualitypilot.database import get_db, initialize_database
from qualitypilot.db_models import InspectionRecord, QualityTicket, utc_now
from qualitypilot.schemas import (
    InspectionOut,
    InspectionResponse,
    ManualAnswer,
    ManualQuestion,
    MessageOut,
    TicketOut,
)
from qualitypilot.services.knowledge import QualityKnowledgeBase
from qualitypilot.services.reporting import build_inspection_report
from qualitypilot.services.vision import ReferenceDifferenceDetector
from qualitypilot.services.workflow import decide_workflow

@asynccontextmanager
async def lifespan(application: FastAPI):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    initialize_database()
    yield


app = FastAPI(
    title="QualityPilot AI",
    description=(
        "AI-assisted industrial visual inspection, quality-manual retrieval, "
        "and human-approved corrective-action workflow automation."
    ),
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_detector():
    """Use a trained normal-only model when configured; otherwise use the CV baseline."""
    checkpoint = os.getenv("AUTOENCODER_CHECKPOINT", "").strip()
    if checkpoint:
        try:
            from qualitypilot.services.autoencoder_vision import AutoencoderAnomalyDetector

            return AutoencoderAnomalyDetector(checkpoint)
        except (ImportError, FileNotFoundError, KeyError, RuntimeError) as exc:
            raise RuntimeError(f"Configured autoencoder could not be loaded: {exc}") from exc
    return ReferenceDifferenceDetector()


@lru_cache(maxsize=1)
def get_knowledge_base() -> QualityKnowledgeBase:
    return QualityKnowledgeBase()


@app.get("/", tags=["system"])
def root() -> dict:
    return {"name": "QualityPilot AI", "docs": "/docs", "health": "/health"}


@app.get("/health", tags=["system"])
def health() -> dict:
    return {"status": "ok", "service": "qualitypilot-ai", "version": app.version}


async def _store_upload(upload: UploadFile, prefix: str) -> Path:
    allowed = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    suffix = Path(upload.filename or "image.png").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(status_code=415, detail="Upload a PNG, JPG, JPEG, BMP, or WEBP image.")
    data = await upload.read((MAX_UPLOAD_MB * 1024 * 1024) + 1)
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Image exceeds the {MAX_UPLOAD_MB} MB upload limit.")
    safe_name = f"{prefix}_{uuid.uuid4().hex}{suffix}"
    destination = UPLOAD_DIR / safe_name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return destination


@app.post("/api/v1/inspections", response_model=InspectionResponse, tags=["inspection"])
async def create_inspection(
    component_name: str = Form(..., min_length=2, max_length=120),
    image: UploadFile = File(...),
    reference_image: UploadFile | None = File(default=None),
    db: Session = Depends(get_db),
    detector: ReferenceDifferenceDetector = Depends(get_detector),
    knowledge_base: QualityKnowledgeBase = Depends(get_knowledge_base),
) -> InspectionResponse:
    """Inspect a component image, retrieve guidance, and propose a human-review ticket."""
    if not component_name.strip():
        raise HTTPException(status_code=422, detail="component_name must contain non-whitespace characters.")
    image_path = await _store_upload(image, "candidate")
    if reference_image is not None:
        ref_path = await _store_upload(reference_image, "reference")
    else:
        ref_path = DEFAULT_REFERENCE_IMAGE
        if not ref_path.exists():
            image_path.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail="Default reference image is missing.")

    try:
        result = detector.analyze(ref_path, image_path)
    except (ValueError, cv2.error) as exc:
        image_path.unlink(missing_ok=True)
        if reference_image is not None:
            ref_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"Image inspection failed: {exc}") from exc

    record = InspectionRecord(
        component_name=component_name.strip(),
        image_path=str(image_path),
        reference_image_path=str(ref_path),
        is_defective=result.is_defective,
        anomaly_score=result.anomaly_score,
        severity=result.severity,
        defect_regions=[region.__dict__ for region in result.regions],
        summary=result.summary,
    )
    db.add(record)
    db.flush()

    decision = decide_workflow(component_name, result.is_defective, result.severity)
    ticket = None
    if decision.create_ticket:
        ticket = QualityTicket(
            inspection_id=record.id,
            title=decision.title,
            priority=decision.priority,
            status=decision.status,
            recommended_action=decision.recommended_action,
        )
        db.add(ticket)
    db.commit()
    db.refresh(record)
    if ticket is not None:
        db.refresh(ticket)

    report = build_inspection_report(component_name, result, knowledge_base, record.id)
    return InspectionResponse(
        inspection=InspectionOut.model_validate(record),
        ticket=TicketOut.model_validate(ticket) if ticket else None,
        report_markdown=report,
    )


@app.get("/api/v1/inspections", response_model=list[InspectionOut], tags=["inspection"])
def list_inspections(
    limit: int = 50,
    db: Session = Depends(get_db),
) -> list[InspectionOut]:
    if not 1 <= limit <= 200:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 200")
    rows = db.scalars(select(InspectionRecord).order_by(InspectionRecord.created_at.desc()).limit(limit)).all()
    return [InspectionOut.model_validate(row) for row in rows]


@app.get("/api/v1/inspections/{inspection_id}", response_model=InspectionOut, tags=["inspection"])
def get_inspection(inspection_id: int, db: Session = Depends(get_db)) -> InspectionOut:
    row = db.get(InspectionRecord, inspection_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    return InspectionOut.model_validate(row)


@app.post(
    "/api/v1/tickets/{ticket_id}/approve",
    response_model=MessageOut,
    tags=["workflow"],
)
def approve_ticket(ticket_id: int, db: Session = Depends(get_db)) -> MessageOut:
    """Approve a proposed ticket. This prototype does not connect to factory controls."""
    ticket = db.get(QualityTicket, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found.")
    if ticket.status != "pending_approval":
        raise HTTPException(status_code=409, detail=f"Ticket cannot be approved from state '{ticket.status}'.")
    ticket.status = "approved_for_manual_review"
    ticket.approved_at = utc_now()
    db.commit()
    db.refresh(ticket)
    return MessageOut(
        message="Ticket approved for manual follow-up. No machine or production-line action was executed.",
        ticket=TicketOut.model_validate(ticket),
    )


@app.post("/api/v1/manual/ask", response_model=ManualAnswer, tags=["quality knowledge"])
def ask_manual(
    payload: ManualQuestion,
    knowledge_base: QualityKnowledgeBase = Depends(get_knowledge_base),
) -> ManualAnswer:
    result = knowledge_base.answer(payload.question, top_k=payload.top_k)
    return ManualAnswer(question=payload.question, **result)
