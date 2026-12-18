"""API response and request models."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DefectRegion(BaseModel):
    x: int
    y: int
    width: int
    height: int
    area_pixels: int
    confidence: float = Field(ge=0, le=1)


class InspectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    component_name: str
    is_defective: bool
    anomaly_score: float
    severity: str
    defect_regions: list[dict[str, Any]]
    summary: str
    image_path: str
    reference_image_path: str
    created_at: datetime


class TicketOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    inspection_id: int
    title: str
    priority: str
    status: str
    recommended_action: str
    created_at: datetime
    approved_at: datetime | None = None


class InspectionResponse(BaseModel):
    inspection: InspectionOut
    ticket: TicketOut | None = None
    report_markdown: str


class ManualQuestion(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=8)


class ManualAnswer(BaseModel):
    question: str
    answer: str
    sources: list[dict[str, Any]]
    mode: str


class MessageOut(BaseModel):
    message: str
    ticket: TicketOut
