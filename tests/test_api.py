from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import qualitypilot.api.main as api
import qualitypilot.database as database
from qualitypilot.database import Base, get_db


@pytest.fixture
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(api, "DEFAULT_REFERENCE_IMAGE", Path(__file__).parents[1] / "data/samples/reference_component.png")
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        session = TestingSessionLocal()
        try:
            yield session
        finally:
            session.close()

    api.app.dependency_overrides[get_db] = override_get_db
    with TestClient(api.app) as client:
        yield client
    api.app.dependency_overrides.clear()
    engine.dispose()


def test_inspection_creates_pending_review_ticket(api_client: TestClient):
    image_path = Path(__file__).parents[1] / "data/samples/defective_component.png"
    with image_path.open("rb") as image_file:
        response = api_client.post(
            "/api/v1/inspections",
            data={"component_name": "Test mounting plate"},
            files={"image": (image_path.name, image_file, "image/png")},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["inspection"]["is_defective"] is True
    assert payload["ticket"]["status"] == "pending_approval"
    assert "Inspection Report" in payload["report_markdown"]


def test_ticket_approval_is_a_separate_human_step(api_client: TestClient):
    image_path = Path(__file__).parents[1] / "data/samples/defective_component.png"
    with image_path.open("rb") as image_file:
        created = api_client.post(
            "/api/v1/inspections",
            data={"component_name": "Approval test component"},
            files={"image": (image_path.name, image_file, "image/png")},
        ).json()
    ticket_id = created["ticket"]["id"]
    approved = api_client.post(f"/api/v1/tickets/{ticket_id}/approve")
    assert approved.status_code == 200
    assert approved.json()["ticket"]["status"] == "approved_for_manual_review"
    duplicate = api_client.post(f"/api/v1/tickets/{ticket_id}/approve")
    assert duplicate.status_code == 409
