from pathlib import Path

from qualitypilot.services.knowledge import QualityKnowledgeBase


def test_retrieves_relevant_quality_manual(tmp_path: Path):
    (tmp_path / "scratch.md").write_text(
        "# Surface scratches\nInspect suspected scratches under controlled lighting and hold questionable parts.",
        encoding="utf-8",
    )
    (tmp_path / "crack.md").write_text(
        "# Cracks\nSegregate any suspected crack and escalate to an authorised quality engineer.",
        encoding="utf-8",
    )
    kb = QualityKnowledgeBase(tmp_path)
    hits = kb.retrieve("How should we inspect a scratch?", top_k=2)
    assert hits
    assert hits[0].title == "Surface scratches"


def test_empty_manual_returns_no_matches(tmp_path: Path):
    kb = QualityKnowledgeBase(tmp_path)
    result = kb.answer("surface defect")
    assert result["sources"] == []
    assert result["mode"] == "retrieval_only"
