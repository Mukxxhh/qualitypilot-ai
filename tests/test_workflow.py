from qualitypilot.services.workflow import decide_workflow


def test_passed_inspection_does_not_create_ticket():
    decision = decide_workflow("Bracket", False, "none")
    assert decision.create_ticket is False
    assert decision.status == "not_required"


def test_defect_creates_human_approval_ticket():
    decision = decide_workflow("Bracket", True, "high")
    assert decision.create_ticket is True
    assert decision.priority == "high"
    assert decision.status == "pending_approval"
    assert "release" in decision.recommended_action.lower()
