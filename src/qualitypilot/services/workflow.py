"""Human-in-the-loop corrective-action workflow."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WorkflowDecision:
    create_ticket: bool
    priority: str
    title: str
    recommended_action: str
    status: str


def decide_workflow(component_name: str, is_defective: bool, severity: str) -> WorkflowDecision:
    """Convert inspection findings into a proposed ticket, never an automatic machine action."""
    if not is_defective:
        return WorkflowDecision(
            create_ticket=False,
            priority="none",
            title=f"Inspection passed: {component_name}",
            recommended_action="No corrective action proposed.",
            status="not_required",
        )

    priority_by_severity = {"low": "low", "medium": "medium", "high": "high"}
    action_by_severity = {
        "low": "Hold for a visual re-check under controlled lighting.",
        "medium": "Quarantine the component and request a quality-technician review.",
        "high": "Stop release of the affected batch and escalate to the quality engineer.",
    }
    normalized_severity = severity if severity in priority_by_severity else "medium"
    return WorkflowDecision(
        create_ticket=True,
        priority=priority_by_severity[normalized_severity],
        title=f"Quality review required: {component_name}",
        recommended_action=action_by_severity[normalized_severity],
        status="pending_approval",
    )
