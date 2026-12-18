"""Inspection report rendering with traceable retrieved references."""

from __future__ import annotations

from qualitypilot.services.knowledge import QualityKnowledgeBase
from qualitypilot.services.vision import InspectionResult


ACTION_BY_SEVERITY = {
    "none": "No corrective action required by this prototype; continue normal sampling.",
    "low": "Hold the component for a visual re-check under controlled lighting.",
    "medium": "Quarantine the component and request a quality-technician review.",
    "high": "Stop release of the affected batch and escalate to the quality engineer.",
}


def build_inspection_report(
    component_name: str,
    result: InspectionResult,
    knowledge_base: QualityKnowledgeBase,
    inspection_id: int | None = None,
) -> str:
    query = f"{component_name} {result.severity} surface defect scratch crack contamination inspection"
    matches = knowledge_base.retrieve(query, top_k=2) if result.is_defective else []
    action = ACTION_BY_SEVERITY[result.severity]
    lines = [
        f"# QualityPilot AI Inspection Report",
        "",
        f"- **Inspection ID:** {inspection_id if inspection_id is not None else 'Pending save'}",
        f"- **Component:** {component_name}",
        f"- **Result:** {'REVIEW REQUIRED' if result.is_defective else 'NO SIGNIFICANT DEVIATION'}",
        f"- **Anomaly score:** {result.anomaly_score:.3f}% of image pixels",
        f"- **Severity:** {result.severity.upper()}",
        "",
        "## Findings",
        result.summary,
        "",
        f"Detected regions: {len(result.regions)}",
    ]
    for index, region in enumerate(result.regions, start=1):
        lines.append(
            f"- Region {index}: x={region.x}, y={region.y}, "
            f"width={region.width}, height={region.height}, "
            f"area={region.area_pixels}px, confidence={region.confidence:.2f}"
        )
    lines.extend(["", "## Suggested next step", action, ""])
    if matches:
        lines.extend(["## Retrieved quality-manual references"])
        for item in matches:
            lines.append(f"- **{item.title}** (`{item.source}`, relevance {item.score:.3f}): {item.excerpt[:240]}")
        lines.append("")
    lines.extend(
        [
            "## Limitations and review",
            "This report comes from a reference-difference computer-vision baseline. It is sensitive "
            "to camera position, lighting, focus, and component alignment. The score is an image-area "
            "deviation metric, not a calibrated probability of product failure. A trained and validated "
            "inspection model plus human sign-off is required before operational use.",
        ]
    )
    return "\n".join(lines)
