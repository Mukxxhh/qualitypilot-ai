"""Reference-based visual anomaly detection for controlled inspection stations.

This is an explainable baseline, not a production-certified defect classifier. It assumes
roughly aligned images captured with a fixed camera, similar lighting, and the same component
pose. A plant deployment should calibrate thresholds and validate against labelled data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class DefectRegion:
    x: int
    y: int
    width: int
    height: int
    area_pixels: int
    confidence: float


@dataclass(frozen=True)
class InspectionResult:
    is_defective: bool
    anomaly_score: float
    severity: str
    regions: list[DefectRegion]
    summary: str
    anomaly_mask: np.ndarray

    def to_dict(self) -> dict:
        return {
            "is_defective": self.is_defective,
            "anomaly_score": self.anomaly_score,
            "severity": self.severity,
            "regions": [asdict(region) for region in self.regions],
            "summary": self.summary,
        }


class ReferenceDifferenceDetector:
    """Detect visual deviations by comparing a test image with a golden reference."""

    def __init__(
        self,
        min_anomaly_percent: float = 0.08,
        min_region_area: int = 18,
        blur_kernel: int = 5,
    ) -> None:
        if min_anomaly_percent < 0 or min_region_area < 1:
            raise ValueError("Detection thresholds must be non-negative and region area positive.")
        self.min_anomaly_percent = min_anomaly_percent
        self.min_region_area = min_region_area
        self.blur_kernel = blur_kernel if blur_kernel % 2 else blur_kernel + 1

    @staticmethod
    def _read_image(source: str | Path | np.ndarray) -> np.ndarray:
        if isinstance(source, np.ndarray):
            image = source
        else:
            image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise ValueError(f"Could not read image: {source}")
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        return image

    def analyze(
        self, reference: str | Path | np.ndarray, candidate: str | Path | np.ndarray
    ) -> InspectionResult:
        reference_image = self._read_image(reference)
        candidate_image = self._read_image(candidate)

        # Resize only to keep the baseline usable with demo uploads. Real inspection systems
        # should register images using fixture/camera calibration rather than stretch geometry.
        height, width = reference_image.shape[:2]
        if candidate_image.shape[:2] != (height, width):
            candidate_image = cv2.resize(candidate_image, (width, height), interpolation=cv2.INTER_AREA)

        ref_gray = cv2.cvtColor(reference_image, cv2.COLOR_BGR2GRAY)
        test_gray = cv2.cvtColor(candidate_image, cv2.COLOR_BGR2GRAY)
        ref_gray = cv2.GaussianBlur(ref_gray, (self.blur_kernel, self.blur_kernel), 0)
        test_gray = cv2.GaussianBlur(test_gray, (self.blur_kernel, self.blur_kernel), 0)
        difference = cv2.absdiff(ref_gray, test_gray)

        # Otsu adapts to image contrast; a small floor prevents sensor noise becoming defects.
        otsu_threshold, mask = cv2.threshold(
            difference, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        threshold_floor = max(10, int(otsu_threshold))
        _, mask = cv2.threshold(difference, threshold_floor, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        total_area = height * width
        regions: list[DefectRegion] = []
        for contour in contours:
            area = int(cv2.contourArea(contour))
            if area < self.min_region_area:
                continue
            x, y, box_width, box_height = cv2.boundingRect(contour)
            confidence = float(min(0.99, max(0.05, np.mean(difference[y : y + box_height, x : x + box_width]) / 255)))
            regions.append(
                DefectRegion(
                    x=int(x),
                    y=int(y),
                    width=int(box_width),
                    height=int(box_height),
                    area_pixels=area,
                    confidence=round(confidence, 3),
                )
            )

        changed_pixels = int(np.count_nonzero(mask))
        anomaly_percent = (changed_pixels / total_area) * 100
        score = round(min(100.0, anomaly_percent), 3)
        is_defective = bool(regions) and anomaly_percent >= self.min_anomaly_percent
        if not is_defective:
            severity = "none"
            summary = "No significant visual deviation was detected against the reference image."
        elif anomaly_percent >= 3.0 or max(r.area_pixels for r in regions) >= total_area * 0.025:
            severity = "high"
            summary = f"Significant surface deviation detected in {len(regions)} region(s)."
        elif anomaly_percent >= 0.7:
            severity = "medium"
            summary = f"Potential surface defect detected in {len(regions)} region(s)."
        else:
            severity = "low"
            summary = f"Small visual deviation detected in {len(regions)} region(s); review recommended."

        return InspectionResult(
            is_defective=is_defective,
            anomaly_score=score,
            severity=severity,
            regions=sorted(regions, key=lambda item: item.area_pixels, reverse=True),
            summary=summary,
            anomaly_mask=mask,
        )
