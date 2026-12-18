import numpy as np

from qualitypilot.demo_data import make_component
from qualitypilot.services.vision import ReferenceDifferenceDetector


def test_identical_component_passes():
    image = make_component(defective=False)
    result = ReferenceDifferenceDetector().analyze(image, image.copy())
    assert result.is_defective is False
    assert result.severity == "none"
    assert result.anomaly_score == 0.0


def test_synthetic_surface_damage_is_flagged():
    reference = make_component(defective=False)
    candidate = make_component(defective=True)
    result = ReferenceDifferenceDetector().analyze(reference, candidate)
    assert result.is_defective is True
    assert result.severity in {"low", "medium", "high"}
    assert result.anomaly_score > 0
    assert len(result.regions) >= 1
    assert all(region.width > 0 and region.height > 0 for region in result.regions)


def test_invalid_image_array_is_rejected():
    try:
        ReferenceDifferenceDetector().analyze(np.array([]), np.array([]))
    except ValueError as exc:
        assert "read image" in str(exc).lower()
    else:
        raise AssertionError("Expected invalid image to be rejected")
