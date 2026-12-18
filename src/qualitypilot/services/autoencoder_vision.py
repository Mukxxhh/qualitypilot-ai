"""Inference adapter for the optional trained PyTorch autoencoder."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from qualitypilot.models.autoencoder import ConvAutoencoder
from qualitypilot.services.vision import DefectRegion, InspectionResult


class AutoencoderAnomalyDetector:
    """Detect regions poorly reconstructed by a model trained on normal images only."""

    def __init__(self, checkpoint_path: str | Path, device: str | None = None) -> None:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Autoencoder checkpoint not found: {checkpoint_path}")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.image_size = int(checkpoint["image_size"])
        self.pixel_threshold = float(checkpoint["pixel_threshold"])
        self.model = ConvAutoencoder().to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def analyze(self, reference: str | Path | np.ndarray, candidate: str | Path | np.ndarray) -> InspectionResult:
        del reference  # A trained autoencoder models normal appearance from its training set.
        if isinstance(candidate, np.ndarray):
            image = candidate
        else:
            image = cv2.imread(str(candidate), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise ValueError(f"Could not read image: {candidate}")
        original_height, original_width = image.shape[:2]
        resized = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            reconstruction = self.model(tensor)
            error_map = (tensor - reconstruction).abs().mean(dim=1)[0].cpu().numpy()

        mask = (error_map > self.pixel_threshold).astype(np.uint8) * 255
        kernel = np.ones((3, 3), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions: list[DefectRegion] = []
        for contour in contours:
            area = int(cv2.contourArea(contour))
            if area < 8:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            mean_error = float(error_map[y : y + height, x : x + width].mean())
            confidence = float(np.clip(mean_error / max(self.pixel_threshold * 2.0, 1e-6), 0.05, 0.99))
            # Map model input coordinates back to original upload coordinates.
            scale_x, scale_y = original_width / self.image_size, original_height / self.image_size
            regions.append(
                DefectRegion(
                    x=round(x * scale_x),
                    y=round(y * scale_y),
                    width=max(1, round(width * scale_x)),
                    height=max(1, round(height * scale_y)),
                    area_pixels=area,
                    confidence=round(confidence, 3),
                )
            )
        anomaly_percent = float(np.count_nonzero(mask) / mask.size * 100.0)
        score = round(min(100.0, anomaly_percent), 3)
        is_defective = bool(regions) and anomaly_percent >= 0.08
        if not is_defective:
            severity = "none"
            summary = "The trained normal-only model found no significant reconstruction anomaly."
        elif anomaly_percent >= 3.0:
            severity = "high"
            summary = f"The autoencoder flagged a large anomalous area across {len(regions)} region(s)."
        elif anomaly_percent >= 0.7:
            severity = "medium"
            summary = f"The autoencoder flagged potential anomalies in {len(regions)} region(s)."
        else:
            severity = "low"
            summary = f"The autoencoder flagged a small anomalous area in {len(regions)} region(s)."

        original_mask = cv2.resize(mask, (original_width, original_height), interpolation=cv2.INTER_NEAREST)
        return InspectionResult(
            is_defective=is_defective,
            anomaly_score=score,
            severity=severity,
            regions=sorted(regions, key=lambda item: item.area_pixels, reverse=True),
            summary=summary,
            anomaly_mask=original_mask,
        )
