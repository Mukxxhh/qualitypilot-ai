from pathlib import Path

import numpy as np
import pytest


def test_autoencoder_checkpoint_inference(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from qualitypilot.models.autoencoder import ConvAutoencoder
    from qualitypilot.services.autoencoder_vision import AutoencoderAnomalyDetector

    model = ConvAutoencoder()
    checkpoint = tmp_path / "autoencoder.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "image_size": 256,
            "pixel_threshold": 0.1,
        },
        checkpoint,
    )
    detector = AutoencoderAnomalyDetector(checkpoint, device="cpu")
    image = np.full((128, 128, 3), 127, dtype=np.uint8)
    result = detector.analyze(image, image)
    assert result.anomaly_score >= 0
    assert result.severity in {"none", "low", "medium", "high"}
