"""Generate deterministic example images for a fixed-camera inspection demo."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from qualitypilot.config import PROJECT_ROOT


def make_component(defective: bool = False, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.full((512, 512, 3), 38, dtype=np.uint8)
    # A simple machined metal plate with a circular bore and four fastener holes.
    cv2.rectangle(image, (92, 94), (420, 418), (145, 150, 155), thickness=-1)
    cv2.rectangle(image, (100, 102), (412, 410), (165, 170, 174), thickness=5)
    cv2.circle(image, (256, 256), 74, (47, 49, 51), thickness=-1)
    cv2.circle(image, (256, 256), 80, (190, 195, 198), thickness=5)
    for point in [(142, 144), (370, 144), (142, 368), (370, 368)]:
        cv2.circle(image, point, 17, (48, 50, 52), thickness=-1)
        cv2.circle(image, point, 21, (195, 198, 200), thickness=3)
    # Fine deterministic grain creates a more realistic, but repeatable, surface.
    grain = rng.normal(0, 1.4, image.shape[:2]).astype(np.int16)
    image = np.clip(image.astype(np.int16) + grain[:, :, None], 0, 255).astype(np.uint8)
    if defective:
        # Simulated scratch / surface gouge, kept separate from the reference geometry.
        cv2.line(image, (285, 174), (340, 220), (65, 66, 67), thickness=9, lineType=cv2.LINE_AA)
        cv2.line(image, (285, 174), (340, 220), (95, 96, 97), thickness=2, lineType=cv2.LINE_AA)
        cv2.ellipse(image, (194, 326), (19, 8), -25, 0, 360, (90, 91, 92), thickness=-1)
    return image


def main() -> None:
    output = PROJECT_ROOT / "data" / "samples"
    output.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output / "reference_component.png"), make_component(False))
    cv2.imwrite(str(output / "defective_component.png"), make_component(True))
    print(f"Demo images written to {output}")


if __name__ == "__main__":
    main()
