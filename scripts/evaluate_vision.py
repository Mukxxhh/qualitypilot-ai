"""Evaluate the default detector on labelled image folders.

Expected layout:

    dataset/
      reference.png
      good/       # normal candidate images
      defective/ # defective candidate images

Example:
    python scripts/evaluate_vision.py --dataset data/evaluation

The script reports image-level screening metrics. Use a held-out dataset; do not report
training-set metrics as evidence of production performance.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.metrics import classification_report, confusion_matrix

from qualitypilot.services.vision import ReferenceDifferenceDetector


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=None)
    args = parser.parse_args()
    reference = args.reference or args.dataset / "reference.png"
    if not reference.is_file():
        parser.error(f"Reference image not found: {reference}")

    detector = ReferenceDifferenceDetector()
    actual: list[int] = []
    predicted: list[int] = []
    for folder_name, label in (("good", 0), ("defective", 1)):
        folder = args.dataset / folder_name
        if not folder.is_dir():
            parser.error(f"Expected labelled folder: {folder}")
        for image_path in sorted(path for path in folder.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS):
            result = detector.analyze(reference, image_path)
            actual.append(label)
            predicted.append(int(result.is_defective))
            print(f"{image_path.name:40s} actual={label} predicted={int(result.is_defective)} score={result.anomaly_score:.3f}%")

    if not actual:
        parser.error("No labelled images found in good/ or defective/.")
    print("\nConfusion matrix [ [TN, FP], [FN, TP] ]:")
    print(confusion_matrix(actual, predicted, labels=[0, 1]))
    print("\nClassification report:")
    print(classification_report(actual, predicted, target_names=["good", "defective"], zero_division=0))


if __name__ == "__main__":
    main()
