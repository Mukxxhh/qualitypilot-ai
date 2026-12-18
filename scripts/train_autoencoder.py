"""Train a normal-only convolutional autoencoder for industrial anomaly screening.

Example:
    python scripts/train_autoencoder.py --normal-dir data/my_normal_parts --epochs 25

Use only defect-free images from the same component family, camera, lighting, and recipe.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from qualitypilot.models.autoencoder import ConvAutoencoder


class NormalImageDataset(Dataset):
    def __init__(self, folder: Path, image_size: int) -> None:
        valid_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        self.paths = sorted(path for path in folder.rglob("*") if path.suffix.lower() in valid_extensions)
        self.image_size = image_size
        if len(self.paths) < 10:
            raise ValueError("Provide at least 10 defect-free training images for a meaningful starting point.")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        image = cv2.imread(str(self.paths[index]), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unable to read training image: {self.paths[index]}")
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return torch.from_numpy(image).permute(2, 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--normal-dir", type=Path, required=True, help="Folder containing only defect-free images")
    parser.add_argument("--output", type=Path, default=Path("models/qualitypilot_autoencoder.pt"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.image_size != 256:
        parser.error("epochs and batch-size must be positive; this model currently expects --image-size 256")

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = NormalImageDataset(args.normal_dir, args.image_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    model = ConvAutoencoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    criterion = nn.MSELoss()

    print(f"Training on {len(dataset)} normal images using {device}.")
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstruction = model(batch)
            loss = criterion(reconstruction, batch)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * batch.size(0)
        print(f"Epoch {epoch + 1:02d}/{args.epochs}: loss={running_loss / len(dataset):.6f}")

    # Calibrate a pixel reconstruction-error cutoff from normal training samples.
    model.eval()
    errors = []
    with torch.inference_mode():
        for batch in DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0):
            batch = batch.to(device)
            reconstruction = model(batch)
            pixel_error = (batch - reconstruction).abs().mean(dim=1).cpu().numpy().ravel()
            errors.append(pixel_error)
    pixel_threshold = float(np.quantile(np.concatenate(errors), 0.995))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.cpu().state_dict(),
            "image_size": args.image_size,
            "pixel_threshold": pixel_threshold,
            "training_image_count": len(dataset),
            "training_note": "normal-only; validate this threshold using a separate labelled validation set",
        },
        args.output,
    )
    print(f"Saved checkpoint to {args.output.resolve()}")
    print(f"Normal-training pixel-error threshold (99.5th percentile): {pixel_threshold:.6f}")
    print("Next: evaluate on separate good and defective images before using this model.")


if __name__ == "__main__":
    main()
