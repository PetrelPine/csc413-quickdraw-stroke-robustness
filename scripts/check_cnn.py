"""Checks for qdrobust/cnn.py: parameter count, layer shapes, and eval-mode determinism.

Usage:
    python scripts/check_cnn.py
"""

import _path  # noqa: F401
import numpy as np
import torch
from qdrobust.cnn import RasterCNN
from qdrobust.raster import rasterize
from qdrobust.transforms import fragment


def check(condition, message):
    if not condition:
        raise SystemExit(f"FAILED: {message}")


def main():
    torch.manual_seed(0)
    model = RasterCNN()

    # Parameter count: (3*3*C_in + 1) * C_out per conv, (128 + 1) * 10 for the linear layer.
    for name, layer in [("conv1", model.conv1), ("conv2", model.conv2),
                        ("conv3", model.conv3), ("linear", model.linear)]:
        print(f"{name:7s} {sum(p.numel() for p in layer.parameters()):6,d}")
    total = sum(p.numel() for p in model.parameters())
    print(f"total   {total:6,d}")
    check(total == 93_962, f"expected 93,962 parameters, got {total}")

    # Shapes, following the forward pass step by step.
    X = torch.rand(2, 1, 64, 64)
    h = model.pool(torch.relu(model.conv1(X)))
    check(h.shape == (2, 32, 32, 32), f"after conv1 + pool: {tuple(h.shape)}")
    h = model.pool(torch.relu(model.conv2(h)))
    check(h.shape == (2, 64, 16, 16), f"after conv2 + pool: {tuple(h.shape)}")
    h = torch.relu(model.conv3(h))
    check(h.shape == (2, 128, 16, 16), f"after conv3: {tuple(h.shape)}")
    check(model(X).shape == (2, 10), "logits shape")
    print("Shapes OK")

    # Dropout is on in training mode and off in eval mode.
    model.train()
    check(not torch.equal(model(X), model(X)), "train mode should be random (dropout)")
    model.eval()
    with torch.no_grad():
        check(torch.equal(model(X), model(X)), "eval mode should be deterministic")

    # Original and fragmented L shape give the same raster, hence the same logits.
    points = np.array([[10, 10], [200, 10], [200, 150]])
    ends = np.array([False, False, True])
    a = torch.from_numpy(rasterize(points, ends))[None]
    b = torch.from_numpy(rasterize(*fragment(points, ends, [1])))[None]
    with torch.no_grad():
        check(torch.equal(model(a), model(b)), "identical rasters gave different logits")
    print("Dropout and eval-mode determinism OK")
    print("All CNN checks passed.")


if __name__ == "__main__":
    main()
