"""Rasterizer for the CNN baseline (lines only within strokes, then 4 x 4 averaging)."""

from __future__ import annotations

import numpy as np

from . import config
from .transforms import points_to_strokes

CANVAS_SIZE = config.COORD_MAX + 1   # 256: one pixel per integer coordinate
BLOCK = 4                            # 256 / 4 = 64
IMAGE_SIZE = CANVAS_SIZE // BLOCK    # 64


def bresenham(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    """Bresenham: pixels from (x0, y0) to (x1, y1)"""
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    pixels = []
    while True:
        pixels.append((x0, y0))
        if x0 == x1 and y0 == y1:
            return pixels
        e2 = 2 * err
        if e2 >= dy:      # step in x
            err += dy
            x0 += sx
        if e2 <= dx:      # step in y
            err += dx
            y0 += sy


def draw_canvas(points: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Binary (256, 256) canvas, indexed ``canvas[y, x]``."""
    canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)
    canvas[points[:, 1], points[:, 0]] = 1
    for stroke in points_to_strokes(points, ends):
        for (x0, y0), (x1, y1) in zip(stroke[:-1], stroke[1:]):
            for x, y in bresenham(int(x0), int(y0), int(x1), int(y1)):
                canvas[y, x] = 1
    return canvas


def downsample(canvas: np.ndarray) -> np.ndarray:
    """Average non-overlapping 4 x 4 blocks: (256, 256) -> float32 (64, 64)."""
    blocks = canvas.reshape(IMAGE_SIZE, BLOCK, IMAGE_SIZE, BLOCK)
    return blocks.mean(axis=(1, 3), dtype=np.float32)


def rasterize(points: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Drawing -> CNN input, float32 (1, 64, 64)."""
    return downsample(draw_canvas(points, ends))[None]
