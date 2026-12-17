"""UIQM variant with 8x8 EME, Sobel edge maps and block log contrast."""

import cv2 as cv
import numpy as np


def uiqm8(rgb):
    h, w = rgb.shape[:2]
    if min(h, w) < 8:
        return np.nan
    r, g, b = cv.split(rgb.astype(np.float64))

    def stats(x):
        values = np.sort(x.ravel())
        k = len(values) // 10
        mean = values[k : len(values) - k].mean()
        return mean, np.mean((values - mean) ** 2)

    a, v = stats(r - g)
    c, u = stats((r + g) * 0.5 - b)
    color = -0.0268 * np.hypot(a, c) + 0.1586 * np.sqrt(v + u)

    def extrema(x):
        tiles = x[: h // 8 * 8, : w // 8 * 8].reshape(h // 8, 8, w // 8, 8, -1)
        return tiles.min((1, 3, 4)), tiles.max((1, 3, 4))

    def sharpness(x):
        edge = np.hypot(cv.Sobel(x, cv.CV_64F, 1, 0), cv.Sobel(x, cv.CV_64F, 0, 1))
        lo, hi = extrema(edge * x)
        ratio = np.divide(hi, lo, out=np.ones_like(hi), where=lo > 0)
        return 2 * np.log(ratio).mean()

    sharp = 0.299 * sharpness(r) + 0.587 * sharpness(g) + 0.114 * sharpness(b)
    lo, hi = extrema(rgb.astype(float))
    ratio = (hi - lo) / np.maximum(hi + lo, 1)
    contrast = -np.mean(ratio * np.log(np.maximum(ratio, 1e-12)))
    return 0.0282 * color + 0.2953 * sharp + 3.5753 * contrast
