import hashlib
import os
import platform
import time

import cv2 as cv
import numpy as np
import torch
from skimage.metrics import structural_similarity

from research.uiqm import uiqm8
from src.models import UnderwaterTransEnhanceNet

device = os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(4)
cv.setNumThreads(4)


def hardware():
    return {
        "cpu": platform.processor(),
        "system": platform.platform(),
        "torch": str(torch.__version__),
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "threads": 4,
    }


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(factory, path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    with torch.device("meta"):
        model = factory()
    model.load_state_dict(
        d.get("state_dict", d.get("model_state_dict", d)), strict=True, assign=True
    )
    model.requires_grad_(False)
    return model.to(device).eval()


def net(path):
    return load(lambda: UnderwaterTransEnhanceNet(use_checkpoint=False), path)


def tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 255


def read(path):
    b = cv.imread(str(path))
    if b is None:
        raise ValueError(str(path))
    return cv.cvtColor(b, cv.COLOR_BGR2RGB)


lut = np.rint(255 * (np.arange(256) / 255) ** 0.6).astype("uint8")


@torch.inference_mode()
def enhance(a, method, model=None):
    if method == "raw":
        return a
    if method == "gamma":
        return cv.LUT(a, lut)
    if method == "clahe":
        b = cv.cvtColor(a, cv.COLOR_RGB2LAB)
        b[:, :, 0] = cv.createCLAHE(2, (8, 8)).apply(b[:, :, 0])
        return cv.cvtColor(b, cv.COLOR_LAB2RGB)
    if method != "deep" or model is None:
        raise ValueError("missing model or unknown method")
    x = (
        torch.from_numpy(np.ascontiguousarray(a))
        .to(device)
        .permute(2, 0, 1)[None]
        .float()
        .div_(255)
    )
    x = torch.nn.functional.interpolate(
        x, (256, 256), mode="bilinear", align_corners=False
    )
    y = torch.nn.functional.interpolate(
        model(x).float(), a.shape[:2], mode="bilinear", align_corners=False
    )
    return y[0].clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()


def quality(a, b=None, perceptual=None):
    l, u, v = cv.split(cv.cvtColor(a.astype("float32") / 255, cv.COLOR_RGB2LAB))
    c = np.hypot(u, v)
    q = {
        "uiqm8": uiqm8(a),
        "uciqe": 0.468 * c.std() / 100
        + 0.2745 * np.ptp(np.percentile(l, [1, 99])) / 100
        + 0.2576 * np.mean(c / (np.hypot(c, l) + 1e-7)),
    }
    if b is not None:
        if a.shape != b.shape:
            raise ValueError("unaligned dimensions")
        mse = np.mean((a.astype(float) - b) ** 2)
        q.update(
            psnr=10 * np.log10(255**2 / mse) if mse else np.inf,
            ssim=structural_similarity(a, b, channel_axis=2, data_range=255),
        )
        if perceptual is not None:
            with torch.inference_mode():
                q["lpips"] = perceptual(
                    *[tensor(x)[None].to(device) * 2 - 1 for x in (a, b)]
                ).item()
    return q


def timed(fn, n=10, warm=3):
    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    for _ in range(warm):
        fn()
    sync()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(n):
        t = time.perf_counter()
        result = fn()
        sync()
        times.append(1000 * (time.perf_counter() - t))
    return result, {
        "median_ms": np.median(times),
        "p95_ms": np.percentile(times, 95),
        "peak_torch_bytes": torch.cuda.max_memory_allocated()
        if device == "cuda"
        else None,
        "warmup": warm,
        "repeats": n,
    }
