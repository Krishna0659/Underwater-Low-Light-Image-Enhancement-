import argparse
import tempfile
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
import torch

from research.core import device, digest, enhance, hardware, load, net, read
from research.history import start


def tracker(path):
    from tracking.src.models import build_model

    return load(lambda: build_model("ostrack", pretrained=False), path)


def stress(a, condition, i):
    if condition == "clean":
        return a
    x = a.astype(float)
    if condition == "dark":
        x *= 0.35
    elif condition == "cast":
        x *= [0.45, 1, 1.1]
    elif condition == "contrast":
        x = 128 + 0.45 * (x - 128)
    elif condition == "noise":
        x += np.random.default_rng(42 + i).normal(0, 15, x.shape)
    elif condition == "motion":
        return cv.filter2D(a, -1, np.ones((1, 11)) / 11)
    elif condition == "occlusion":
        h, w = a.shape[:2]
        if i % 30 >= 20:
            x[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3] = 0
    else:
        raise ValueError(condition)
    return x.clip(0, 255).astype("uint8")


def scores(gt, pred):
    pairs = [(g, p) for g, p in zip(gt[1:], pred[1:], strict=True) if g is not None]
    if not pairs:
        raise ValueError("no annotated frames after initialization")
    a, b = np.asarray(pairs, float).transpose(1, 0, 2)
    if not np.isfinite([a, b]).all():
        raise ValueError("nonfinite boxes")
    inter = np.maximum(
        0,
        np.minimum(a[:, :2] + a[:, 2:], b[:, :2] + b[:, 2:])
        - np.maximum(a[:, :2], b[:, :2]),
    ).prod(1)
    iou = inter / (a[:, 2:].prod(1) + b[:, 2:].prod(1) - inter)
    d = a - b
    fail = iou <= 1e-4
    return {
        "valid": len(iou),
        "miou": iou.mean(),
        "success50": (iou >= 0.5).mean(),
        "precision20": (np.linalg.norm(d[:, :2] + d[:, 2:] / 2, axis=1) <= 20).mean(),
        "failures": int((fail & ~np.r_[False, fail[:-1]]).sum()),
    }


@torch.inference_mode()
def follow(model, folder, gt, count):
    from tracking.src.evaluate import run_single_video_tracking

    info = {
        "imgs_dir": str(folder),
        "gt_file": str(gt),
        "part": "eval",
        "video": folder.name,
        "resolution": None,
    }
    result = run_single_video_tracking(model, info, device, use_kalman=True)
    if (
        result is None
        or result["gt_boxes"][0] is None
        or len(result["pred_boxes"]) != count
    ):
        raise ValueError("invalid initialization or count")
    return result


def compare(root, gt, weights, tracking, out):
    frames = sorted(
        p for p in Path(root).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    if len(frames) < 2 or len(
        [r for r in Path(gt).read_text().splitlines() if r.strip()]
    ) != len(frames):
        raise ValueError("annotation alignment")
    m = net(weights)
    t = tracker(tracking)
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    rows = []
    with start(out.name, "tracking"):
        import hashlib

        import mlflow

        mlflow.log_params(
            dict(
                **hardware(),
                tracker=digest(tracking),
                enhancer=digest(weights),
                gt=digest(gt),
                frames=hashlib.sha256(
                    "".join(map(digest, frames)).encode()
                ).hexdigest(),
            )
        )
        for condition in [
            "clean",
            "dark",
            "cast",
            "motion",
            "occlusion",
            "noise",
            "contrast",
        ]:
            for method in ("raw", "gamma", "clahe", "deep"):
                with tempfile.TemporaryDirectory() as temp:
                    folder = Path(temp)
                    start_time = time.perf_counter()
                    for i, p in enumerate(frames):
                        y = enhance(stress(read(p), condition, i), method, m)
                        if not cv.imwrite(str(folder / f"{i:08}.png"), y[:, :, ::-1]):
                            raise OSError(temp)
                    begin = time.perf_counter()
                    result = follow(t, folder, gt, len(frames))
                    end = time.perf_counter()
                    metrics = dict(
                        **scores(result["gt_boxes"], result["pred_boxes"]),
                        tracker_fps=len(frames) / (end - begin),
                        e2e_ms=1000 * (end - start_time) / len(frames),
                    )
                    mlflow.log_metrics(
                        {
                            condition + "." + method + "." + k: v
                            for k, v in metrics.items()
                        }
                    )
                    rows.append(dict(condition=condition, method=method, **metrics))
                    pd.DataFrame(rows).to_csv(out / "tracking_scores.csv", index=False)
        mlflow.log_artifact(str(out / "tracking_scores.csv"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "gt", "weights", "tracking", "out"):
        p.add_argument(k)
    compare(**vars(p.parse_args()))
