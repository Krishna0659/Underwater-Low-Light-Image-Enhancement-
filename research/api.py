import atexit
import base64
import os
import shutil
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import cv2 as cv
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

from research.core import enhance, net
from research.tracking import follow, tracker

app = FastAPI(title="Underwater evaluation")
Method = Literal["raw", "gamma", "clahe", "deep"]
root = Path(tempfile.mkdtemp(prefix="underwater-"))
atexit.register(shutil.rmtree, root, ignore_errors=True)


@app.middleware("http")
async def size_limit(request, call_next):
    from fastapi.responses import JSONResponse

    if request.method == "POST":
        size = request.headers.get("content-length", "")
        if (
            not size.isdecimal()
            or len(size) > 9
            or int(size) > 41_000_000
            or "transfer-encoding" in request.headers
        ):
            return JSONResponse(
                {"detail": "fixed body length up to 41 MB required"}, 413
            )
    return await call_next(request)


pool = ThreadPoolExecutor(max_workers=1)
jobs = {}
lock = threading.Lock()
slots = threading.BoundedSemaphore(2)
models = {}
for key, loader in [("ENHANCER", net), ("TRACKER", tracker)]:
    if os.getenv(key):
        models[key] = loader(os.environ[key])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    return {
        "conventional": True,
        "deep": "ENHANCER" in models,
        "tracking": "TRACKER" in models,
    }


def check(method, track=False):
    if (method == "deep" and "ENHANCER" not in models) or (
        track and "TRACKER" not in models
    ):
        raise HTTPException(503, "checkpoint unavailable")


def decode(file):
    if file.size is None or file.size > 8_000_000:
        raise HTTPException(413, "image byte limit")
    try:
        with Image.open(file.file, formats=["JPEG", "PNG"]) as im:
            if im.width * im.height > 4_000_000:
                raise HTTPException(413, "pixel limit")
            return np.asarray(im.convert("RGB")).copy()
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(422, "invalid image")


@app.post("/batch")
def batch(files: list[UploadFile], method: Method = "clahe"):
    check(method)
    if not 1 <= len(files) <= 8 or sum(f.size or 0 for f in files) > 16000000:
        raise HTTPException(413)
    if not slots.acquire(False):
        raise HTTPException(429)
    try:
        t = time.monotonic()
        items = []
        pixels = 0
        for file in files:
            a = decode(file)
            pixels += a.shape[0] * a.shape[1]
            if pixels > 8000000:
                raise HTTPException(413)
            y = enhance(a, method, models.get("ENHANCER"))
            png = cv.imencode(".png", y[:, :, ::-1])[1]
            items.append(
                {
                    "width": y.shape[1],
                    "height": y.shape[0],
                    "png": base64.b64encode(png).decode(),
                }
            )
            if time.monotonic() - t > 30:
                raise HTTPException(504)
        return {"method": method, "items": items}
    finally:
        slots.release()


@app.post("/enhance")
def image(file: UploadFile, method: Method = "clahe"):
    return batch([file], method)


def process(folder, method, box):
    start = time.monotonic()
    cap = cv.VideoCapture(str(folder / "source.mp4"), cv.CAP_FFMPEG)
    writer = None
    frames = folder / "frames"
    frames.mkdir()
    try:
        fps = cap.get(cv.CAP_PROP_FPS)
        if (
            cap.get(cv.CAP_PROP_FRAME_WIDTH) * cap.get(cv.CAP_PROP_FRAME_HEIGHT)
            > 2073600
            or cap.get(cv.CAP_PROP_FRAME_COUNT) > 300
        ):
            raise ValueError("video limits")
        if not 1 <= fps <= 120:
            raise ValueError("invalid video")
        count = 0
        while True:
            ok, b = cap.read()
            if not ok:
                break
            h, w = b.shape[:2]
            if count >= 300 or h * w > 2073600 or w % 2 or h % 2:
                raise ValueError("video limits")
            if time.monotonic() - start > 120:
                raise TimeoutError()
            if writer is None:
                size = (w, h)
                if box and (
                    min(box) < 0
                    or min(box[2:]) <= 0
                    or box[0] + box[2] > w
                    or box[1] + box[3] > h
                ):
                    raise ValueError("box outside frame")
                writer = cv.VideoWriter(
                    str(folder / "result.mp4"),
                    cv.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    size,
                )
                if not writer.isOpened():
                    raise RuntimeError("encoder")
            if (w, h) != size:
                raise ValueError("resolution changed")
            y = enhance(b[:, :, ::-1].copy(), method, models.get("ENHANCER"))[
                :, :, ::-1
            ].copy()
            writer.write(y)
            if box and not cv.imwrite(str(frames / f"{count:05}.png"), y):
                raise OSError()
            count += 1
        if not count:
            raise ValueError("no frames")
        result = {"frames": count, "method": method, "fps": fps}
        if box:
            gt = folder / "init.txt"
            gt.write_text(" ".join(map(str, box)))
            pred = follow(models["TRACKER"], frames, gt, count)["pred_boxes"]
            result["xywh"] = np.asarray(pred, float).tolist()
        if time.monotonic() - start > 120:
            raise TimeoutError()
        return result
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        shutil.rmtree(frames, ignore_errors=True)
        (folder / "source.mp4").unlink(missing_ok=True)


@app.post("/videos", status_code=202)
def video(file: UploadFile, method: Method = "clahe", xywh: str | None = None):
    check(method, xywh is not None)
    if not file.size or file.size > 40_000_000:
        raise HTTPException(413)
    if file.file.read(8)[4:] != b"ftyp":
        raise HTTPException(422, "MP4 required")
    file.file.seek(0)
    box = None
    if xywh is not None:
        try:
            box = list(map(int, xywh.split(",")))
        except ValueError:
            raise HTTPException(422)
        if len(box) != 4:
            raise HTTPException(422)
    with lock:
        if sum(not f.done() for f in jobs.values()) >= 2:
            raise HTTPException(429)
        while len(jobs) >= 8:
            old = next(i for i, f in jobs.items() if f.done())
            del jobs[old]
            shutil.rmtree(root / old, ignore_errors=True)
        key = uuid.uuid4().hex
        folder = root / key
        folder.mkdir()
        with (folder / "source.mp4").open("wb") as dst:
            shutil.copyfileobj(file.file, dst)
        jobs[key] = pool.submit(process, folder, method, box)
    return {"id": key}


@app.get("/jobs/{key}")
def status(key: str):
    f = jobs.get(key)
    if f is None:
        raise HTTPException(404)
    if not f.done():
        return {"status": "running"}
    if f.exception():
        return {"status": "failed", "error": type(f.exception()).__name__}
    return dict(status="done", download=f"/jobs/{key}/video", **f.result())


@app.get("/jobs/{key}/video")
def download(key: str):
    if status(key)["status"] != "done":
        raise HTTPException(409)
    return FileResponse(root / key / "result.mp4", media_type="video/mp4")
