import json
import os
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from research.api import app
from research.audit import audit
from research.bench import evaluate
from research.core import enhance, net, quality, tensor
from research.profile import profile
from research.tracking import scores, stress

client = TestClient(app)
a = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
png = cv.imencode(".png", a)[1].tobytes()


def test_rgb():
    assert np.allclose(tensor(a)[:, 0, 0].numpy(), a[0, 0] / 255)
    assert enhance(a, "gamma").mean() > a.mean()
    assert enhance(a, "clahe").shape == a.shape


def test_metrics():
    assert "psnr" not in quality(a)
    assert quality(a, a)["ssim"] == pytest.approx(1)
    assert np.isinf(quality(a, a)["psnr"])
    assert quality(np.zeros_like(a), np.full_like(a, 255))["psnr"] == 0
    with pytest.raises(ValueError):
        quality(a, a[:8])


def test_tracking():
    b = [0, 0, 10, 10]
    lost = [50, 50, 10, 10]
    r = scores([b] * 4, [b, lost, lost, b])
    assert (
        r["failures"] == 1
        and r["miou"] == pytest.approx(1 / 3)
        and r["precision20"] == pytest.approx(1 / 3)
    )
    for k in ["clean", "dark", "cast", "motion", "occlusion", "noise", "contrast"]:
        assert np.array_equal(stress(a, k, 22), stress(a, k, 22))


def put(root, name, blob=png):
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(blob)


def test_audit(tmp_path):
    put(tmp_path, "inputs/train/fish/a.png")
    put(tmp_path, "inputs/test/fish/b.png")
    put(tmp_path, "inputs/test/foo/c.png", b"bad")
    put(tmp_path, "targets/test/foo/d.png")
    q = audit(tmp_path, tmp_path / "report")
    assert (
        q["corrupt"] == 1
        and q["cross_split"]
        and q["sequence_overlap"] == ["fish"]
        and len(q["missing_targets"]) == 3
        and len(q["missing_inputs"]) == 1
    )
    with pytest.raises(ValueError, match="leakage"):
        evaluate(
            {
                "root": tmp_path,
                "paired": False,
                "output": tmp_path / "run",
                "manifest": tmp_path / "report/images.csv",
                "split": "test",
            }
        )


def test_baselines(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    put(tmp_path, "inputs/test/fish/a.png")
    audit(tmp_path, tmp_path / "report")
    evaluate(
        {
            "root": str(tmp_path),
            "output": str(tmp_path / "run"),
            "manifest": str(tmp_path / "report/images.csv"),
            "split": "test",
            "paired": False,
        }
    )
    df = pd.read_csv(tmp_path / "run/scores.csv")
    assert set(df.method) == {"raw", "clahe", "gamma"} and "ssim" not in df


def test_api():
    assert client.get("/health").is_success
    assert client.get("/ready").json()["conventional"]
    assert (
        client.post("/enhance", files={"file": png}).json()["items"][0]["width"] == 32
    )
    assert len(client.post("/batch", files=[("files", png)] * 2).json()["items"]) == 2
    assert client.post("/enhance", files={"file": b"bad"}).status_code == 422
    assert client.post("/batch", files=[("files", png)] * 9).status_code == 413
    assert client.get("/jobs/missing").status_code == 404
    if not os.getenv("ENHANCER"):
        assert (
            client.post("/enhance?method=deep", files={"file": png}).status_code == 503
        )
    if not os.getenv("TRACKER"):
        assert (
            client.post("/videos?xywh=0,0,5,5", files={"file": png}).status_code == 503
        )


def test_video(tmp_path):
    p = tmp_path / "a.mp4"
    w = cv.VideoWriter(str(p), cv.VideoWriter_fourcc(*"mp4v"), 10, (32, 32))
    for _ in range(3):
        w.write(a)
    w.release()
    job = client.post("/videos", files={"file": p.read_bytes()}).json()["id"]
    for _ in range(100):
        r = client.get("/jobs/" + job).json()
        if r["status"] != "running":
            break
        time.sleep(0.05)
    assert r["status"] == "done" and r["frames"] == 3, r
    assert client.get(r["download"]).content[4:8] == b"ftyp"


def test_no_fallback(tmp_path):
    with pytest.raises(FileNotFoundError):
        net(tmp_path / "absent.pth")


def test_history():
    d = json.loads(Path("evidence/audit.json").read_text())
    assert d["overlap"] == [] and d["unmatched"] == []
    assert d["scored_frames"] == d["reported_frames"] == 6362
    assert d["enhancement"]["segments"] == 3


@pytest.mark.skipif(
    not (os.getenv("ENHANCER") and os.getenv("EVAL_IMAGE")),
    reason="requires original checkpoint and image",
)
def test_inference_export(tmp_path):
    r = profile(
        tmp_path / "export",
        os.environ["ENHANCER"],
        os.environ["EVAL_IMAGE"],
        batches=(1, 2),
        n=1,
    )
    assert all(x.get("passed", True) for x in r["runs"])


def test_source_grouping(tmp_path):
    put(tmp_path, "inputs/a.png")
    put(tmp_path, "inputs/b.png")
    mapping = tmp_path / "map.csv"
    mapping.write_text("key,sequence,split\na.png,video1,\nb.png,video1,\n")
    result = audit(tmp_path, tmp_path / "report", mapping)
    assert not result["sequence_overlap"] and result["exact"] == 1
    assert pd.read_csv(tmp_path / "report/images.csv").split.nunique() == 1


def test_reconcile():
    df = pd.read_csv("evidence/sequence_audit.csv")
    val = df[df.split == "val"]
    assert (val.unexplained == 0).all() and val.invalid.sum() == 26
    assert np.average(val.success_auc, weights=val.frames) == pytest.approx(
        0.5722365022714524
    )


def test_imports():
    from tracking.src.evaluate import run_single_video_tracking
    from tracking.src.models import build_model

    assert callable(run_single_video_tracking) and callable(build_model)


def test_dashboard():
    from streamlit.testing.v1 import AppTest

    page = AppTest.from_file(str(Path("dashboard.py").resolve())).run(timeout=30)
    assert not page.exception


def test_uiqm():
    assert quality(np.zeros_like(a))["uiqm8"] == 0
    assert np.isfinite(quality(a)["uiqm8"])


def test_failed_job_recovery():
    job = client.post("/videos", files={"file": b"0000ftypinvalid"}).json()["id"]
    for _ in range(100):
        r = client.get("/jobs/" + job).json()
        if r["status"] != "running":
            break
        time.sleep(0.05)
    assert r["status"] == "failed"
    assert client.get("/jobs/" + job + "/video").status_code == 409
    assert client.get("/ready").is_success
