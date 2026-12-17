import json
import sys
from pathlib import Path

import cv2 as cv
import pandas as pd

from research.core import device, digest, enhance, hardware, net, quality, read, timed
from research.history import start


def evaluate(c):
    root = Path(c["root"])
    out = Path(c["output"])
    out.mkdir(parents=True, exist_ok=False)
    data = pd.read_csv(c["manifest"], keep_default_na=False, dtype=str)
    if not isinstance(c["paired"], bool):
        raise TypeError("paired must be boolean")
    if (data.status != "ok").all():
        raise ValueError("no valid images")
    subset = data[(data.side == "inputs") & (data.split == c["split"])]
    if subset.empty:
        raise ValueError("empty evaluation split")
    if data.groupby("sequence").split.nunique().max() > 1:
        raise ValueError("sequence leakage")
    if data[data.status == "ok"].groupby("pixels").split.nunique().max() > 1:
        raise ValueError("exact duplicate leakage")
    for row in data.itertuples():
        if digest(root / row.side / row.key) != row.sha:
            raise ValueError("dataset changed")
    model = net(c["weights"]) if c.get("weights") else None
    metric = None
    if c.get("lpips_script"):
        import torch

        metric = torch.jit.load(c["lpips_script"], map_location=device).eval()
    rows = []
    with start(out.name, "inference"):
        import mlflow

        mlflow.log_params(
            dict(
                **hardware(),
                version=digest(c["manifest"]),
                split=c["split"],
                weights=digest(c["weights"]) if model is not None else "none",
                lpips=digest(c["lpips_script"]) if metric is not None else "off",
                batch=1,
                paired=c["paired"],
            )
        )
        mlflow.log_dict(c, "config.json")
        for i, item in enumerate(subset.itertuples()):
            a = read(root / "inputs" / item.key)
            b = None
            if c["paired"]:
                ref = data[(data.side == "targets") & (data.key == item.key)]
                if len(ref) != 1 or ref.iloc[0].status != "ok":
                    raise ValueError("missing or invalid reference")
                b = read(root / "targets" / item.key)
            for method in ["raw", "gamma", "clahe"] + (
                ["deep"] if model is not None else []
            ):
                y, stats = timed(lambda a=a, method=method: enhance(a, method, model))
                rows.append(
                    dict(
                        key=item.key,
                        method=method,
                        width=a.shape[1],
                        height=a.shape[0],
                        parameters=sum(p.numel() for p in model.parameters())
                        if method == "deep"
                        else 0,
                        **stats,
                        **quality(y, b, metric),
                    )
                )
                if i < 8:
                    cv.imwrite(str(out / f"{i}_{method}.png"), y[:, :, ::-1])
        df = pd.DataFrame(rows)
        df.to_csv(out / "scores.csv", index=False)
        summary = df.groupby("method").mean(numeric_only=True)
        summary.to_csv(out / "means.csv")
        for method, row in summary.iterrows():
            mlflow.log_metrics({method + "." + k: v for k, v in row.dropna().items()})
        mlflow.log_artifact(str(out / "scores.csv"))


if __name__ == "__main__":
    evaluate(json.loads(Path(sys.argv[1]).read_text()))
