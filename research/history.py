import hashlib
import json
import os
from pathlib import Path

import pandas as pd


def start(name, kind):
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    import mlflow

    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", Path("runs/mlruns").resolve().as_uri())
    )
    mlflow.set_experiment("underwater-evaluation")
    return mlflow.start_run(run_name=name, tags={"origin": kind})


def history(out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    paths = [
        "checkpoints/training_history.json",
        "tracking/ostrack_training_history.json",
        "tracking/configs/dataset_split.json",
        "tracking/evaluation_results/ostrack_eval_metrics.json",
        "evaluation_results.json",
    ]
    h, t, s, e, a = [json.loads(Path(p).read_text()) for p in paths]
    s = s["split_info"]
    tr, va = [set(s[k + "_video_names"]) for k in ("train", "val")]
    df = pd.DataFrame(
        next(
            v
            for v in e.values()
            if isinstance(v, list) and isinstance(v[0], dict) and "video" in v[0]
        )
    )
    df.to_csv(out / "historical_tracking.csv", index=False)
    summary = {
        "sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
        "unique_train": len(tr),
        "unique_val": len(va),
        "overlap": sorted(tr & va),
        "unmatched": sorted(va ^ set(df.video)),
        "listed_val_frames": s["val_frames"],
        "scored_frames": int(df.frames.sum()),
        "reported_frames": e["overall"]["total_frames_evaluated"],
        "macro_auc": float(df.success_auc.mean()),
        "worst": df.nsmallest(3, "success_auc").to_dict("records"),
        "threshold_misses": [k for k, v in a["baselines"].items() if not v["passed"]],
    }
    for name, rows, path in zip(["enhancement", "tracking"], [h, t], paths):
        table = pd.json_normalize(rows)
        table["segment"] = table.epoch.diff().le(0).cumsum() + 1
        table.to_csv(out / (name + ".csv"), index=False)
        with start(name, "historical-import") as run:
            import mlflow

            mlflow.log_param("sha256", summary["sha256"][path])
            mlflow.log_artifact(path)
            for i, row in enumerate(rows):
                mlflow.log_metrics(
                    {k: v for k, v in row.items() if isinstance(v, (int, float))},
                    step=i + 1,
                )
            summary[name] = {
                "segments": int(table.segment.max()),
                "rows": len(rows),
                "first": rows[0]["epoch"],
                "last": rows[-1]["epoch"],
                "run": run.info.run_id,
            }
    (out / "audit.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    history("evidence")
