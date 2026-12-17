"""Check archived summaries and render the README curves without model inference."""

import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def verify():
    for path, expected in read("evidence/audit.json")["sha256"].items():
        # Git may check out the original JSON with CRLF or LF endings.
        raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
        if expected not in {
            hashlib.sha256(b).hexdigest() for b in (raw, raw.replace(b"\n", b"\r\n"))
        }:
            raise ValueError(f"Archive hash mismatch for {path}")
    image = read("evaluation_results.json")
    for key, record in image["baselines"].items():
        value = image["metrics"][key.lower()]["mean"]
        assert value == record["achieved"]
        expected = {
            ">=": value >= record["baseline"],
            "<=": value <= record["baseline"],
        }
        assert expected[record["op"]] == record["passed"]
    split = read("tracking/configs/dataset_split.json")
    train, val = [
        {v["part"] + "/" + v["video"]: v for v in split[k + "_videos"]}
        for k in ("train", "val")
    ]
    assert len(train) == 102 and len(val) == 18 and train.keys().isdisjoint(val)
    archive = read("tracking/evaluation_results/ostrack_eval_metrics.json")
    rows, overall = archive["per_video"], archive["overall"]
    assert len(rows) == overall["total_videos_evaluated"] == len(val)
    assert {row["video"] for row in rows} == val.keys()
    for row in rows:
        source = val[row["video"]]
        assert row["frames"] == source["num_frames"] - source["invalid_frames"]
    count = sum(row["frames"] for row in rows)
    assert count == overall["total_frames_evaluated"]
    for key in ("success_auc", "norm_precision_auc", "precision_20px"):
        weighted = sum(r[key] * r["frames"] for r in rows) / count
        assert isclose(
            weighted, overall["success_rate_auc" if key == "success_auc" else key]
        )
        print(key, weighted)
    assert isclose(mean(r["failures"] for r in rows), overall["avg_failures_per_seq"])
    for key, metric in [
        ("success_curve", "success_rate_auc"),
        ("norm_precision_curve", "norm_precision_auc"),
    ]:
        assert len(archive[key]) == 51 and isclose(mean(archive[key]), overall[metric])
    return archive


def render(data):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.65), layout="constrained")
    for ax, key, title, label, limit, color in zip(
        axes,
        ["success_curve", "norm_precision_curve"],
        ["Tracking success", "Normalized precision"],
        ["Minimum IoU", "Maximum normalized center error"],
        [1, 0.5],
        ["#00796b", "#3255a4"],
        strict=True,
    ):
        values = data[key]
        x = [limit * i / 50 for i in range(51)]
        ax.fill_between(x, values, color=color, alpha=0.09)
        ax.plot(x, values, color=color, lw=2.5)
        ax.set(xlim=(0, limit), ylim=(0, 1), xlabel=label)
        ax.set_title(
            f"{title}    /    AUC {mean(values):.4f}",
            loc="left",
            weight="bold",
            color="#152e48",
            pad=12,
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right", "left"]].set_visible(False)
    y = data["success_curve"][25]
    axes[0].scatter(0.5, y, color="#00796b", zorder=3)
    axes[0].annotate(
        f"{y:.2%} at IoU 0.50",
        (0.5, y),
        xytext=(5, 12),
        textcoords="offset points",
        color="#00665b",
    )
    fig.savefig("evidence/tracking_curves.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    render(verify())
