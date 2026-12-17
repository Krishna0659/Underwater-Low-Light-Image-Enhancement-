import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def report(folder=Path("evidence")):
    data = json.loads(Path("tracking/configs/dataset_split.json").read_text())
    rows = []
    for split in ["train", "val"]:
        for v in data[split + "_videos"]:
            rows.append(
                {
                    "split": split,
                    "video": v["part"] + "/" + v["video"],
                    "resolution": "x".join(map(str, v["resolution"])),
                    "listed": v["num_frames"],
                    "gt": v["num_gt"],
                    "invalid": v["invalid_frames"],
                }
            )
    df = pd.DataFrame(rows).merge(
        pd.read_csv(folder / "historical_tracking.csv"),
        on="video",
        how="left",
        validate="one_to_one",
    )
    df["unexplained"] = df.listed - df.invalid - df.frames
    df.to_csv(folder / "sequence_audit.csv", index=False)
    val = df[df.split == "val"].sort_values("success_auc")
    print(df.groupby(["split", "resolution"])[["listed", "gt", "invalid"]].sum())
    print("Unreconciled", val[val.unexplained.ne(0)].video.tolist())
    print("Frame weighted", (val.success_auc * val.frames).sum() / val.frames.sum())
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    left.barh(
        val.video.str.split("/").str[-1],
        val.success_auc,
        color=["#be5039"] * 3 + ["#077e82"] * 15,
    )
    left.set(
        xlim=(0, 1), title="Validation success AUC by sequence", xlabel="Historical AUC"
    )
    log = pd.read_csv(folder / "enhancement.csv")
    for i, part in log.groupby("segment"):
        right.plot(part.epoch, part.val_psnr, "o-", label=f"Segment {i}", markersize=4)
    right.legend(frameon=False)
    right.set(
        xlabel="Recorded epoch",
        ylabel="PSNR (dB)",
        title="Enhancement validation history",
    )
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.15)
    fig.suptitle("Archived results   /   No new model inference", fontsize=16)
    fig.savefig(folder / "historical.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    report()
