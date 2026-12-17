import argparse
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pandas as pd

from research.core import digest, read


def audit(root, out, mapping=None):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    seen = {}
    matches = []
    sources = {}
    groups = {}
    if mapping:
        for record in pd.read_csv(
            mapping, dtype=str, keep_default_na=False
        ).itertuples():
            if record.key in groups or not record.sequence:
                raise ValueError("invalid source map")
            split = record.split
            if not split:
                bucket = (
                    int(
                        hashlib.sha256(("42/" + record.sequence).encode()).hexdigest(),
                        16,
                    )
                    % 100
                )
                split = "train" if bucket < 80 else "val" if bucket < 90 else "test"
            if split not in ("train", "val", "test"):
                raise ValueError("invalid split")
            groups[record.key] = (split, record.sequence)
    for side in ("inputs", "targets"):
        for path in sorted((root / side).rglob("*")):
            if path.suffix.lower() not in {
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".tif",
                ".tiff",
                ".webp",
            }:
                continue
            key = path.relative_to(root / side)
            if mapping:
                split, seq = groups[key.as_posix()]
            elif len(key.parts) < 3 or key.parts[0] not in ("train", "val", "test"):
                raise ValueError("Expected split/sequence/image")
            else:
                split = key.parts[0]
                seq = "/".join(key.parts[1:-1])
            sources.setdefault(seq, set()).add(split)
            row = {
                "side": side,
                "key": key.as_posix(),
                "sequence": seq,
                "split": split,
                "sha": digest(path),
                "status": "ok",
            }
            rows.append(row)
            try:
                a = read(path)
            except (ValueError, cv.error):
                row.update(status="corrupt")
                continue
            g = cv.cvtColor(a, cv.COLOR_RGB2GRAY)
            h, w = g.shape
            small = cv.resize(g, (9, 8), interpolation=cv.INTER_AREA)
            dh = int.from_bytes(
                np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big"
            )
            pixel = hashlib.sha256(a.tobytes()).hexdigest()
            row.update(
                width=w,
                height=h,
                brightness=g.mean(),
                contrast=g.std(),
                channel_spread=np.ptp(a.mean((0, 1))),
                sharpness=cv.Laplacian(g, cv.CV_64F).var(),
                pixels=pixel,
                dhash=f"{dh:016x}",
            )
            candidates = set()
            for i in range(5):
                bucket = seen.setdefault((i, (dh >> (13 * i)) & 8191), [])
                candidates.update(bucket)
                bucket.append(len(rows) - 1)
            for j in sorted(candidates):
                other = rows[j]
                distance = (dh ^ int(other["dhash"], 16)).bit_count()
                if distance <= 4 and (
                    other["key"] != row["key"] or other["pixels"] == pixel
                ):
                    matches.append(
                        {
                            "left": other["side"] + "/" + other["key"],
                            "right": side + "/" + row["key"],
                            "distance": distance,
                            "exact": other["pixels"] == pixel
                            and (h, w) == (other["height"], other["width"]),
                            "cross_split": split != other["split"],
                        }
                    )
    if not rows:
        raise ValueError("No existing images found")
    df = pd.DataFrame(rows)
    df.to_csv(out / "images.csv", index=False)
    pd.DataFrame(
        matches, columns=["left", "right", "distance", "exact", "cross_split"]
    ).to_csv(out / "matches.csv", index=False)
    valid = df[df.status == "ok"]
    if len(valid):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        valid.hist(
            column=["brightness", "contrast", "channel_spread", "sharpness"],
            bins=32,
            figsize=(10, 6),
        )
        plt.tight_layout()
        plt.savefig(out / "quality.png")
        plt.close()
        valid.groupby(["side", "split", "width", "height"]).size().to_csv(
            out / "resolutions.csv"
        )
    x, y = [set(df[df.side == s].key) for s in ("inputs", "targets")]
    report = {
        "files": len(df),
        "corrupt": int((df.status != "ok").sum()),
        "missing_inputs": sorted(y - x),
        "missing_targets": sorted(x - y),
        "sequence_overlap": sorted(k for k, v in sources.items() if len(v) > 1),
        "exact": sum(m["exact"] for m in matches),
        "near": sum(not m["exact"] for m in matches),
        "cross_split": sum(m["cross_split"] for m in matches),
        "version": digest(out / "images.csv"),
    }
    (out / "quality.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("output")
    p.add_argument("--mapping")
    a = p.parse_args()
    print(audit(a.root, a.output, a.mapping))
