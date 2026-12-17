import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from research.core import device, digest, hardware, net, read, tensor, timed


@torch.inference_mode()
def profile(folder, path, image, size=256, batches=(1, 4), n=10):
    folder = Path(folder)
    folder.mkdir(exist_ok=False, parents=True)
    m = net(path)
    import cv2

    sample = tensor(cv2.resize(read(image), (size, size))).to(device)
    report = dict(
        input_sha=digest(image),
        **hardware(),
        size=size,
        parameters=sum(p.numel() for p in m.parameters()),
        weights=digest(path),
        runs=[],
    )
    for batch in batches:
        x = sample.unsqueeze(0).repeat(batch, 1, 1, 1)
        ref, stats = timed(lambda x=x: m(x), n)
        report["runs"].append(dict(engine="torch", batch=batch, **stats))
        if device == "cuda":
            with torch.autocast("cuda"):
                half, stats = timed(lambda x=x: m(x), n)
            report["runs"].append(
                dict(
                    engine="amp",
                    batch=batch,
                    max_error=(half - ref).abs().max().item(),
                    passed=torch.allclose(half.float(), ref, atol=0.002, rtol=0.002),
                    **stats,
                )
            )
        else:
            if batch == batches[0]:
                f = str(folder / "network.onnx")
                from src.models import LayerNorm2d

                class ExportNorm(LayerNorm2d):
                    def forward(self, x):
                        return (
                            torch.nn.functional.layer_norm(
                                x.permute(0, 2, 3, 1),
                                (self.channels,),
                                self.weight,
                                self.bias,
                                self.eps,
                            )
                            .permute(0, 3, 1, 2)
                            .contiguous()
                        )

                import copy

                export = copy.deepcopy(m)
                for layer in export.modules():
                    if isinstance(layer, LayerNorm2d):
                        layer.channels = layer.weight.numel()
                        layer.__class__ = ExportNorm
                torch.onnx.export(
                    export,
                    x,
                    f,
                    opset_version=17,
                    input_names=["rgb"],
                    output_names=["out"],
                    dynamic_axes={"rgb": {0: "batch"}, "out": {0: "batch"}},
                    dynamo=False,
                )
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 4
                session = ort.InferenceSession(
                    f, opts, providers=["CPUExecutionProvider"]
                )
            inp = {"rgb": x.numpy()}
            out, stats = timed(
                lambda session=session, inp=inp: session.run(None, inp)[0], n
            )
            err = np.abs(out - ref.numpy()).max()
            report["runs"].append(
                dict(
                    engine="ort",
                    batch=batch,
                    max_error=float(err),
                    passed=bool(np.allclose(out, ref.numpy(), atol=1e-5, rtol=1e-4)),
                    **stats,
                )
            )
    (folder / "profile.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--weights", required=True)
    p.add_argument("--image", required=True)
    a = p.parse_args()
    from research.history import start

    with start(Path(a.folder).name, "inference-profile"):
        import mlflow

        report = profile(a.folder, a.weights, a.image)
        mlflow.log_artifact(str(Path(a.folder) / "profile.json"))
        for row in report["runs"]:
            mlflow.log_metrics(
                {
                    f"{row['engine']}.{row['batch']}.{k}": float(v)
                    for k, v in row.items()
                    if isinstance(v, (int, float))
                }
            )
        print(report)
        if any(not row.get("passed", True) for row in report["runs"]):
            raise SystemExit("Parity check failed")
