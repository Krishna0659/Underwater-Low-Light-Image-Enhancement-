# Underwater low-light enhancement and single-object tracking

**Does restoring an underwater frame help a tracker keep its target in view?** This project combines a residual image restoration network, OSTrack and connected-component segmentation. Its evaluation tools compare the same tracker on raw, conventionally enhanced and network-enhanced frames.

[Results](#benchmark-evidence) · [Architecture](#architecture) · [Data audit](#dataset-and-split-audit) · [Reproduction](#reproduce-the-analysis) · [API](#inference-service) · [Technical guide](RESEARCH.md)

> **Evidence status**
> The archive covers 560 enhancement samples and 6,362 scored tracking frames. The saved summaries support the checks below. The repository lacks the original images, annotations and trained checkpoints, so the effect of enhancement on tracking remains an open question.

## Benchmark evidence

### Image restoration

[Archived evaluation](evaluation_results.json) · 560 samples · Mean and standard deviation across samples

| Metric | Preferred direction | Mean ± SD | Recorded target | Outcome |
|---|---|---:|---:|---|
| PSNR (dB) | Higher | 26.6688 ± 4.8338 | ≥ 26.20 | Met |
| SSIM | Higher | 0.91337 ± 0.07306 | ≥ 0.900 | Met |
| LPIPS | Lower | 0.16209 ± 0.07073 | ≤ 0.095 | Missed |
| UCIQE | Higher | 0.47044 ± 0.03118 | ≥ 0.420 | Met |

Three of four targets were met. LPIPS missed its target by 0.06709. The target column contains acceptance thresholds. No recorded raw, gamma or CLAHE scores accompany these results. The [verification script](research/verify_archive.py) checks each stored mean against the recorded decision. Per-image predictions would be needed to independently recompute the means and standard deviations.

### Single-object tracking

[Archived evaluation](tracking/evaluation_results/ostrack_eval_metrics.json) · [Per-video records](evidence/historical_tracking.csv) · 18 validation sequences

| Metric | Archived overall | Recomputed from video summaries |
|---|---:|---:|
| Success AUC | 0.57224 | 0.57224 |
| Normalized precision AUC | 0.65390 | 0.65390 |
| Precision within 20 pixels | 0.43823 | 0.43823 |
| Failure episodes per sequence | 0.72222 | 0.72222 |

The first three rows weight each video by its scored frame count. Giving each video equal weight yields a success AUC of **0.57962**. The final row divides 13 failure episodes by 18 sequences.

![Archived success and normalized precision curves. At IoU 0.50, 70.54% of scored frames meet the threshold.](evidence/tracking_curves.png)

**Reading the curves.** At an intersection-over-union (IoU) threshold of 0.50, 70.54% of scored frames qualify as successful. The [original evaluator](tracking/src/evaluate.py) computes each AUC as the mean of 51 threshold scores. It normalizes center error by the square root of ground-truth box area. The archived protocol includes the initialization frame.

### Variation and failure cases

![Success AUC for all 18 videos and historical validation PSNR separated at epoch resets](evidence/historical.png)

| Sequence | Scored frames | Success AUC | Failure episodes | Reason to inspect |
|---|---:|---:|---:|---|
| Part1_7/Video_0045 | 350 | 0.19714 | 1 | Lowest success AUC |
| Part1_7/Video_0059 | 354 | 0.33367 | 4 | All 26 excluded validation frames occur here |
| Part2_7/Video_0067 | 391 | 0.36934 | 6 | Most failure episodes |

A failure episode begins when IoU drops to 0.0001 or below. Sustained poor overlap can produce a low AUC with few separate episodes. The archive cannot establish whether lighting, occlusion or motion caused a specific failure.

## Architecture

### Restoration network

[UnderwaterTransEnhanceNet](src/models.py) uses a four-scale encoder and decoder. Its NAFBlocks combine depthwise convolution, SimpleGate, simplified channel attention and learnable residual scales. Each decoder stage adds features from the matching encoder scale.

```mermaid
flowchart LR
    A["RGB · 256 × 256"] --> B["3 × 3 convolution<br/>32 channels"]
    B --> C["Encoder<br/>2 / 2 / 4 / 8 NAFBlocks"]
    C --> D["Decoder<br/>PixelShuffle ×2 per stage<br/>2 / 2 / 2 / 2 NAFBlocks"]
    C -. "Four additive skips" .-> D
    D --> E["RGB residual"]
    A --> F((+))
    E --> F
    F --> G["Clamp to 0–1<br/>Restore source size"]
```

### Video processing and controlled evaluation

```mermaid
flowchart TD
    A["Frames and initial target box"] --> B{"Input treatment"}
    B --> C["Raw"]
    B --> D["Gamma or CLAHE"]
    B --> E["TransEnhanceNet"]
    C --> F["Same OSTrack weights and initialization"]
    D --> F
    E --> F
    F --> G["Template 128 × 128<br/>Search 256 × 256"]
    G --> H["ViT backbone<br/>Score, box and offset heads"]
    H --> I["Kalman filter and dynamic template"]
    I --> J["Trajectory and tracking metrics"]
    E --> K["Contrast masks and connected components"]
    K --> L["Legacy video renderer"]
    I --> L
```

The [controlled comparison](research/tracking.py) uses the existing [OSTrack implementation](tracking/src/models.py) with a labeled first-frame box. The [original video pipeline](pipeline.py) also supports saliency-based initialization, segmentation and combined overlays. No independent detector or segmentation accuracy benchmark is available.

## Dataset and split audit

[Source split](tracking/configs/dataset_split.json) · [Sequence audit](evidence/sequence_audit.csv) · [File hashes and run IDs](evidence/audit.json)

| Partition | Sequences | Listed frames | Flagged invalid | Scored frames |
|---|---:|---:|---:|---:|
| Training | 102 | 34,425 | 123 | — |
| Validation | 18 | 6,388 | 26 | 6,362 |
| Total | 120 | 40,813 | 149 | — |

All 18 evaluated IDs match the validation partition. **Zero sequence IDs overlap** between training and validation. Every validation count reconciles after subtracting flagged frames. Sixteen validation sequences are 1920 × 1080 and two are 2704 × 2028. No independent test split is recorded.

The [legacy paired loader](src/dataset.py) intersects filenames and splits by individual image. Related frames can cross that boundary. Sequence IDs alone cannot rule out duplicate content or establish historical enhancement split membership.

The [image audit](research/audit.py) records file and pixel hashes, decoding errors, missing pairs, dimensions, brightness, contrast, channel imbalance and Laplacian sharpness. A 64-bit difference hash flags near matches within four bits for visual review. The benchmark rejects changed files, shared sequence IDs and exact pixel duplicates across splits.

## Reproduce the analysis

### Without checkpoints or task data

Use Python 3.12 in an isolated environment. Run from the repository root.

```bash
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell users can activate with .venv\Scripts\Activate.ps1
python -m pip install -r requirements-eval.txt
python -m research.verify_archive
python -m pytest tests -q -rs
python -m research.history
python -m research.report
python -m streamlit run dashboard.py
```

| Component | What it produces |
|---|---|
| [Archive verification](research/verify_archive.py) | Checks five source hashes, acceptance decisions, video membership, frame counts, weighted aggregates and both AUC curves. Regenerates the curve figure. |
| [MLflow import](research/history.py) | Two runs tagged `historical-import`, with source JSON, hashes, row order and original epochs. The [enhancement history](checkpoints/training_history.json) contains 40 rows across three epoch spans. The [tracking history](tracking/ostrack_training_history.json) contains 10 rows. |
| [Report generator](research/report.py) | Per-sequence reconciliation and the historical AUC and PSNR figure. Epoch resets remain separate. |
| [Streamlit dashboard](dashboard.py) | Training curves, data quality, original and enhanced previews, metric distributions, low-SSIM examples, tracking conditions and inference profiles when present. |
| [Regression suite](tests/test_research.py) | Dataset validation, preprocessing, metrics, conventional inference, API requests, video jobs, failure recovery and dashboard startup. Trained parity requires `ENHANCER` and `EVAL_IMAGE`. |

MLflow defaults to `runs/mlruns`. Set `MLFLOW_TRACKING_URI` for a trusted alternate store. Each history import creates new run IDs. The original logs remain unchanged.

### With existing images and weights

1. Place images under `data/inputs/{train,val,test}/sequence/frame.png`. For aligned references, mirror the relative paths under `data/targets/`. Flat datasets can use `--mapping sources.csv` with columns `key,sequence,split`. Preserve known assignments. Blank splits use deterministic source-level hashing with nominal 80/10/10 proportions.
2. Run the audit and review `quality.json`, `quality.png`, `matches.csv` and `images.csv`. A newly assigned split cannot prove that a trained model never saw those images.
3. Edit [evaluation.json](evaluation.json). Choose a fresh output directory and the correct partition. Set `weights` to a trusted existing enhancement checkpoint for the deep comparison. Enable `paired` only after confirming reference alignment. Optional LPIPS requires an existing trusted TorchScript metric.

```bash
python -m research.audit data runs/audit
python -m research.bench evaluation.json
python -m research.tracking path/to/imgs path/to/groundtruth_rect.txt checkpoints/best_model_ema.pth tracking/checkpoints/ostrack_best.pth runs/video01
```

| Experiment | Protocol | Outputs |
|---|---|---|
| [Restoration](research/bench.py) | Raw control, gamma 0.6 for brightness, CLAHE on Lab lightness for local contrast, optional single-pass network | Per-image scores, method means, previews, parameter counts, latency and peak PyTorch allocation |
| [Image quality](research/core.py) | UCIQE and [UIQM8](research/uiqm.py) without references. PSNR, SSIM and optional LPIPS on aligned pairs only | The current floating Lab UCIQE implementation differs from the archived unsigned Lab convention. Compare within one protocol. |
| [Tracking](research/tracking.py) | Same ordered frames and first box across four treatments, under clean input, low light, color cast, motion blur, intermittent center masking, noise and reduced contrast | Mean IoU, success at 0.50, precision within 20 px, failures, tracker FPS and end-to-end latency |

Use zero-padded frame names and one `x,y,width,height` row per frame. The controlled comparison excludes initialization and invalid annotations. It includes temporary PNG I/O in end-to-end timing. Compare paired differences by independent sequence. Center masking may miss the target.

### Export and inference profiling

```bash
python -m research.profile runs/profile_cpu --weights checkpoints/best_model_ema.pth --image path/to/frame.png
```

Set `DEVICE=cpu` for PyTorch versus ONNX Runtime or `DEVICE=cuda` for FP32 versus autocast FP16. Use a fresh output directory per run. The [profiler](research/profile.py) records hardware, input and checkpoint hashes, parameter count, median and p95 forward latency, peak CUDA allocation and numerical agreement in JSON and MLflow.

| Setting | Protocol |
|---|---|
| Workload | One real frame resized to 256 × 256, repeated at batch sizes 1 and 4 |
| Timing | Four CPU threads, three warmups, ten measured calls, CUDA synchronization when applicable |
| ONNX | Opset 17, dynamic batch, fixed spatial size. Absolute tolerance 1e-5 and relative tolerance 1e-4 |
| FP16 | Absolute and relative tolerances of 0.002. The CLI fails on a parity mismatch. |

No trained latency, memory, FP16 speedup or ONNX parity result is available. The service uses PyTorch. Quantization awaits representative calibration data and an accuracy budget. Architecture and loss ablations remain future work requiring explicit approval. The evaluation tools do not initiate training.

## Inference service

Start the [FastAPI application](research/api.py) locally or build the [CPU container](Dockerfile).

```bash
python -m uvicorn research.api:app --host 127.0.0.1 --port 8000 --workers 1
```

```bash
docker build -t underwater-eval .
docker run --rm -p 127.0.0.1:8000:8000 underwater-eval
```

| Endpoint | Request or response |
|---|---|
| `GET /health` and `GET /ready` | Process health and available model capabilities |
| `POST /enhance` and `POST /batch` | Multipart `file` or repeated `files`. Returns dimensions and base64 PNGs. |
| `POST /videos` | MP4 upload. Returns a job ID. Add `xywh=10,20,80,60` for tracking. |
| `GET /jobs/{id}` and `GET /jobs/{id}/video` | Job state, optional box trajectory and silent MP4 download |

Choose `method=raw`, `gamma`, `clahe` (default) or `deep`. Configure `ENHANCER` and `TRACKER` with trusted checkpoint paths. Mount weights read-only in Docker. Missing capabilities return HTTP 503. Interactive documentation is available at `/docs`.

The service limits batch requests to eight images and videos to 300 frames. It accepts two outstanding video jobs and retains up to eight jobs locally. Timeouts are cooperative at 30 seconds for images and 120 seconds for video. Use one worker and a private deployment. See [resource limits and operational guidance](RESEARCH.md#api-and-deployment) before exposing the service.

## Original video workflow

The [hackathon CLI](run_pipeline.py) remains available for annotated MP4s, trajectory files and JSON summaries. It supports frame folders, individual videos and batch directories. Use the [original dependencies](requirements.txt) in a separate environment.

```bash
python run_pipeline.py --input path/to/video.mp4 --output_dir results/demo --track_mode both --layout side_by_side --enh_checkpoint checkpoints/best_model_ema.pth --track_checkpoint tracking/checkpoints/ostrack_best.pth
```

The [legacy guide](README_PIPELINE.md) preserves the original command examples and robustness claims. The repository lacks the underlying 1080p timing records, so those figures are excluded from the verified tables above.

## Validation scope

Local checks used Windows, Python 3.12.14 and CPU PyTorch 2.7.1. **15 tests passed and one trained export test skipped.** Test fixtures exercise software behavior only. The host exposed an NVIDIA RTX 4050 Laptop GPU with 6,141 MiB, but no trained GPU benchmark was performed. The Docker engine was unavailable for a container test.

For historical training settings, loss functions, checkpoint provenance limits and experimental caveats, see the [research guide](RESEARCH.md).
