# Underwater restoration and tracking | Evaluation guide

## What the archive supports

The question is whether restoring a low-light frame helps the same tracker keep a target in view. The available files support an audit of prior results. They cannot establish the effect of enhancement on tracking.

Base revision `517537a9b363a043cf7a626f574c31eec3eeb27e` includes two histories, two evaluation summaries and a video split file. It contains no task images, per-frame labels or trained weights. The original paths point to a separate Linux workspace. The new commands never start training. No existing model, checkpoint, training script or historical JSON was changed.

![Archived curves and sequence results](evidence/historical.png)

| Historical source | Evidence | Scope |
|---|---|---|
| evaluation_results.json | PSNR 26.6688 dB, SSIM 0.91337, LPIPS 0.16209, UCIQE 0.47044 | 560 reported samples. LPIPS exceeded the 0.095 maximum. Other targets passed. The thresholds are acceptance criteria, not measured baseline models. |
| tracking/evaluation_results/ostrack_eval_metrics.json | Success AUC 0.57224, normalized precision AUC 0.65390, precision at 20 px 0.43823 | 6,362 scored frames in 18 videos. Input treatment is unverified. |
| tracking/configs/dataset_split.json | 102 train and 18 validation sequences, zero shared identifiers | 34,425 training and 6,388 validation frames. No independent test partition recorded. |
| checkpoints/training_history.json | 40 rows in contiguous epoch spans 1–20, 1–10, 1–10 | Epoch resets are preserved. The logs do not establish three independent runs. |
| tracking/ostrack_training_history.json | 10 records from epoch 2 through 20 | Only recorded checkpoints in time are plotted. |

**New analysis of existing records.** All 18 scored identifiers match validation. All video frame counts reconcile after subtracting invalid frames. Video_0059 accounts for the entire gap of 26 (380 listed, 354 scored). Training metadata flags 123 more. The frame-weighted average of stored success AUC values is 0.5722365, matching the aggregate. Equal weighting across videos gives 0.5796231. The lowest archived AUC is 0.19714 for Part1_7/Video_0045. Video_0059 has four failure episodes. No visual cause can be assigned without the frames. See [per-sequence audit](evidence/sequence_audit.csv) and [source hashes](evidence/audit.json).

| Fresh evaluation | State |
|---|---|
| Raw, gamma 0.6 and CLAHE | Exercised on unit fixtures only. No dataset scores available. |
| Trained TransEnhanceNet, OSTrack and robustness comparisons | Blocked by missing weights, images and annotations. |
| ONNX Runtime, FP16, latency, VRAM and batch scaling | No trained measurements. Host exposes an RTX 4050 Laptop GPU with 6,141 MiB. Tests used CPU PyTorch on Windows and Python 3.12.14. |
| Retraining, architecture or loss ablations | Future research requiring explicit approval. No ablation results. |
| Quantization | Deferred pending representative calibration data and an accuracy budget. No optimized model promoted. |

## Architecture audit

```mermaid
flowchart LR
 A[RGB frame] --> B[256 x 256 bilinear]
 B --> C[32 channel intro]
 C --> D[NAF encoders 2/2/4/8]
 D --> E[Upsampling decoders 2/2/2/2]
 D -->|additive skips| E
 E --> F[Residual RGB + input and clamp]
 F --> G[Source resolution]
 G --> H[OSTrack template 128 and search 256]
 H --> I[ViT and dense score, box and offset heads]
 I --> J[Kalman and dynamic template]
 G --> K[Legacy contrast masks and connected components]
```

The enhancement network uses gated convolutions, per-pixel channel normalization and simplified channel attention. The ViT is in OSTrack. The legacy tracker uses an initial region or saliency heuristic, without a separately validated general detector. The tracking package also contains SiamRPN. The evaluation adapter uses the existing OSTrack evaluator and Kalman option. The original segmentation and combined rendering remain in pipeline.py and run_pipeline.py.

The old loader intersects filenames, resizes paired RGB inputs and shuffles individual names. The evaluation defaults include seed 42, a 10% holdout and flip averaging. Original training code includes EMA, scheduled learning rates and L1, SSIM, color, gradient and VGG loss options. Logs include changing loss weights. Exact checkpoint lineage, preprocessing flags, split identity and training hardware cannot be inferred from filenames. The new comparison uses single-pass inference. Its values should be compared within the same run.

## Local setup and verification

From the repository root, create a Python 3.12 virtual environment and activate it. Direct dependency versions are in requirements-eval.txt. Use an appropriate PyTorch 2.7.1 and torchvision 0.22.1 wheel pair for CPU or CUDA. Keep the original hackathon environment separate.

```sh
python -m pip install -r requirements-eval.txt
python -m pytest tests -q -rs
python -m research.history
python -m research.report
python -m streamlit run dashboard.py
```

The test suite passed 15 checks locally. One trained parity test skips unless ENHANCER and EVAL_IMAGE are set. Tests use small deterministic arrays and a three-frame codec fixture. No fixture is benchmark evidence. On Windows use a short writable TEMP and TMP if MLflow hits a path limit.

The history command creates two MLflow runs tagged historical-import, records numeric fields by row index, retains epoch as a metric and attaches the genuine source JSON. Each import creates fresh IDs. CSVs retain nested fields. The default store is runs/mlruns. Set MLFLOW_TRACKING_URI to use another trusted store. Evaluation and tracking runs use separate origin tags. The dashboard reads local CSVs and JSON. Portable archives omit the machine-specific MLflow store. Re-import to populate it.

## Audit and benchmark

Use existing data under data/inputs/{train,val,test}/sequence/frame.png and optional data/targets with matching relative paths. For flat folders use --mapping sources.csv with columns key,sequence,split. Supply the true source identifier for every relative key. Preserve known splits. Blank splits use a stable SHA-256 bucket for the whole sequence (seed 42, nominal 80/10/10). A newly generated split cannot certify a held-out set for previously trained weights. Do not claim generalization without historical membership evidence.

```sh
python -m research.audit data runs/audit
python -m research.bench evaluation.json
```

Review quality.json, images.csv, resolutions.csv, quality.png and matches.csv before evaluation. The audit includes file and pixel hashes, dimensions, grayscale mean and standard deviation, RGB channel mean spread as a color-cast proxy and Laplacian variance as a sharpness proxy. A 64-bit difference hash within four bits flags candidates. Inspect visually, especially low-texture images. Near matches can be false positives. Highly repetitive data can produce quadratic candidate counts. The benchmark rejects changed files, shared sequence IDs and exact cross-split pixel duplicates.

Set a new output folder per run. Null weights selects conventional methods only. Set weights to the existing enhancement checkpoint to include deep inference. Set paired to true only for verified aligned targets. Equal dimensions and names cannot establish alignment. Optional lpips_script must be a trusted, existing TorchScript distance metric accepting two NCHW RGB tensors in [-1,1] and returning one scalar. Record its backbone and training source alongside the run. No metric network downloads automatically.

Gamma tests brightness alone. CLAHE limits local contrast expansion on Lab L (clip 2, grid 8 by 8). RGB PSNR and SSIM use 8-bit values. Exact matches yield infinite PSNR. UCIQE uses floating Lab, chroma spread and 99th–1st luminance range scaled by 100, plus mean saturation. Legacy src/metrics.py uses offset unsigned Lab channels and different tails. Avoid comparing these scales. UIQM8 uses trimmed opponent means, Sobel EME and log contrast in full 8 by 8 tiles. It skips smaller images. Neither proxy establishes perceptual fidelity.

Each row reports median and p95 wall time over 10 calls after three warmups, batch one, four CPU threads, with CUDA synchronization when applicable. Timing includes in-memory enhancement and transfers, excludes decoding, quality metrics and file writes. Raw returns the original array. Peak PyTorch allocation includes resident weights. means.csv averages per-image statistics. Review paired per-image deltas and aggregate by independent source before making claims.

## Tracking and export when original assets become available

```sh
python -m research.tracking path/to/imgs path/to/groundtruth_rect.txt checkpoints/best_model_ema.pth tracking/checkpoints/ostrack_best.pth runs/video01
python -m research.profile runs/profile_cpu --weights checkpoints/best_model_ema.pth --image path/to/frame.png
```

Tracking expects lexically ordered, zero-padded frames and one xywh row per frame with a valid first box. Use zero-size boxes for invalid annotations. Run separately for each held-out video. Four inputs share identical initial boxes and seven conditions. Perturbations include brightness times 0.35, RGB factors 0.45/1/1.1, horizontal 11-pixel blur, intermittent center masking, seeded Gaussian noise and 45% contrast. Masking may miss the target. The adapter excludes initialization and invalid annotations, reports mean IoU, success at 0.5, precision within 20 pixels and entries into IoU at most 0.0001. The archived evaluator includes initialization and averages success across 51 thresholds. Tracker FPS includes decoding staged PNGs. End-to-end milliseconds per frame include stress and temporary file I/O. Sequence timings are single passes without warmup.

Set DEVICE=cpu for ONNX opset 17 with dynamic batch and fixed 256 square inputs. The export copy fixes LayerNorm channel counts for tracing. A real frame repeats at batch 1 and 4. CPU parity requires atol 1e-5 and rtol 1e-4. Set DEVICE=cuda with a CUDA build and a fresh folder for FP32 versus autocast FP16 (both tolerances 0.002). Timings cover forward execution on prepared tensors. The CLI exits unsuccessfully on failed parity. Treat all exports as experimental until verified across representative inputs. The API uses PyTorch only.

## API and deployment

```sh
python -m uvicorn research.api:app --host 127.0.0.1 --port 8000 --workers 1
docker build -t underwater-eval .
docker run --rm -p 127.0.0.1:8000:8000 underwater-eval
```

Use /docs for interactive requests. GET /health checks liveness and GET /ready lists capabilities. POST /enhance accepts file, POST /batch accepts repeated files, and POST /videos accepts an MP4 file. Query method accepts raw, gamma, clahe or deep. Add xywh=10,20,80,60 for first-frame tracking. The returned job id addresses GET /jobs/{id} and /jobs/{id}/video. Images are base64 PNGs. Videos return silent MP4 with separate tracking coordinates. Configure ENHANCER and TRACKER as trusted existing checkpoint paths, mounted read-only in Docker. Absent capabilities return 503. Strict weights-only loading uses the meta device and assigns supplied tensors. Incompatible configured checkpoints fail startup.

Use one worker. Fixed bodies are capped at 41 MB, images at 8 MB and 4 MP each, batches at 8 images, 16 MB and 8 MP total. Videos allow 40 MB, 300 even-sized frames up to 2,073,600 pixels each and 1–120 FPS. At most two video jobs are outstanding. Eight recent jobs are retained locally until eviction or process exit. Timeouts are cooperative (30 seconds for images, 120 for video). Native decoder or inference calls can overrun them. Use a private network, authenticated proxy, isolated workers, disk quotas and hard process time limits before public use. Jobs are ephemeral. The Docker daemon was unavailable locally.

## Resume bullets

- Audited 120 video sequences spanning 40,813 listed frames, verified zero train/validation identifier overlap and reconciled all 26 excluded validation frames.
- Imported 50 genuine training records into two MLflow runs and preserved three enhancement log segments across two epoch resets.
- Recomputed frame-weighted tracking success AUC of 0.57224 from 18 archived video summaries and verified 15 automated checks for the evaluation and inference service.
