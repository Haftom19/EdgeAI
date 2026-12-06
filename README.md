# YOLO26s Edge AI Inference Optimization and INT8 Quantization (MOT20)

A reproducible Edge AI inference optimization experiment for a fine-tuned **YOLO26s pedestrian detector**. Five deployment formats are compared under the same evaluation and benchmark conditions:

**PyTorch FP32 → ONNX FP32 → TensorRT FP32 → TensorRT FP16 → TensorRT INT8**

The objective is to measure the trade-off between detection accuracy, inference latency, throughput, GPU memory use, and artifact size, then identify the fastest format within the project's accuracy tolerance.

## Run the pipeline

The notebook is the executable entry point for this project: [Open `YOLO26_Edge_AI.ipynb`](NoteBooks/YOLO26_Edge_AI.ipynb).

1. Open the notebook in Google Colab and select a GPU runtime.
2. Make the MOT20 dataset and trained checkpoint available at the paths described below.
3. Run the notebook sections in order. Results are written to `results/` and `artifacts/`.

---

## 1. Project highlights

- Exported the trained PyTorch model to ONNX and TensorRT deployment formats.
- Applied NVIDIA ModelOpt post-training quantization (PTQ) to create an explicit Q/DQ INT8 ONNX graph.
- Built a strongly typed TensorRT INT8 engine from the Q/DQ graph.
- Evaluated all five formats on the same 43-image MOT20 validation set.
- Benchmarked at **1280 × 1280, batch size 1** on an NVIDIA Tesla T4.
- Reported model-only FPS separately from end-to-end FPS.

**Best measured result:** TensorRT INT8 reached **177.70 model FPS** and **88.50 end-to-end FPS**, with **11.30 ms mean end-to-end latency**. Its mAP50-95 was 0.6624 versus 0.6653 for PyTorch FP32 (a difference of -0.0029). It remained within the experiment's 0.010 mAP50-95 tolerance and deployment-recall tolerance.

> **Scope:** These results come from 43 validation images on a Google Colab Tesla T4. They are not a performance claim for an embedded target device or a production deployment.

## 2. Hardware and software environment

The notebook records the runtime versions in `results/logs/environment.json`.

| Component | Benchmark setup |
|---|---|
| GPU | NVIDIA Tesla T4 |
| TensorRT | 11.5.0.63 |
| Input resolution | 1280 × 1280 |
| Batch size | 1 |
| Validation images | 43 |
| Warm-up | 20 predictions per format |
| Timed benchmark | 5 passes |

Python, CUDA, PyTorch, Ultralytics, ONNX, ONNX Runtime, and ModelOpt versions are recorded at runtime. Use the generated environment report for the exact versions associated with a particular run.

## 3. Model and dataset

- **Model:** fine-tuned YOLO26s pedestrian detector
- **Dataset:** MOT20
- **Task:** single-class pedestrian detection
- **Validation split:** 43 images
- **INT8 calibration:** 200 images selected from the MOT20 training split
- **Input:** 1280 × 1280, batch 1

The dataset is not included. The notebook expects its YAML at:

```text
/content/drive/MyDrive/MOT20_project/Data/mot20_yolo/data.yaml
```

The trained checkpoint is expected at:

```text
/content/drive/MyDrive/EdgeAI/models/best.pt
```

Calibration images are selected from the training split, not the validation split. The notebook saves a manifest of selected images and checks for calibration/validation overlap.

## 4. Optimization pipeline

```mermaid
flowchart TD
    A["YOLO26s checkpoint<br/>PyTorch FP32"] --> B["ONNX FP32"]
    B --> C["TensorRT FP32 engine"]
    B --> D["ModelOpt autocast<br/>ONNX FP16"]
    D --> E["TensorRT FP16 engine"]
    B --> F["ModelOpt PTQ<br/>200 MOT20 training images"]
    F --> G["ONNX INT8 with explicit Q/DQ"]
    G --> H["Strongly typed TensorRT INT8 engine"]
    C --> I["Artifact verification"]
    E --> I
    H --> I
    I --> J["Controlled accuracy evaluation"]
    J --> K["Performance benchmarking"]
    K --> L["Comparison tables and report"]
```

### 4.1 PyTorch FP32 baseline

Loads the fine-tuned `best.pt` checkpoint and runs a sanity prediction. This confirms that the source model works; the controlled accuracy evaluation is performed later.

### 4.2 ONNX FP32

Exports the checkpoint to a static ONNX graph at 1280 × 1280, batch 1, with graph simplification. The notebook records export metadata and checks that ONNX Runtime uses `CUDAExecutionProvider`.

### 4.3 TensorRT FP32

Builds the baseline TensorRT FP32 engine from the FP32 ONNX graph and records build information.

### 4.4 TensorRT FP16

NVIDIA ModelOpt ONNX autocast converts eligible nodes from the FP32 ONNX graph to FP16. Nodes that require a higher-precision path are retained as appropriate. TensorRT builds a strongly typed engine from the FP16 ONNX graph.

### 4.5 TensorRT INT8

The INT8 path uses NVIDIA ModelOpt post-training quantization:

1. Start from the FP32 ONNX model.
2. Select 200 images from the MOT20 training split using a fixed random seed.
3. Apply YOLO-compatible letterbox preprocessing.
4. Run entropy-based calibration.
5. Export an ONNX graph with explicit QuantizeLinear/DequantizeLinear (Q/DQ) nodes.
6. Verify the Q/DQ graph and calibration/validation separation.
7. Build a strongly typed TensorRT engine from the Q/DQ ONNX graph.

TensorRT does **not** perform a second calibration pass during the INT8 engine build. The explicit Q/DQ nodes define the quantization path.

## 5. Validation methodology

All five formats are evaluated using the same validation images and input dimensions.

| Setting | Value |
|---|---:|
| Image size | 1280 × 1280 |
| Batch size | 1 |
| mAP confidence threshold | 0.001 |
| IoU threshold | 0.50 |
| Maximum detections | 300 |
| Deployment confidence threshold | 0.25 |
| Accuracy tolerance | 0.010 mAP50-95 |

Two accuracy views are reported:

- **mAP view:** confidence 0.001 and IoU 0.50, to evaluate the precision-recall curve.
- **Deployment view:** precision, recall, F1, and detections per image at confidence 0.25.

The experiment flags a drop greater than 0.010 in mAP50-95 or deployment recall@0.25 relative to PyTorch FP32 as outside the selected tolerance. The validation set is small, so small metric differences should not be over-interpreted.

## 6. Performance benchmarking methodology

The notebook uses:
- 20 warm-up predictions, excluded from timing.
- 5 timed passes over the 43 validation images.
- Fixed 1280 × 1280 inputs and batch size 1.
- CUDA synchronization around timed inference calls.
- The same pre-letterboxed inputs for each model format.

Reported metrics:
- Preprocessing, inference, and postprocessing latency
- End-to-end latency: mean, median, and P95
- Model-only FPS and end-to-end FPS
- GPU memory used and artifact file size

**Model-only FPS** measures the model inference stage. **End-to-end FPS** includes the complete measured pipeline and is the more representative figure for the application-level comparison. P99 is not reported.

## 7. Experimental results

### 7.1 Accuracy and deployment results

| Format | Precision | Recall | mAP50 | mAP50-95 | Recall@0.25 |
|---|---:|---:|---:|---:|---:|
| PyTorch FP32 | 0.9509 | 0.8843 | 0.9404 | 0.6653 | 0.896 |
| ONNX FP32 | 0.9509 | 0.8843 | 0.9404 | 0.6653 | 0.896 |
| TensorRT FP32 | 0.9509 | 0.8843 | 0.9404 | 0.6653 | 0.896 |
| TensorRT FP16 | 0.9496 | 0.8859 | 0.9406 | 0.6647 | 0.896 |
| TensorRT INT8 | 0.9538 | 0.8839 | 0.9523 | 0.6624 | 0.904 |

### 7.2 Performance results

| Format | Inference (ms) | End-to-end mean (ms) | End-to-end P95 (ms) | Model FPS | End-to-end FPS | GPU used (MB) | File (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | 33.86 | 40.50 | 41.75 | 29.54 | 24.69 | 1407 | 19.43 |
| ONNX FP32 | 35.62 | 42.49 | 44.64 | 28.07 | 23.53 | 2285 | 36.87 |
| TensorRT FP32 | 29.32 | 35.55 | 37.11 | 34.11 | 28.13 | 1777 | 378.70 |
| TensorRT FP16 | 10.14 | 16.45 | 19.26 | 98.61 | 60.78 | 1609 | 280.54 |
| TensorRT INT8 | 5.63 | 11.30 | 12.93 | 177.70 | 88.50 | 1413 | 109.06 |

### 7.3 Main performance comparison

| Comparison | Result |
|---|---:|
| INT8 inference speed-up vs PyTorch FP32 | 6.02× |
| INT8 inference speed-up vs TensorRT FP32 | 5.21× |
| INT8 end-to-end speed-up vs PyTorch FP32 | 3.58× |
| INT8 end-to-end speed-up vs TensorRT FP32 | 3.15× |
| INT8 artifact size vs PyTorch checkpoint | 5.61× |

The TensorRT FP32 engine is larger than the source checkpoint in this experiment. Engine file size should be considered separately from runtime memory use and inference speed.

### 7.4 Benchmark visualization

The notebook generates the comparison chart from the saved evaluation results:

![Accuracy, latency, speed-versus-accuracy, and artifact-size comparison](results/analysis/comparison.png)

## 8. Findings and engineering decision

For this experiment, **TensorRT INT8 is the fastest format within the selected accuracy tolerance**:

- Highest measured model-only and end-to-end throughput.
- Mean end-to-end latency of 11.30 ms.
- mAP50-95 is 0.0029 below the PyTorch FP32 baseline, within the selected 0.010 tolerance.
- Deployment recall@0.25 is 0.904, compared with 0.896 for the baseline.

This makes TensorRT INT8 the best measured option under this notebook's configuration and tolerance. The conclusion is limited to the tested validation set and Tesla T4 environment.

## 9. Repository structure and generated artifacts

The folders and filenames below follow the paths created or written by the notebook.

```text
YOLO26-Edge-AI/
├── README.md
├── notebooks/
│   └── YOLO26_Edge_AI.ipynb
├── models/
│   └── best.pt
├── artifacts/
│   ├── onnx/
│   │   ├── best.onnx
│   │   ├── best_fp16.onnx
│   │   ├── best_int8.onnx
│   │   └── export_metadata.json
│   ├── tensorrt/
│   │   ├── best_fp32.engine
│   │   ├── best_fp16.engine
│   │   └── best_int8.engine
│   └── calibration/
│       ├── calibration_images.txt
│       └── calibration_metadata.json
└── results/
    ├── formats/
    │   ├── pytorch.json
    │   ├── onnx.json
    │   ├── trt_fp32.json
    │   ├── trt_fp16.json
    │   ├── trt_int8.json
    │   └── _builds.json
    ├── analysis/
    │   ├── artifact_check.csv
    │   ├── accuracy.csv
    │   ├── deployment_pr.csv
    │   ├── performance.csv
    │   ├── speedups.csv
    │   ├── final_comparison.csv
    │   ├── experiment_summary.json
    │   ├── experiment_report.md
    │   └── comparison.png
    └── logs/
        └── environment.json
```

The checkpoint and exported models are produced or supplied by the experiment; they are not included automatically in this documentation package. Large model files and TensorRT engines can be distributed separately. TensorRT engines depend on the GPU architecture, software stack, and TensorRT version, so retain their build/environment metadata.

## 10. Reproducing the experiment

1. Open `notebooks/YOLO26_Edge_AI.ipynb` in Google Colab.
2. Select a GPU runtime.
3. Make the MOT20 dataset available at the path configured in notebook Section 02.
4. Place the trained checkpoint at `EdgeAI/models/best.pt`.
5. Run the dependency installation cell in Section 01.
6. Restart the runtime once, as instructed by the notebook.
7. Execute Sections 02–15 in order.
8. Inspect `results/analysis/experiment_report.md` and the generated CSV/JSON outputs.

The notebook root is `/content/drive/MyDrive/EdgeAI`. It creates the `models`, `artifacts`, and `results` directories and their required subdirectories. The dataset remains outside this project root at `/content/drive/MyDrive/MOT20_project/Data/mot20_yolo/`.

The notebook is the executable source of truth. This repository does not currently provide separate standalone Python scripts for each pipeline stage.

## 11. Limitations and future work

- The validation set contains 43 images; a larger evaluation set is needed for stronger statistical confidence.
- Performance was measured on a Google Colab NVIDIA Tesla T4, not the final embedded deployment target.
- The benchmark uses five timed passes. P95 is reported, but P99 is not.
- TensorRT engine portability is limited by GPU architecture, TensorRT version, and build environment.
- Sustained-load behavior, power consumption, thermal throttling, and target-device memory constraints have not been established.

**Next steps:** validate the selected engine on the intended edge hardware, run longer benchmark sessions, and measure power, thermal behavior, and sustained throughput.

---

## License and dataset

Add the applicable license for your code and model artifacts before public distribution. MOT20 is an external dataset; users must obtain it separately and comply with its terms of use.
