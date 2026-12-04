# PyTorch vs ONNX benchmark report

## Accuracy

| model   |   precision |   recall |   mAP50 |   mAP50_95 |
|:--------|------------:|---------:|--------:|-----------:|
| PyTorch |      0.9587 |   0.8770 |  0.9400 |     0.6667 |
| ONNX    |      0.9509 |   0.8843 |  0.9448 |     0.6676 |

ONNX minus PyTorch:

|   precision |   recall |   mAP50 |   mAP50_95 |
|------------:|---------:|--------:|-----------:|
|     -0.0079 |  +0.0072 | +0.0048 |    +0.0009 |

### Historical standalone ONNX result

{
  "model": "ONNX standalone (historical)",
  "precision": 0.9508554221448002,
  "recall": 0.8842676311030742,
  "mAP50": 0.8909837088802013,
  "mAP50_95": 0.6453620414835983
}

The standalone result is historical and must not be treated as a paired
comparison unless the evaluation settings match the paired run.

## Performance

| model   |   preprocess_mean_ms |   inference_mean_ms |   postprocess_mean_ms |   prediction_call_mean_ms |   prediction_call_median_ms |   prediction_call_p95_ms |   approx_single_image_fps |
|:--------|---------------------:|--------------------:|----------------------:|--------------------------:|----------------------------:|-------------------------:|--------------------------:|
| PyTorch |                4.414 |              17.207 |                 1.300 |                    23.320 |                      23.255 |                   24.650 |                    42.882 |
| ONNX    |                6.651 |              31.892 |                 1.801 |                    40.888 |                      40.757 |                   42.580 |                    24.457 |

- ONNX mean latency change vs PyTorch: **+75.3%**
- ONNX FPS change vs PyTorch: **-43.0%**

Lower latency is better; higher FPS is better. The latency here represents
the measured prediction-call pipeline, not complete camera-to-display latency.

## Benchmark configuration caution

Check the benchmark metadata or notebook cell to confirm the confidence
threshold. Previously discussed controlled timings used `conf=0.25`.
If the required controlled configuration is `conf=0.001`, rerun the benchmark
with that threshold before treating these timings as final.

## Output files

- accuracy_comparison.csv
- performance_comparison.csv
- accuracy_comparison.png
- latency_comparison.png
- latency_breakdown.png (when stage timings are present)
- benchmark_report.md
- analysis_summary.json
