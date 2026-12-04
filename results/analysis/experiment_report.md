# YOLO26s MOT20 - Inference Optimization Report
Generated: 2026-11-29T18:48:10Z
GPU: Tesla T4 | TensorRT 11.5.0.63 | PyTorch 2.14.1+cu130 | Ultralytics 8.4.220 | ONNX Runtime 1.30.0 | ModelOpt 0.48.0

**Setup:** 1280x1280, batch 1; accuracy conf 0.001 / IoU 0.5; benchmark conf 0.25, 20 warmup + 5 passes x 43 images;
validation set: 43 images (small - differences under 0.01 mAP are within noise).

## Final comparison
|               |   Precision |   Recall |   mAP50 |   mAP50-95 |   Precision@0.25 |   Recall@0.25 |   F1@0.25 |   Detections/image |   Inference (ms) |   End-to-end (ms) |   End-to-end P95 (ms) |   Model-only FPS |   End-to-end FPS |   File (MB) |
|:--------------|------------:|---------:|--------:|-----------:|-----------------:|--------------:|----------:|-------------------:|-----------------:|------------------:|----------------------:|-----------------:|-----------------:|------------:|
| PyTorch FP32  |      0.9509 |   0.8843 |  0.9404 |     0.6653 |           0.9317 |        0.8963 |    0.9137 |            37.1163 |          33.8581 |           40.4981 |               41.7516 |          29.535  |          24.6925 |       19.43 |
| ONNX FP32     |      0.9509 |   0.8843 |  0.9404 |     0.6653 |           0.9317 |        0.8963 |    0.9137 |            37.1163 |          35.6191 |           42.4943 |               44.6406 |          28.0748 |          23.5326 |       36.87 |
| TensorRT FP32 |      0.9509 |   0.8843 |  0.9404 |     0.6653 |           0.9317 |        0.8963 |    0.9137 |            37.1163 |          29.3152 |           35.5503 |               37.1089 |          34.112  |          28.1292 |      378.7  |
| TensorRT FP16 |      0.9496 |   0.8859 |  0.9406 |     0.6647 |           0.9322 |        0.8957 |    0.9136 |            37.0698 |          10.1409 |           16.4528 |               19.2646 |          98.611  |          60.7799 |      280.54 |
| TensorRT INT8 |      0.9538 |   0.8839 |  0.9523 |     0.6624 |           0.9259 |        0.9036 |    0.9146 |            37.6512 |           5.6274 |           11.2996 |               12.9332 |         177.701  |          88.4986 |      109.06 |

## Speed-ups
|               |   Inference speed-up vs PyTorch (x) |   Inference speed-up vs TRT FP32 (x) |   End-to-end speed-up vs PyTorch (x) |   End-to-end speed-up vs TRT FP32 (x) |   File size vs PyTorch (x) |
|:--------------|------------------------------------:|-------------------------------------:|-------------------------------------:|--------------------------------------:|---------------------------:|
| PyTorch FP32  |                                1    |                                 0.87 |                                 1    |                                  0.88 |                       1    |
| ONNX FP32     |                                0.95 |                                 0.82 |                                 0.95 |                                  0.84 |                       1.9  |
| TensorRT FP32 |                                1.15 |                                 1    |                                 1.14 |                                  1    |                      19.49 |
| TensorRT FP16 |                                3.34 |                                 2.89 |                                 2.46 |                                  2.16 |                      14.44 |
| TensorRT INT8 |                                6.02 |                                 5.21 |                                 3.58 |                                  3.15 |                       5.61 |

**Fastest format within accuracy tolerance:** TensorRT INT8

Charts: `comparison.png`. Raw per-format results: `results/formats/*.json`.
