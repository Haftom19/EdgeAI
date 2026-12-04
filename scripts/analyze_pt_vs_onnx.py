
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path("/content/drive/MyDrive/EdgeAI")
ARTIFACTS = ROOT / "artifacts"
ONNX_DIR = ARTIFACTS / "onnx"
OUT = ARTIFACTS / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

ACCURACY_JSON = ONNX_DIR / "accuracy_comparison/pt_vs_onnx_accuracy.json"
STANDALONE_ONNX_JSON = ARTIFACTS / "onnx_validation/validation/metrics.json"
BENCHMARK_JSON = ONNX_DIR / "controlled_benchmark_pt_vs_onnx.json"

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def flatten_dict(obj, prefix=""):
    result = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                result.update(flatten_dict(v, key))
            elif isinstance(v, (int, float)):
                result[key.lower()] = float(v)
    return result

def find_model_dict(obj, aliases):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key).lower() in aliases and isinstance(value, dict):
                return value
        for value in obj.values():
            found = find_model_dict(value, aliases)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = find_model_dict(value, aliases)
            if found is not None:
                return found
    return None

def metric_from_flat(flat, names):
    for name in names:
        name = name.lower()
        for key, value in flat.items():
            if key == name or key.endswith("." + name):
                return value
    return None

def extract_accuracy_block(block, model_name):
    flat = flatten_dict(block)
    aliases = {
        "precision": ["precision", "metrics/precision(b)", "mp"],
        "recall": ["recall", "metrics/recall(b)", "mr"],
        "mAP50": ["map50", "mAP50", "metrics/map50(b)"],
        "mAP50_95": [
            "map", "map50_95", "mAP50_95", "mAP50-95",
            "metrics/map50-95(b)"
        ],
    }
    row = {"model": model_name}
    for metric, names in aliases.items():
        value = metric_from_flat(flat, names)
        if value is not None:
            row[metric] = value

    missing = {"precision", "recall", "mAP50", "mAP50_95"} - set(row)
    if missing:
        raise ValueError(
            f"Could not extract {missing} for {model_name}. "
            f"JSON block: {block}"
        )
    return row

# ---- Accuracy: read paired JSON ----
paired = load_json(ACCURACY_JSON)
print("Paired accuracy JSON structure:")
print(json.dumps(paired, indent=2)[:5000])

pt_block = find_model_dict(paired, {"pytorch", "pt", ".pt"})
onnx_block = find_model_dict(paired, {"onnx", ".onnx"})

# Some JSON files use a list of rows or flat top-level metric keys.
if pt_block is None or onnx_block is None:
    if isinstance(paired, list):
        for item in paired:
            if not isinstance(item, dict):
                continue
            model_name = str(item.get("model", "")).lower()
            if model_name in {"pytorch", "pt", ".pt"}:
                pt_block = item
            elif model_name in {"onnx", ".onnx"}:
                onnx_block = item

if pt_block is None or onnx_block is None:
    raise ValueError(
        "Could not identify PyTorch and ONNX metric blocks in "
        f"{ACCURACY_JSON}. Inspect the printed JSON structure and adjust "
        "the model key mapping."
    )

accuracy = pd.DataFrame([
    extract_accuracy_block(pt_block, "PyTorch"),
    extract_accuracy_block(onnx_block, "ONNX"),
])

# ---- Standalone ONNX metrics, for historical comparison only ----
standalone = load_json(STANDALONE_ONNX_JSON)
standalone_flat = flatten_dict(standalone)
standalone_row = {"model": "ONNX standalone (historical)"}

for metric, names in {
    "precision": ["precision"],
    "recall": ["recall"],
    "mAP50": ["map50"],
    "mAP50_95": ["map", "map50_95", "map50-95"],
}.items():
    value = metric_from_flat(standalone_flat, names)
    if value is not None:
        standalone_row[metric] = value

# ---- Performance: read controlled benchmark JSON ----
benchmark = load_json(BENCHMARK_JSON)
print("\nControlled benchmark JSON structure:")
print(json.dumps(benchmark, indent=2)[:5000])

def locate_model_block(obj, model_aliases):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key).lower() in model_aliases and isinstance(value, dict):
                return value
        # Also support rows containing a model field.
        if str(obj.get("model", "")).lower() in model_aliases:
            return obj
        for value in obj.values():
            found = locate_model_block(value, model_aliases)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = locate_model_block(value, model_aliases)
            if found is not None:
                return found
    return None

def get_numeric(block, keys):
    flat = flatten_dict(block)
    for name in keys:
        value = metric_from_flat(flat, [name])
        if value is not None:
            return value
    return None

performance_rows = []
for model, aliases in [
    ("PyTorch", {"pytorch", "pt", ".pt"}),
    ("ONNX", {"onnx", ".onnx"}),
]:
    block = locate_model_block(benchmark, aliases)
    if block is None:
        raise ValueError(
            f"Cannot find benchmark data for {model} in {BENCHMARK_JSON}. "
            "Inspect the printed JSON structure."
        )

    row = {"model": model}
    fields = {
        "preprocess_mean_ms": ["preprocess_mean_ms"],
        "inference_mean_ms": ["inference_mean_ms"],
        "postprocess_mean_ms": ["postprocess_mean_ms"],
        "prediction_call_mean_ms": [
            "prediction_call_mean_ms", "mean_latency_ms"
        ],
        "prediction_call_median_ms": ["prediction_call_median_ms"],
        "prediction_call_p95_ms": ["prediction_call_p95_ms"],
        "approx_single_image_fps": [
            "approx_single_image_fps", "fps", "throughput_fps"
        ],
    }
    for field, keys in fields.items():
        value = get_numeric(block, keys)
        if value is not None:
            row[field] = value

    if "prediction_call_mean_ms" not in row:
        raise ValueError(
            f"Missing prediction_call_mean_ms for {model}. "
            f"Block: {block}"
        )
    if "approx_single_image_fps" not in row:
        row["approx_single_image_fps"] = (
            1000 / row["prediction_call_mean_ms"]
        )
    performance_rows.append(row)

performance = pd.DataFrame(performance_rows)

# ---- Save tables ----
accuracy.to_csv(OUT / "accuracy_comparison.csv", index=False)
performance.to_csv(OUT / "performance_comparison.csv", index=False)

# ---- Accuracy graph ----
metrics = ["precision", "recall", "mAP50", "mAP50_95"]
fig, ax = plt.subplots(figsize=(10, 6))
x = range(len(metrics))
width = 0.36
pt = accuracy[accuracy["model"] == "PyTorch"].iloc[0]
ox = accuracy[accuracy["model"] == "ONNX"].iloc[0]
ax.bar([i-width/2 for i in x], [pt[m] for m in metrics],
       width, label="PyTorch")
ax.bar([i+width/2 for i in x], [ox[m] for m in metrics],
       width, label="ONNX")
ax.set_xticks(list(x))
ax.set_xticklabels(["Precision", "Recall", "mAP50", "mAP50-95"])
ax.set_ylim(0, 1.05)
ax.set_ylabel("Metric value")
ax.set_title("Paired accuracy comparison")
ax.legend()
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "accuracy_comparison.png", dpi=180)
plt.close(fig)

# ---- Mean latency graph ----
labels = performance["model"].tolist()
latencies = performance["prediction_call_mean_ms"].tolist()
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(labels, latencies)
ax.bar_label(bars, fmt="%.2f ms", padding=3)
ax.set_ylabel("Mean prediction-call latency (ms)")
ax.set_title("Controlled prediction pipeline latency")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "latency_comparison.png", dpi=180)
plt.close(fig)

# ---- Stage breakdown ----
stage_fields = [
    ("preprocess_mean_ms", "Preprocessing"),
    ("inference_mean_ms", "Inference"),
    ("postprocess_mean_ms", "Postprocessing"),
]
available = [
    (field, label) for field, label in stage_fields
    if field in performance.columns and performance[field].notna().all()
]
if available:
    fig, ax = plt.subplots(figsize=(8, 5))
    bottom = [0.0] * len(performance)
    for field, label in available:
        values = performance[field].tolist()
        ax.bar(labels, values, bottom=bottom, label=label)
        bottom = [bottom[i] + values[i] for i in range(len(values))]
    ax.set_ylabel("Mean stage time (ms)")
    ax.set_title("Prediction pipeline timing breakdown")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "latency_breakdown.png", dpi=180)
    plt.close(fig)

# ---- Analysis report ----
pt_latency = float(
    performance.loc[performance["model"] == "PyTorch",
                    "prediction_call_mean_ms"].iloc[0]
)
onnx_latency = float(
    performance.loc[performance["model"] == "ONNX",
                    "prediction_call_mean_ms"].iloc[0]
)
latency_change = (onnx_latency / pt_latency - 1) * 100

fps_pt = float(
    performance.loc[performance["model"] == "PyTorch",
                    "approx_single_image_fps"].iloc[0]
)
fps_onnx = float(
    performance.loc[performance["model"] == "ONNX",
                    "approx_single_image_fps"].iloc[0]
)
fps_change = (fps_onnx / fps_pt - 1) * 100

delta = {
    metric: float(ox[metric] - pt[metric]) for metric in metrics
}

report = f"""# PyTorch vs ONNX benchmark report

## Accuracy

{accuracy[["model"] + metrics].to_markdown(index=False, floatfmt=".4f")}

ONNX minus PyTorch:

{pd.DataFrame([delta]).to_markdown(index=False, floatfmt="+.4f")}

### Historical standalone ONNX result

{json.dumps(standalone_row, indent=2)}

The standalone result is historical and must not be treated as a paired
comparison unless the evaluation settings match the paired run.

## Performance

{performance.to_markdown(index=False, floatfmt=".3f")}

- ONNX mean latency change vs PyTorch: **{latency_change:+.1f}%**
- ONNX FPS change vs PyTorch: **{fps_change:+.1f}%**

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
"""

(OUT / "benchmark_report.md").write_text(report, encoding="utf-8")

summary = {
    "accuracy_delta_onnx_minus_pytorch": delta,
    "onnx_latency_change_percent": latency_change,
    "onnx_fps_change_percent": fps_change,
    "paired_accuracy_source": str(ACCURACY_JSON),
    "historical_onnx_source": str(STANDALONE_ONNX_JSON),
    "performance_source": str(BENCHMARK_JSON),
    "output_directory": str(OUT),
}
with open(OUT / "analysis_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\nACCURACY")
print(accuracy[["model"] + metrics].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\nPERFORMANCE")
print(performance.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print(f"\nONNX latency change: {latency_change:+.1f}%")
print(f"ONNX FPS change: {fps_change:+.1f}%")
print(f"\nSaved analysis to: {OUT}")
