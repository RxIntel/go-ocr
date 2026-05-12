# Pharma OCR Pipeline — Indian CDSCO fields @ 100 img/s

## Architecture

```
Images on disk / S3 / camera feed
         │
         ▼
  ┌─────────────────────────────────┐
  │  Go Pipeline (this repo)        │
  │                                 │
  │  Ingest → [N Workers]           │
  │            ↓                    │
  │          Preprocess             │  ← CLAHE, denoise, deskew, resize
  │            ↓                    │
  │          Batch (8–16 imgs)      │
  │            ↓                    │
  │     gRPC → Triton Server  ←─────┼── GPU
  │            ↓                    │
  │          Field Extraction       │  ← regex, CDSCO schema
  │            ↓                    │
  │       JSONL output / DB         │
  └─────────────────────────────────┘
```

## Why Triton?

Running OCR models inline in Go at 100 img/s is not feasible:
- DBNet (detector): ~15ms/image on CPU → max ~66 img/s single-threaded
- SVTR (recognizer): ~8ms/crop, multiple crops per image
- On GPU with batching: 5–8ms/batch of 8 → **~1000 img/s easily achievable**

Triton handles GPU memory, dynamic batching, and multi-model pipelines.

## Setup: Triton + Models

### 1. Pull Triton
```bash
docker pull nvcr.io/nvidia/tritonserver:24.05-py3
```

### 2. Export PaddleOCR models to ONNX
```bash
pip install paddlepaddle paddleocr paddle2onnx

# Export detector (DBNet)
paddle2onnx \
  --model_dir ./ch_PP-OCRv4_det_infer \
  --model_filename inference.pdmodel \
  --params_filename inference.pdiparams \
  --save_file ./triton_models/dbnet/1/model.onnx \
  --opset_version 11

# Export recognizer (SVTR)
paddle2onnx \
  --model_dir ./ch_PP-OCRv4_rec_infer \
  --model_filename inference.pdmodel \
  --params_filename inference.pdiparams \
  --save_file ./triton_models/svtr/1/model.onnx \
  --opset_version 11
```

### 3. Triton model repository layout
```
triton_models/
├── dbnet/
│   ├── config.pbtxt
│   └── 1/
│       └── model.onnx
└── svtr/
    ├── config.pbtxt
    └── 1/
        └── model.onnx
```

### dbnet/config.pbtxt
```protobuf
name: "dbnet"
backend: "onnxruntime"
max_batch_size: 16

input [{ name: "images" data_type: TYPE_FP32 dims: [3, -1, -1] }]
output [{ name: "output" data_type: TYPE_FP32 dims: [1, -1, -1] }]

dynamic_batching {
  preferred_batch_size: [4, 8, 16]
  max_queue_delay_microseconds: 5000
}
instance_group [{ kind: KIND_GPU count: 1 }]
```

### svtr/config.pbtxt
```protobuf
name: "svtr"
backend: "onnxruntime"
max_batch_size: 64

input [{ name: "x" data_type: TYPE_FP32 dims: [3, 32, 100] }]
output [{ name: "softmax" data_type: TYPE_FP32 dims: [-1, -1] }]

dynamic_batching {
  preferred_batch_size: [16, 32, 64]
  max_queue_delay_microseconds: 3000
}
instance_group [{ kind: KIND_GPU count: 1 }]
```

### 4. Start Triton
```bash
docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v $(pwd)/triton_models:/models \
  nvcr.io/nvidia/tritonserver:24.05-py3 \
  tritonserver --model-repository=/models
```

### 5. Run the Go pipeline
```bash
# Install gocv deps (Ubuntu)
sudo apt-get install libopencv-dev

go mod tidy
go build -o pharma_ocr .

./pharma_ocr \
  --triton localhost:8001 \
  --workers 32 \
  --batch 8 \
  --input ./images \
  --output ./results.jsonl
```

## Throughput Math

| Stage       | Latency  | Bottleneck at 100 img/s |
|-------------|----------|--------------------------|
| Preprocess  | ~2ms/img | Need ≥ 20 goroutines     |
| Detection   | ~5ms/batch of 8 on GPU | ~200 img/s |
| Recognition | ~3ms/batch of 32 crops on GPU | ~500 crops/s |
| Field extract | <0.1ms | not a bottleneck |

**Realistic throughput on a single T4 GPU: 150–300 img/s**

## Output Schema (JSONL)
```json
{
  "id": "img001.jpg",
  "image_path": "./images/img001.jpg",
  "fields": {
    "drug_name": "CROCIN ADVANCE",
    "generic_name": "Paracetamol",
    "composition": ["Paracetamol 500mg IP"],
    "batch_number": "AJD4521",
    "mfg_date": "01/2024",
    "exp_date": "12/2026",
    "manufactured_by": "Haleon India Pvt. Ltd.",
    "license_number": "MH/DRUGS/KD/CA-66",
    "schedule": "H",
    "mrp": "30.00",
    "net_quantity": "15 Tablets",
    "storage_condition": "Store below 25°C in a dry place"
  },
  "confidence_avg": 0.94,
  "latency_ms": 12.4
}
```

## Notes
- `preprocess.go`: depends on `gocv` (OpenCV Go bindings)
- `triton_client.go`: stubs are marked — wire in the real gRPC client from
  `github.com/triton-inference-server/client` when Triton is running
- `fields.go`: pure Go, no deps — regex is tuned to CDSCO Rule 96 label requirements
- Hindi/Devanagari drug names: SVTR with the multilingual PP-OCRv4 weights handles
  these; the charset in `triton_client.go` includes the full Devanagari Unicode block
