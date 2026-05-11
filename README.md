# go-ocr

Low-resource, high-speed Golang OCR microservice optimized for simple deployment and predictable CPU/memory usage.

## Highlights

- **Small footprint:** no in-process OCR model; shells out to local `tesseract` binary.
- **Fast under load:** bounded worker pool avoids overcommitting CPU/memory.
- **Reliable latency:** per-request timeout and max upload size.
- **Simple API:** single OCR endpoint with JSON output.

## API

### `POST /v1/ocr`

Multipart form:
- `image`: PNG or JPEG file.

Response:
```json
{
  "text": "detected text",
  "latency_ms": 112,
  "language": "eng",
  "engine": "tesseract",
  "truncated": false,
  "characters": 13
}
```

### `GET /healthz`
Returns `ok`.

## Run

Requirements:
- Go 1.22+
- `tesseract` installed and available in `PATH`

```bash
go mod tidy
go run ./cmd/server
```

## Environment variables

- `OCR_ADDR` (default `:8080`)
- `OCR_MAX_UPLOAD_BYTES` (default `8388608`)
- `OCR_WORKERS` (default `2`)
- `OCR_TIMEOUT_MS` (default `4500`)
- `OCR_SCALE_WIDTH` (default `1400`)
- `OCR_LANG` (default `eng`)
- `OCR_TESSERACT_BIN` (default `tesseract`)

## Example request

```bash
curl -s -X POST http://localhost:8080/v1/ocr \
  -F "image=@sample.png"
```
