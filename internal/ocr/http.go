package ocr

import (
	"encoding/json"
	"net/http"
	"strings"
	"time"
)

type OCRResponse struct {
	Text       string `json:"text"`
	LatencyMS  int64  `json:"latency_ms"`
	Language   string `json:"language"`
	Engine     string `json:"engine"`
	RequestID  string `json:"request_id,omitempty"`
	Truncated  bool   `json:"truncated"`
	Characters int    `json:"characters"`
}

func NewRouter(cfg Config, svc *Service) http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	})

	mux.HandleFunc("/v1/ocr", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}

		r.Body = http.MaxBytesReader(w, r.Body, cfg.MaxUploadBytes)
		if err := r.ParseMultipartForm(cfg.MaxUploadBytes); err != nil {
			http.Error(w, "invalid multipart payload", http.StatusBadRequest)
			return
		}

		file, hdr, err := r.FormFile("image")
		if err != nil {
			http.Error(w, "missing image form file", http.StatusBadRequest)
			return
		}
		defer file.Close()

		text, latency, err := svc.OCR(r.Context(), file, hdr.Header.Get("Content-Type"))
		if err != nil {
			http.Error(w, err.Error(), http.StatusUnprocessableEntity)
			return
		}

		resp := OCRResponse{
			Text:       text,
			LatencyMS:  latency.Milliseconds(),
			Language:   cfg.Language,
			Engine:     "tesseract",
			Characters: len([]rune(text)),
			Truncated:  false,
		}

		if limit := 10000; resp.Characters > limit {
			resp.Text = string([]rune(resp.Text)[:limit])
			resp.Truncated = true
			resp.Characters = limit
		}

		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Cache-Control", "no-store")
		_ = json.NewEncoder(w).Encode(resp)
	})

	return withMiddleware(mux)
}

func withMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Server", "go-ocr")
		if strings.HasPrefix(r.URL.Path, "/v1/") {
			w.Header().Set("Content-Type", "application/json")
		}
		start := time.Now()
		next.ServeHTTP(w, r)
		_ = start
	})
}
