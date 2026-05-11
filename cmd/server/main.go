package main

import (
	"context"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"syscall"
	"time"

	"go-ocr/internal/ocr"
)

func main() {
	cfg := ocr.Config{
		Addr:              getEnv("OCR_ADDR", ":8080"),
		MaxUploadBytes:    int64(getEnvInt("OCR_MAX_UPLOAD_BYTES", 8<<20)),
		WorkerCount:       getEnvInt("OCR_WORKERS", 2),
		RequestTimeout:    time.Duration(getEnvInt("OCR_TIMEOUT_MS", 4500)) * time.Millisecond,
		DefaultScaleWidth: getEnvInt("OCR_SCALE_WIDTH", 1400),
		TesseractBinary:   getEnv("OCR_TESSERACT_BIN", "tesseract"),
		Language:          getEnv("OCR_LANG", "eng"),
	}

	svc, err := ocr.NewService(cfg)
	if err != nil {
		log.Fatalf("init service: %v", err)
	}

	srv := &http.Server{
		Addr:         cfg.Addr,
		Handler:      ocr.NewRouter(cfg, svc),
		ReadTimeout:  5 * time.Second,
		WriteTimeout: 10 * time.Second,
		IdleTimeout:  60 * time.Second,
	}

	go func() {
		log.Printf("go-ocr listening on %s with workers=%d", cfg.Addr, cfg.WorkerCount)
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("server: %v", err)
		}
	}()

	quit := make(chan os.Signal, 1)
	signal.Notify(quit, os.Interrupt, syscall.SIGTERM)
	<-quit

	ctx, cancel := context.WithTimeout(context.Background(), 8*time.Second)
	defer cancel()
	_ = srv.Shutdown(ctx)
}

func getEnv(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func getEnvInt(key string, fallback int) int {
	if v := os.Getenv(key); v != "" {
		i, err := strconv.Atoi(v)
		if err == nil {
			return i
		}
	}
	return fallback
}
