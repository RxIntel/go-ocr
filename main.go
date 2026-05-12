package main

import (
	"context"
	"flag"
	"log"
	"os"
	"os/signal"
	"syscall"
	"time"
)

func main() {
	var (
		tritonAddr  = flag.String("triton", "localhost:8001", "Triton gRPC address")
		workers     = flag.Int("workers", 32, "parallel preprocessing workers")
		batchSize   = flag.Int("batch", 8, "inference batch size")
		inputDir    = flag.String("input", "./images", "directory to watch for images")
		outputFile  = flag.String("output", "./results.jsonl", "JSONL output file")
		debugMode   = flag.Bool("debug", false, "save preprocessed images")
	)
	flag.Parse()

	cfg := Config{
		TritonAddr: *tritonAddr,
		Workers:    *workers,
		BatchSize:  *batchSize,
		InputDir:   *inputDir,
		OutputFile: *outputFile,
		Debug:      *debugMode,
	}

	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()

	pipeline, err := NewPipeline(cfg)
	if err != nil {
		log.Fatalf("failed to init pipeline: %v", err)
	}
	defer pipeline.Close()

	log.Printf("Pipeline ready — workers=%d batch=%d triton=%s", cfg.Workers, cfg.BatchSize, cfg.TritonAddr)

	if err := pipeline.Run(ctx); err != nil && err != context.Canceled {
		log.Fatalf("pipeline error: %v", err)
	}
}

// ─── Config ──────────────────────────────────────────────────────────────────

type Config struct {
	TritonAddr string
	Workers    int
	BatchSize  int
	InputDir   string
	OutputFile string
	Debug      bool
}

// ─── Timing helper ───────────────────────────────────────────────────────────

type Timer struct{ start time.Time }

func NewTimer() Timer            { return Timer{time.Now()} }
func (t Timer) Ms() float64      { return float64(time.Since(t.start).Microseconds()) / 1000.0 }
