package main

import (
	"bufio"
	"context"
	"encoding/json"
	"log"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"
)

// ─── Job / Result ─────────────────────────────────────────────────────────────

type Job struct {
	ID        string
	ImagePath string
	EnqueuedAt time.Time
}

type OCRResult struct {
	ID          string            `json:"id"`
	ImagePath   string            `json:"image_path"`
	RawText     []string          `json:"raw_text"`
	Fields      PharmaFields      `json:"fields"`
	ConfidenceAvg float64         `json:"confidence_avg"`
	LatencyMs   float64           `json:"latency_ms"`
	Error       string            `json:"error,omitempty"`
}

// ─── Pipeline ─────────────────────────────────────────────────────────────────

type Pipeline struct {
	cfg       Config
	client    *TritonClient
	extractor *FieldExtractor
	jobCh     chan Job
	batchCh   chan []PreparedImage
	resultCh  chan OCRResult
	wg        sync.WaitGroup

	// metrics
	processed atomic.Int64
	errors    atomic.Int64
	startTime time.Time
}

func NewPipeline(cfg Config) (*Pipeline, error) {
	client, err := NewTritonClient(cfg.TritonAddr)
	if err != nil {
		return nil, err
	}

	return &Pipeline{
		cfg:       cfg,
		client:    client,
		extractor: NewFieldExtractor(),
		jobCh:     make(chan Job, cfg.Workers*4),
		batchCh:   make(chan []PreparedImage, 8),
		resultCh:  make(chan OCRResult, cfg.Workers*4),
		startTime: time.Now(),
	}, nil
}

func (p *Pipeline) Close() {
	p.client.Close()
}

func (p *Pipeline) Run(ctx context.Context) error {
	// Start writer
	p.wg.Add(1)
	go p.writer(ctx)

	// Start batcher → inference loop
	p.wg.Add(1)
	go p.inferenceLoop(ctx)

	// Start N preprocessing workers
	var preprocessWg sync.WaitGroup
	for i := 0; i < p.cfg.Workers; i++ {
		preprocessWg.Add(1)
		go func() {
			defer preprocessWg.Done()
			p.preprocessWorker(ctx)
		}()
	}

	// Start metrics logger
	go p.logMetrics(ctx)

	// Ingest images (watch dir or stdin)
	if err := p.ingest(ctx); err != nil {
		return err
	}

	close(p.jobCh)
	preprocessWg.Wait()
	close(p.batchCh)

	p.wg.Wait()
	return nil
}

// ─── Ingest: watch directory for new image files ──────────────────────────────

func (p *Pipeline) ingest(ctx context.Context) error {
	seen := make(map[string]bool)
	ticker := time.NewTicker(10 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
			entries, err := os.ReadDir(p.cfg.InputDir)
			if err != nil {
				log.Printf("WARN: readdir %s: %v", p.cfg.InputDir, err)
				continue
			}
			for _, e := range entries {
				if e.IsDir() {
					continue
				}
				ext := filepath.Ext(e.Name())
				if ext != ".jpg" && ext != ".jpeg" && ext != ".png" && ext != ".webp" {
					continue
				}
				path := filepath.Join(p.cfg.InputDir, e.Name())
				if seen[path] {
					continue
				}
				seen[path] = true
				select {
				case p.jobCh <- Job{ID: e.Name(), ImagePath: path, EnqueuedAt: time.Now()}:
				case <-ctx.Done():
					return ctx.Err()
				}
			}
		}
	}
}

// ─── Preprocessing workers ────────────────────────────────────────────────────

func (p *Pipeline) preprocessWorker(ctx context.Context) {
	prep := NewPreprocessor(p.cfg.Debug)
	batch := make([]PreparedImage, 0, p.cfg.BatchSize)

	flush := func() {
		if len(batch) == 0 {
			return
		}
		cp := make([]PreparedImage, len(batch))
		copy(cp, batch)
		select {
		case p.batchCh <- cp:
		case <-ctx.Done():
		}
		batch = batch[:0]
	}

	flushTimer := time.NewTicker(5 * time.Millisecond) // max latency before forcing flush
	defer flushTimer.Stop()

	for {
		select {
		case <-ctx.Done():
			flush()
			return

		case <-flushTimer.C:
			flush()

		case job, ok := <-p.jobCh:
			if !ok {
				flush()
				return
			}
			img, err := prep.Prepare(job)
			if err != nil {
				p.errors.Add(1)
				p.resultCh <- OCRResult{
					ID:        job.ID,
					ImagePath: job.ImagePath,
					Error:     err.Error(),
				}
				continue
			}
			batch = append(batch, img)
			if len(batch) >= p.cfg.BatchSize {
				flush()
			}
		}
	}
}

// ─── Inference loop ───────────────────────────────────────────────────────────

func (p *Pipeline) inferenceLoop(ctx context.Context) {
	defer p.wg.Done()

	for {
		select {
		case <-ctx.Done():
			return
		case batch, ok := <-p.batchCh:
			if !ok {
				return
			}
			p.runBatchInference(ctx, batch)
		}
	}
}

func (p *Pipeline) runBatchInference(ctx context.Context, batch []PreparedImage) {
	// Step 1: text detection (DBNet) — returns bounding boxes per image
	detections, err := p.client.Detect(ctx, batch)
	if err != nil {
		for _, img := range batch {
			p.errors.Add(1)
			p.resultCh <- OCRResult{ID: img.Job.ID, Error: "detect: " + err.Error()}
		}
		return
	}

	// Step 2: crop text regions, batch them for recognition (SVTR/PP-OCRv4-rec)
	crops, cropMeta := buildCropBatch(batch, detections)
	if len(crops) == 0 {
		for _, img := range batch {
			p.resultCh <- OCRResult{
				ID:        img.Job.ID,
				ImagePath: img.Job.ImagePath,
				LatencyMs: NewTimer().Ms(),
			}
		}
		return
	}

	texts, confs, err := p.client.Recognize(ctx, crops)
	if err != nil {
		for _, img := range batch {
			p.errors.Add(1)
			p.resultCh <- OCRResult{ID: img.Job.ID, Error: "recognize: " + err.Error()}
		}
		return
	}

	// Step 3: reassemble per-image results and extract fields
	results := assembleResults(batch, detections, cropMeta, texts, confs, p.extractor)
	for _, r := range results {
		p.processed.Add(1)
		p.resultCh <- r
	}
}

// ─── Writer ───────────────────────────────────────────────────────────────────

func (p *Pipeline) writer(ctx context.Context) {
	defer p.wg.Done()

	f, err := os.OpenFile(p.cfg.OutputFile, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0644)
	if err != nil {
		log.Fatalf("cannot open output file: %v", err)
	}
	defer f.Close()

	w := bufio.NewWriterSize(f, 64*1024)
	enc := json.NewEncoder(w)

	flushTimer := time.NewTicker(100 * time.Millisecond)
	defer flushTimer.Stop()

	for {
		select {
		case <-flushTimer.C:
			w.Flush()
		case r, ok := <-p.resultCh:
			if !ok {
				w.Flush()
				return
			}
			if err := enc.Encode(r); err != nil {
				log.Printf("WARN: encode result: %v", err)
			}
		case <-ctx.Done():
			// drain remaining
			for {
				select {
				case r := <-p.resultCh:
					enc.Encode(r)
				default:
					w.Flush()
					return
				}
			}
		}
	}
}

// ─── Metrics ─────────────────────────────────────────────────────────────────

func (p *Pipeline) logMetrics(ctx context.Context) {
	ticker := time.NewTicker(2 * time.Second)
	defer ticker.Stop()
	var lastCount int64

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			current := p.processed.Load()
			delta := current - lastCount
			lastCount = current
			rps := float64(delta) / 2.0
			log.Printf("throughput=%.1f img/s  total=%d  errors=%d  uptime=%s",
				rps, current, p.errors.Load(), time.Since(p.startTime).Round(time.Second))
		}
	}
}

// ─── Helpers ─────────────────────────────────────────────────────────────────

type PreparedImage struct {
	Job       Job
	Data      []float32 // CHW normalized float32
	Width     int
	Height    int
	Timer     Timer
}

type CropMeta struct {
	ImageIdx int
	BoxIdx   int
}

func buildCropBatch(imgs []PreparedImage, detections [][]BoundingBox) ([][]float32, []CropMeta) {
	var crops [][]float32
	var meta []CropMeta
	for i, boxes := range detections {
		for j, box := range boxes {
			crop := cropRegion(imgs[i], box)
			crops = append(crops, crop)
			meta = append(meta, CropMeta{ImageIdx: i, BoxIdx: j})
		}
	}
	return crops, meta
}

func assembleResults(
	imgs []PreparedImage,
	detections [][]BoundingBox,
	meta []CropMeta,
	texts []string,
	confs []float32,
	extractor *FieldExtractor,
) []OCRResult {
	// Group texts back per image
	perImage := make([][]string, len(imgs))
	confPerImage := make([][]float32, len(imgs))
	for i := range imgs {
		perImage[i] = []string{}
		confPerImage[i] = []float32{}
	}
	for k, m := range meta {
		if k < len(texts) {
			perImage[m.ImageIdx] = append(perImage[m.ImageIdx], texts[k])
			confPerImage[m.ImageIdx] = append(confPerImage[m.ImageIdx], confs[k])
		}
	}

	results := make([]OCRResult, len(imgs))
	for i, img := range imgs {
		avgConf := meanFloat32(confPerImage[i])
		fields := extractor.Extract(perImage[i])
		_ = detections
		results[i] = OCRResult{
			ID:            img.Job.ID,
			ImagePath:     img.Job.ImagePath,
			RawText:       perImage[i],
			Fields:        fields,
			ConfidenceAvg: float64(avgConf),
			LatencyMs:     img.Timer.Ms(),
		}
	}
	return results
}

func meanFloat32(vals []float32) float32 {
	if len(vals) == 0 {
		return 0
	}
	var sum float32
	for _, v := range vals {
		sum += v
	}
	return sum / float32(len(vals))
}

// cropRegion extracts a float32 CHW crop from a prepared image given a bounding box
// In production this operates on original decoded bytes before normalization
func cropRegion(img PreparedImage, box BoundingBox) []float32 {
	// Placeholder — real impl crops using gocv Mat or raw pixel buffer
	// Returns normalized 32x100 float32 CHW for the recognizer
	_ = img
	_ = box
	return make([]float32, 3*32*100)
}
