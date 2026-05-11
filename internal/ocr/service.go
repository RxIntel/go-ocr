package ocr

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/jpeg"
	"image/png"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

type Config struct {
	Addr              string
	MaxUploadBytes    int64
	WorkerCount       int
	RequestTimeout    time.Duration
	DefaultScaleWidth int
	TesseractBinary   string
	Language          string
}

type Service struct {
	cfg Config
	sem chan struct{}
}

func NewService(cfg Config) (*Service, error) {
	if cfg.WorkerCount < 1 {
		return nil, errors.New("worker count must be >= 1")
	}
	if cfg.RequestTimeout <= 0 {
		cfg.RequestTimeout = 5 * time.Second
	}
	if cfg.DefaultScaleWidth < 1 {
		cfg.DefaultScaleWidth = 1400
	}
	return &Service{cfg: cfg, sem: make(chan struct{}, cfg.WorkerCount)}, nil
}

func (s *Service) OCR(ctx context.Context, src io.Reader, mime string) (string, time.Duration, error) {
	start := time.Now()
	ctx, cancel := context.WithTimeout(ctx, s.cfg.RequestTimeout)
	defer cancel()

	img, format, err := image.Decode(src)
	if err != nil {
		return "", 0, fmt.Errorf("decode: %w", err)
	}

	select {
	case s.sem <- struct{}{}:
		defer func() { <-s.sem }()
	case <-ctx.Done():
		return "", 0, ctx.Err()
	}

	prepared := prepare(img, s.cfg.DefaultScaleWidth)
	text, err := s.runTesseract(ctx, prepared, format, mime)
	if err != nil {
		return "", 0, err
	}

	return strings.TrimSpace(text), time.Since(start), nil
}

func prepare(img image.Image, width int) image.Image {
	b := img.Bounds()
	if b.Dx() > width {
		img = downscaleNearest(img, width)
	}
	return grayscale(img)
}

func downscaleNearest(src image.Image, maxWidth int) image.Image {
	sb := src.Bounds()
	ratio := float64(maxWidth) / float64(sb.Dx())
	nh := int(float64(sb.Dy()) * ratio)
	dst := image.NewRGBA(image.Rect(0, 0, maxWidth, nh))
	for y := 0; y < nh; y++ {
		sy := int(float64(y) / ratio)
		for x := 0; x < maxWidth; x++ {
			sx := int(float64(x) / ratio)
			dst.Set(x, y, src.At(sb.Min.X+sx, sb.Min.Y+sy))
		}
	}
	return dst
}

func grayscale(src image.Image) image.Image {
	b := src.Bounds()
	dst := image.NewGray(image.Rect(0, 0, b.Dx(), b.Dy()))
	draw.Draw(dst, dst.Bounds(), src, b.Min, draw.Src)
	for y := 0; y < dst.Bounds().Dy(); y++ {
		for x := 0; x < dst.Bounds().Dx(); x++ {
			g := color.GrayModel.Convert(dst.At(x, y)).(color.Gray)
			if g.Y > 200 {
				g.Y = 255
			}
			dst.SetGray(x, y, g)
		}
	}
	return dst
}

func (s *Service) runTesseract(ctx context.Context, img image.Image, format, _ string) (string, error) {
	tmpDir, err := os.MkdirTemp("", "goocr-")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(tmpDir)

	if format == "" {
		format = "png"
	}
	inputPath := filepath.Join(tmpDir, "input."+format)
	outputBase := filepath.Join(tmpDir, "output")

	f, err := os.Create(inputPath)
	if err != nil {
		return "", err
	}
	if err := png.Encode(f, img); err != nil {
		f.Close()
		return "", err
	}
	f.Close()

	cmd := exec.CommandContext(ctx, s.cfg.TesseractBinary, inputPath, outputBase, "-l", s.cfg.Language, "--dpi", "300")
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return "", fmt.Errorf("tesseract: %w: %s", err, stderr.String())
	}

	result, err := os.ReadFile(outputBase + ".txt")
	if err != nil {
		return "", err
	}
	return string(result), nil
}

func init() {
	image.RegisterFormat("jpeg", "jpeg", jpeg.Decode, jpeg.DecodeConfig)
	image.RegisterFormat("jpg", "jpg", jpeg.Decode, jpeg.DecodeConfig)
	image.RegisterFormat("png", "png", png.Decode, png.DecodeConfig)
}
