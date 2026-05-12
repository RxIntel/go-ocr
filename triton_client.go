package main

// Triton Inference Server gRPC client
// Models expected on Triton:
//   - "dbnet"   : text detection  (input: images [B,3,H,W], output: probability maps)
//   - "svtr"    : text recognition (input: crops  [B,3,32,100], output: text + confidence)
//
// Install Triton client:
//   go get github.com/triton-inference-server/client/src/grpc_generated_v2/grpc-client-go/grpcclient

import (
	"context"
	"fmt"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/keepalive"
)

// BoundingBox in normalized [0,1] coordinates
type BoundingBox struct {
	X1, Y1, X2, Y2 float32
	Score           float32
}

// ─── Client ──────────────────────────────────────────────────────────────────

type TritonClient struct {
	conn *grpc.ClientConn
	// grpc_service.GRPCInferenceServiceClient  ← uncomment with real grpc client
}

func NewTritonClient(addr string) (*TritonClient, error) {
	conn, err := grpc.NewClient(addr,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithKeepaliveParams(keepalive.ClientParameters{
			Time:                10 * time.Second,
			Timeout:             5 * time.Second,
			PermitWithoutStream: true,
		}),
		// Max message size: 100 images * ~3MB each
		grpc.WithDefaultCallOptions(
			grpc.MaxCallRecvMsgSize(512*1024*1024),
			grpc.MaxCallSendMsgSize(512*1024*1024),
		),
	)
	if err != nil {
		return nil, fmt.Errorf("triton connect %s: %w", addr, err)
	}
	return &TritonClient{conn: conn}, nil
}

func (c *TritonClient) Close() {
	c.conn.Close()
}

// ─── Detection ───────────────────────────────────────────────────────────────
//
// Sends a batch of preprocessed images to DBNet.
// Returns one []BoundingBox per image.
//
// Real Triton request shape:
//   Input  name="images"   shape=[B,3,H,W]  dtype=FP32
//   Output name="output"   shape=[B,1,H,W]  dtype=FP32  (probability map)
//
// DBNet post-processing thresholds:
//   box_thresh=0.6, unclip_ratio=1.5 (wider boxes catch thin pharma text)

func (c *TritonClient) Detect(ctx context.Context, imgs []PreparedImage) ([][]BoundingBox, error) {
	if len(imgs) == 0 {
		return nil, nil
	}

	// ── Build request ────────────────────────────────────────────────────────
	// batch := buildDetectionRequest(imgs)
	// resp, err := c.inferClient.ModelInfer(ctx, batch)
	// if err != nil { return nil, fmt.Errorf("dbnet infer: %w", err) }
	//
	// ── Parse probability maps + NMS ────────────────────────────────────────
	// probMaps := parseFP32Output(resp, "output")
	// boxes := make([][]BoundingBox, len(imgs))
	// for i, pm := range probMaps {
	//     boxes[i] = dbnetPostProcess(pm, imgs[i].Width, imgs[i].Height,
	//                                  boxThresh=0.6, unclipRatio=1.5)
	// }
	// return boxes, nil

	// ── Stub: remove when Triton is connected ────────────────────────────────
	result := make([][]BoundingBox, len(imgs))
	for i := range result {
		// Simulate 3 text regions per image
		result[i] = []BoundingBox{
			{0.0, 0.0, 0.5, 0.1, 0.95},
			{0.0, 0.1, 0.8, 0.2, 0.92},
			{0.0, 0.2, 0.9, 0.3, 0.88},
		}
	}
	return result, nil
}

// ─── Recognition ─────────────────────────────────────────────────────────────
//
// Sends cropped text regions to SVTR (or PP-OCRv4-rec).
// Returns decoded text strings + confidence scores.
//
// Real Triton request shape:
//   Input  name="x"        shape=[B,3,32,100]  dtype=FP32
//   Output name="softmax"  shape=[B,T,C]       dtype=FP32  (CTC output)
//
// Decoding: CTC greedy or beam search, then map indices to charset

func (c *TritonClient) Recognize(ctx context.Context, crops [][]float32) ([]string, []float32, error) {
	if len(crops) == 0 {
		return nil, nil, nil
	}

	// ── Build request ────────────────────────────────────────────────────────
	// batch := buildRecognitionRequest(crops)
	// resp, err := c.inferClient.ModelInfer(ctx, batch)
	// if err != nil { return nil, nil, fmt.Errorf("svtr infer: %w", err) }
	//
	// ── CTC decode ──────────────────────────────────────────────────────────
	// logits := parseFP32Output(resp, "softmax")
	// texts, confs := ctcGreedyDecode(logits, charset)
	// return texts, confs, nil

	// ── Stub ────────────────────────────────────────────────────────────────
	texts := make([]string, len(crops))
	confs := make([]float32, len(crops))
	for i := range crops {
		texts[i] = "SAMPLE TEXT"
		confs[i] = 0.95
	}
	return texts, confs, nil
}

// ─── CTC Greedy Decode ────────────────────────────────────────────────────────
// Uncomment and wire in your charset when connecting real models

/*
var defaultCharset = buildCharset()

func buildCharset() []rune {
	// English + digits + common pharma symbols
	base := "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~° "
	// Devanagari range for Hindi drug names / manufacturer names
	var devanagari []rune
	for r := rune(0x0900); r <= 0x097F; r++ {
		devanagari = append(devanagari, r)
	}
	chars := []rune(base)
	chars = append(chars, devanagari...)
	return chars
}

func ctcGreedyDecode(logits [][]float32, charset []rune) (string, float32) {
	var result []rune
	var conf float32
	prev := -1
	for _, frame := range logits {
		best := argmax(frame)
		if best != prev && best < len(charset) {
			result = append(result, charset[best])
			conf += frame[best]
		}
		prev = best
	}
	if len(result) == 0 {
		return "", 0
	}
	return string(result), conf / float32(len(result))
}

func argmax(vals []float32) int {
	best := 0
	for i, v := range vals {
		if v > vals[best] { best = i }
	}
	return best
}
*/
