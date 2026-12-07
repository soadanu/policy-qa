package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"strings"
	"time"
)

// LLM is everything the service needs from a model provider.
// Keeping it as an interface lets the tests run without any network or API key.
type LLM interface {
	// Embed returns one unit-length vector per input text.
	// taskType is "RETRIEVAL_DOCUMENT" for chunks and "RETRIEVAL_QUERY" for questions.
	Embed(ctx context.Context, texts []string, taskType string) ([][]float32, error)
	// GenerateJSON returns the model's reply, which must be a JSON document.
	GenerateJSON(ctx context.Context, system, user string) (string, error)
}

const geminiBase = "https://generativelanguage.googleapis.com/v1beta"

// Gemini talks to the Gemini REST API using only the standard library.
type Gemini struct {
	apiKey     string
	genModel   string
	embedModel string
	client     *http.Client
}

func NewGemini(apiKey, genModel, embedModel string) *Gemini {
	return &Gemini{
		apiKey:     apiKey,
		genModel:   genModel,
		embedModel: embedModel,
		client:     &http.Client{Timeout: 50 * time.Second},
	}
}

// post sends a JSON request and retries on rate limits (429) and server errors (5xx).
// The API key travels in a header, so it never appears in URLs or error messages.
func (g *Gemini) post(ctx context.Context, path string, in, out any) error {
	body, err := json.Marshal(in)
	if err != nil {
		return err
	}
	var lastErr error
	for attempt := 0; attempt < 3; attempt++ {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, geminiBase+path, bytes.NewReader(body))
		if err != nil {
			return err
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("x-goog-api-key", g.apiKey)

		resp, err := g.client.Do(req)
		if err != nil {
			return fmt.Errorf("model provider unreachable: %w", err)
		}
		data, _ := io.ReadAll(resp.Body)
		resp.Body.Close()

		if resp.StatusCode == http.StatusOK {
			return json.Unmarshal(data, out)
		}
		lastErr = fmt.Errorf("model provider returned %d: %s", resp.StatusCode, truncate(string(data), 300))
		if resp.StatusCode != http.StatusTooManyRequests && resp.StatusCode < 500 {
			return lastErr
		}
		select {
		case <-time.After(time.Duration(attempt+1) * 2 * time.Second):
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	return lastErr
}

func (g *Gemini) Embed(ctx context.Context, texts []string, taskType string) ([][]float32, error) {
	const batchSize = 100 // the batch endpoint accepts up to 100 items per call
	out := make([][]float32, 0, len(texts))
	for i := 0; i < len(texts); i += batchSize {
		end := min(i+batchSize, len(texts))
		reqs := make([]map[string]any, 0, end-i)
		for _, t := range texts[i:end] {
			reqs = append(reqs, map[string]any{
				"model":    "models/" + g.embedModel,
				"content":  map[string]any{"parts": []map[string]string{{"text": t}}},
				"taskType": taskType,
			})
		}
		var resp struct {
			Embeddings []struct {
				Values []float32 `json:"values"`
			} `json:"embeddings"`
		}
		if err := g.post(ctx, "/models/"+g.embedModel+":batchEmbedContents", map[string]any{"requests": reqs}, &resp); err != nil {
			return nil, err
		}
		if len(resp.Embeddings) != end-i {
			return nil, errors.New("model provider returned the wrong number of embeddings")
		}
		for _, e := range resp.Embeddings {
			out = append(out, normalize32(e.Values))
		}
	}
	return out, nil
}

func (g *Gemini) GenerateJSON(ctx context.Context, system, user string) (string, error) {
	in := map[string]any{
		"systemInstruction": map[string]any{"parts": []map[string]string{{"text": system}}},
		"contents":          []map[string]any{{"role": "user", "parts": []map[string]string{{"text": user}}}},
		"generationConfig":  map[string]any{"temperature": 0, "responseMimeType": "application/json"},
	}
	var resp struct {
		Candidates []struct {
			Content struct {
				Parts []struct {
					Text string `json:"text"`
				} `json:"parts"`
			} `json:"content"`
		} `json:"candidates"`
	}
	if err := g.post(ctx, "/models/"+g.genModel+":generateContent", in, &resp); err != nil {
		return "", err
	}
	if len(resp.Candidates) == 0 {
		return "", errors.New("model provider returned no answer")
	}
	var sb strings.Builder
	for _, p := range resp.Candidates[0].Content.Parts {
		sb.WriteString(p.Text)
	}
	if strings.TrimSpace(sb.String()) == "" {
		return "", errors.New("model provider returned an empty answer")
	}
	return sb.String(), nil
}

// normalize32 scales a vector to length 1 so that a dot product equals cosine similarity.
func normalize32(v []float32) []float32 {
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	if sum == 0 {
		return v
	}
	n := float32(math.Sqrt(sum))
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = x / n
	}
	return out
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "..."
}
