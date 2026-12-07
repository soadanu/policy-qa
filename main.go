package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"log"
	"net/http"
	"os"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

type Config struct {
	Port        string
	APIKey      string
	GenModel    string
	EmbedModel  string
	PoliciesDir string
	TopK        int
	MinScore    float64
}

func loadConfig() Config {
	loadDotEnv(".env")
	return Config{
		Port:        env("PORT", "8000"),
		APIKey:      os.Getenv("GEMINI_API_KEY"),
		GenModel:    env("GEN_MODEL", "gemini-3.5-flash-lite"),
		EmbedModel:  env("EMBED_MODEL", "gemini-embedding-001"),
		PoliciesDir: env("POLICIES_DIR", "policies"),
		TopK:        envInt("TOP_K", 6),
		MinScore:    envFloat("MIN_SCORE", 0),
	}
}

func env(key, def string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return def
}

func envInt(key string, def int) int {
	if v, err := strconv.Atoi(os.Getenv(key)); err == nil && v > 0 {
		return v
	}
	return def
}

func envFloat(key string, def float64) float64 {
	if v, err := strconv.ParseFloat(os.Getenv(key), 64); err == nil {
		return v
	}
	return def
}

// loadDotEnv reads KEY=VALUE lines from a file into the environment.
// Variables that are already set in the real environment win.
func loadDotEnv(path string) {
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		k, v = strings.TrimSpace(k), strings.Trim(strings.TrimSpace(v), `"'`)
		if os.Getenv(k) == "" {
			os.Setenv(k, v)
		}
	}
}

type Server struct {
	cfg   Config
	llm   LLM
	index *Index
}

func main() {
	if len(os.Args) > 1 && os.Args[1] == "eval" {
		runEval(os.Args[2:])
		return
	}

	cfg := loadConfig()
	if cfg.APIKey == "" {
		log.Fatal("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
	}
	llm := NewGemini(cfg.APIKey, cfg.GenModel, cfg.EmbedModel)

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	idx, err := BuildIndex(ctx, cfg.PoliciesDir, llm)
	cancel()
	if err != nil {
		log.Fatalf("startup failed: %v", err)
	}

	srv := &Server{cfg: cfg, llm: llm, index: idx}
	httpSrv := &http.Server{
		Addr:         ":" + cfg.Port,
		Handler:      srv.routes(),
		ReadTimeout:  10 * time.Second,
		WriteTimeout: 60 * time.Second,
	}
	log.Printf("listening on :%s (generation=%s, embeddings=%s, top_k=%d)", cfg.Port, cfg.GenModel, cfg.EmbedModel, cfg.TopK)
	log.Fatal(httpSrv.ListenAndServe())
}

func (s *Server) routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
	})
	mux.HandleFunc("POST /ask", s.handleAsk)
	return logRequests(mux)
}

func (s *Server) handleAsk(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, 64*1024)
	var req struct {
		Question *string `json:"question"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		var typeErr *json.UnmarshalTypeError
		if errors.As(err, &typeErr) {
			writeError(w, http.StatusUnprocessableEntity, "question must be a string")
			return
		}
		writeError(w, http.StatusBadRequest, "request body must be valid JSON")
		return
	}
	if req.Question == nil || strings.TrimSpace(*req.Question) == "" {
		writeError(w, http.StatusUnprocessableEntity, "question is required")
		return
	}
	if utf8.RuneCountInString(*req.Question) > 1000 {
		writeError(w, http.StatusUnprocessableEntity, "question must be at most 1000 characters")
		return
	}

	ctx, cancel := context.WithTimeout(r.Context(), 55*time.Second)
	defer cancel()
	resp, err := s.Answer(ctx, *req.Question)
	if err != nil {
		log.Printf("ask failed: %v", err)
		writeError(w, http.StatusInternalServerError, "could not produce an answer: model provider error")
		return
	}
	writeJSON(w, http.StatusOK, resp)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

type statusWriter struct {
	http.ResponseWriter
	status int
}

func (w *statusWriter) WriteHeader(code int) {
	w.status = code
	w.ResponseWriter.WriteHeader(code)
}

func logRequests(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		sw := &statusWriter{ResponseWriter: w, status: http.StatusOK}
		next.ServeHTTP(sw, r)
		log.Printf("%s %s -> %d (%s)", r.Method, r.URL.Path, sw.status, time.Since(start).Round(time.Millisecond))
	})
}
