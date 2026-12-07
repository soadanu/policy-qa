package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const sampleTravel = `# Business Travel Policy

Effective 2026.

## 1. Purpose
This policy sets travel rules.

## 4. Accommodation
- Domestic hotels: maximum **NGN 80,000 per night**.
- International hotels: maximum **USD 250 per night**.

### Approval
Claims need line-manager approval.
`

const sampleLeave = `# Annual Leave Policy

## 2. Entitlement
Employees get **20 working days** of annual leave after probation.
`

// fakeLLM lets tests run with no network: bag-of-words embeddings and a scripted generator.
type fakeLLM struct {
	gen   func(call int) string
	calls int
}

func (f *fakeLLM) Embed(_ context.Context, texts []string, _ string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	for i, t := range texts {
		v := make([]float32, 64)
		for _, w := range strings.Fields(strings.ToLower(t)) {
			h := 0
			for _, r := range strings.Trim(w, ".,?:*#-") {
				h = (h*31 + int(r)) % 64
			}
			v[h]++
		}
		out[i] = normalize32(v)
	}
	return out, nil
}

func (f *fakeLLM) GenerateJSON(_ context.Context, _, _ string) (string, error) {
	f.calls++
	return f.gen(f.calls), nil
}

func newTestServer(t *testing.T, gen func(int) string) (*Server, *fakeLLM) {
	t.Helper()
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "04_business_travel_policy.md"), []byte(sampleTravel), 0o644)
	os.WriteFile(filepath.Join(dir, "01_annual_leave_policy.md"), []byte(sampleLeave), 0o644)
	llm := &fakeLLM{gen: gen}
	idx, err := BuildIndex(context.Background(), dir, llm)
	if err != nil {
		t.Fatal(err)
	}
	return &Server{cfg: Config{TopK: 4}, llm: llm, index: idx}, llm
}

func post(t *testing.T, s *Server, body string) (int, map[string]any) {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/ask", strings.NewReader(body))
	rec := httptest.NewRecorder()
	s.routes().ServeHTTP(rec, req)
	var m map[string]any
	json.Unmarshal(rec.Body.Bytes(), &m)
	return rec.Code, m
}

func TestChunkDoc(t *testing.T) {
	chunks := chunkDoc("04_business_travel_policy", sampleTravel)
	if len(chunks) != 2 {
		t.Fatalf("want 2 chunks, got %d", len(chunks))
	}
	c := chunks[1]
	if c.ID != "04_business_travel_policy#4" || c.Section != "4" || c.Heading != "Accommodation" {
		t.Errorf("bad chunk metadata: %+v", c)
	}
	if c.Title != "Business Travel Policy" {
		t.Errorf("bad title %q", c.Title)
	}
	if !strings.Contains(c.Body, "line-manager approval") {
		t.Error("sub-heading text must stay inside its section")
	}
}

func TestVerifyCitation(t *testing.T) {
	hits := []Hit{{Chunk: chunkDoc("04_business_travel_policy", sampleTravel)[1]}}
	ok := []string{
		"Domestic hotels: maximum **NGN 80,000 per night**.",
		"- Domestic hotels: maximum NGN 80,000 per night.",
		"Domestic hotels:   maximum NGN 80,000 per night",
	}
	for _, q := range ok {
		if _, good := verifyCitation("04_business_travel_policy#4", q, hits); !good {
			t.Errorf("should accept %q", q)
		}
	}
	for _, q := range []string{"Domestic hotels: maximum NGN 90,000 per night.", "", "hi"} {
		if _, good := verifyCitation("04_business_travel_policy#4", q, hits); good {
			t.Errorf("should reject %q", q)
		}
	}
}

func TestAnsweredWithVerifiedCitation(t *testing.T) {
	s, _ := newTestServer(t, func(int) string {
		return `{"answered":true,"answer":"Yes, NGN 70,000 is within the NGN 80,000 limit.",
		"citations":[{"chunk_id":"04_business_travel_policy#4","quote":"Domestic hotels: maximum **NGN 80,000 per night**."}]}`
	})
	code, m := post(t, s, `{"question":"Is a NGN 70,000 domestic hotel within the limit?"}`)
	if code != 200 || m["answered"] != true {
		t.Fatalf("got %d %v", code, m)
	}
	cit := m["citations"].([]any)[0].(map[string]any)
	if cit["doc_id"] != "04_business_travel_policy" || cit["section"] != "4" {
		t.Errorf("citation fields come from the chunk, got %v", cit)
	}
}

func TestRefusalHasEmptyCitationsArray(t *testing.T) {
	s, _ := newTestServer(t, func(int) string { return `{"answered":false,"answer":"x","citations":[]}` })
	req := httptest.NewRequest(http.MethodPost, "/ask", strings.NewReader(`{"question":"Can I bring my dog?"}`))
	rec := httptest.NewRecorder()
	s.routes().ServeHTTP(rec, req)
	if !strings.Contains(rec.Body.String(), `"citations":[]`) {
		t.Errorf("citations must be [] on refusal, got %s", rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), `"answered":false`) {
		t.Errorf("expected refusal, got %s", rec.Body.String())
	}
}

func TestInventedQuoteIsNeverReturned(t *testing.T) {
	s, llm := newTestServer(t, func(int) string {
		return `{"answered":true,"answer":"Dogs allowed.","citations":[{"chunk_id":"04_business_travel_policy#4","quote":"Dogs are welcome in the office on Fridays."}]}`
	})
	_, m := post(t, s, `{"question":"Can I bring my dog to the office?"}`)
	if m["answered"] != false {
		t.Fatalf("an answer with no verifiable citation must become a refusal, got %v", m)
	}
	if llm.calls != 2 {
		t.Errorf("expected one retry, got %d model calls", llm.calls)
	}
}

func TestBadQuoteIsRepairedOnRetry(t *testing.T) {
	s, _ := newTestServer(t, func(call int) string {
		if call == 1 {
			return `{"answered":true,"answer":"20 days.","citations":[{"chunk_id":"01_annual_leave_policy#2","quote":"Employees get 25 working days"}]}`
		}
		return `{"answered":true,"answer":"20 days.","citations":[{"chunk_id":"01_annual_leave_policy#2","quote":"Employees get **20 working days** of annual leave after probation."}]}`
	})
	_, m := post(t, s, `{"question":"How many days of annual leave after probation?"}`)
	if m["answered"] != true {
		t.Fatalf("retry should have produced a verified answer, got %v", m)
	}
}

func TestRequestValidation(t *testing.T) {
	s, _ := newTestServer(t, func(int) string { return `{}` })
	cases := map[string]int{
		`{}`:                 422,
		`{"question":""}`:    422,
		`{"question":"   "}`: 422,
		`{"question":123}`:   422,
		`{"question":"` + strings.Repeat("a", 1001) + `"}`: 422,
		`not json`: 400,
	}
	for body, want := range cases {
		code, m := post(t, s, body)
		if code != want {
			t.Errorf("%.30q: want %d got %d", body, want, code)
		}
		if _, ok := m["error"]; !ok {
			t.Errorf("%.30q: error body must contain \"error\"", body)
		}
	}

	rec := httptest.NewRecorder()
	s.routes().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/health", nil))
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"status":"ok"`) {
		t.Errorf("health check failed: %d %s", rec.Code, rec.Body.String())
	}
}
