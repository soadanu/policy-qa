package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

// maxChunkChars caps a chunk. Policy sections are normally far shorter;
// only unusually long sections are split further, on paragraph boundaries.
const maxChunkChars = 1500

// Chunk is one retrievable piece of a policy: a top-level (## N.) section.
type Chunk struct {
	ID      string // e.g. "04_business_travel_policy#4" (or "...#4/2" for a split section)
	DocID   string // file name without .md
	Section string // top-level section number, e.g. "4"
	Title   string // document title
	Heading string // section heading text
	Body    string // raw section text, exactly as in the file
	Vec     []float32
}

// Label is the header shown to the model above the chunk body.
func (c Chunk) Label() string {
	return fmt.Sprintf("[%s] %s - Section %s: %s", c.ID, c.Title, c.Section, c.Heading)
}

// embedText is what gets embedded: the body plus enough context
// (document title and heading) for the vector to carry the topic.
func (c Chunk) embedText() string {
	return fmt.Sprintf("%s\nSection %s: %s\n%s", c.Title, c.Section, c.Heading, c.Body)
}

var (
	sectionRe = regexp.MustCompile(`^##\s+(\d+)\.?\s*(.*?)\s*$`)
	titleRe   = regexp.MustCompile(`^#\s+(.*?)\s*$`)
)

// chunkDoc splits one policy file on its top-level "## N. Heading" lines.
// Sub-headings (###) and lists stay inside their section, so a rule and its
// exceptions are never separated.
func chunkDoc(docID, text string) []Chunk {
	title := docID
	var chunks []Chunk
	var cur *Chunk
	var body []string
	preamble := 0

	flush := func() {
		if cur == nil {
			return
		}
		cur.Body = strings.TrimSpace(strings.Join(body, "\n"))
		if cur.Body != "" {
			chunks = append(chunks, splitLong(*cur)...)
		}
		cur, body = nil, nil
	}

	for _, line := range strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n") {
		if m := sectionRe.FindStringSubmatch(line); m != nil {
			flush()
			cur = &Chunk{
				ID:      docID + "#" + m[1],
				DocID:   docID,
				Section: m[1],
				Title:   title,
				Heading: m[2],
			}
			continue
		}
		if cur == nil {
			if m := titleRe.FindStringSubmatch(line); m != nil && !strings.HasPrefix(line, "##") {
				title = m[1]
			} else if t := strings.TrimSpace(line); t != "" && !strings.HasPrefix(t, ">") && !strings.HasPrefix(t, "**") {
				// banner (">") and version/owner line ("**...**") are metadata, not policy text
				preamble++
			}
			continue
		}
		body = append(body, line)
	}
	flush()

	if preamble > 0 {
		log.Printf("note: %s has %d non-empty line(s) before its first numbered section; they are not indexed", docID, preamble)
	}
	// Titles are only known after the whole file is read for the first '#' line,
	// but sections come after it, so this is already correct; keep defensive:
	for i := range chunks {
		chunks[i].Title = title
	}
	return chunks
}

// splitLong breaks an oversized section into pieces at blank lines.
func splitLong(c Chunk) []Chunk {
	if len(c.Body) <= maxChunkChars {
		return []Chunk{c}
	}
	var out []Chunk
	var buf []string
	size := 0
	emit := func() {
		if len(buf) == 0 {
			return
		}
		p := c
		p.Body = strings.TrimSpace(strings.Join(buf, "\n\n"))
		p.ID = fmt.Sprintf("%s/%d", c.ID, len(out)+1)
		out = append(out, p)
		buf, size = nil, 0
	}
	for _, para := range strings.Split(c.Body, "\n\n") {
		if size+len(para) > maxChunkChars {
			emit()
		}
		buf = append(buf, para)
		size += len(para)
	}
	emit()
	return out
}

// Index holds every chunk with its embedding, in memory.
type Index struct {
	chunks []Chunk
	docs   map[string]string // doc_id -> raw file text (used to verify quotes)
}

// BuildIndex reads every *.md file in dir, chunks it and embeds the chunks.
func BuildIndex(ctx context.Context, dir string, llm LLM) (*Index, error) {
	files, err := filepath.Glob(filepath.Join(dir, "*.md"))
	if err != nil {
		return nil, err
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("no .md policy files found in %q (set POLICIES_DIR)", dir)
	}
	sort.Strings(files)

	idx := &Index{docs: map[string]string{}}
	for _, f := range files {
		raw, err := os.ReadFile(f)
		if err != nil {
			return nil, err
		}
		docID := strings.TrimSuffix(filepath.Base(f), ".md")
		idx.docs[docID] = string(raw)
		idx.chunks = append(idx.chunks, chunkDoc(docID, string(raw))...)
	}
	if len(idx.chunks) == 0 {
		return nil, fmt.Errorf("found policy files in %q but no '## N. Heading' sections", dir)
	}

	texts := make([]string, len(idx.chunks))
	for i, c := range idx.chunks {
		texts[i] = c.embedText()
	}
	vecs, err := llm.Embed(ctx, texts, "RETRIEVAL_DOCUMENT")
	if err != nil {
		return nil, fmt.Errorf("embedding policies: %w", err)
	}
	for i := range idx.chunks {
		idx.chunks[i].Vec = vecs[i]
	}
	log.Printf("indexed %d chunks from %d documents", len(idx.chunks), len(files))
	return idx, nil
}

// Hit is a retrieved chunk with its similarity score.
type Hit struct {
	Chunk Chunk
	Score float64
}

// Retrieve returns the topK chunks most similar to the question,
// dropping any below minScore.
func (idx *Index) Retrieve(ctx context.Context, llm LLM, question string, topK int, minScore float64) ([]Hit, error) {
	qv, err := llm.Embed(ctx, []string{question}, "RETRIEVAL_QUERY")
	if err != nil {
		return nil, err
	}
	hits := make([]Hit, 0, len(idx.chunks))
	for _, c := range idx.chunks {
		hits = append(hits, Hit{Chunk: c, Score: dot(qv[0], c.Vec)})
	}
	sort.Slice(hits, func(i, j int) bool { return hits[i].Score > hits[j].Score })
	if len(hits) > topK {
		hits = hits[:topK]
	}
	kept := hits[:0]
	for _, h := range hits {
		if h.Score >= minScore {
			kept = append(kept, h)
		}
	}
	return kept, nil
}

func dot(a, b []float32) float64 {
	n := min(len(a), len(b))
	var s float64
	for i := 0; i < n; i++ {
		s += float64(a[i]) * float64(b[i])
	}
	return s
}
