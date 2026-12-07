package main

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// expectation is the answer key for one question, filled in by a human
// who has read the policies (see expected.csv).
type expectation struct {
	known      bool
	shouldAnsw bool
	docs       []string // doc_ids that must be cited
	facts      []string // substrings that must appear in the answer
}

// runEval is the evaluation script: `go run . eval`.
// It calls the RUNNING service (so it tests the real API end to end),
// checks every returned quote against the policy files, and writes results.csv.
func runEval(args []string) {
	fs := flag.NewFlagSet("eval", flag.ExitOnError)
	base := fs.String("base", "http://localhost:8000", "base URL of the running service")
	qFile := fs.String("questions", "test_questions.csv", "CSV with columns id,question")
	eFile := fs.String("expected", "expected.csv", "answer key CSV (optional)")
	out := fs.String("out", "results.csv", "output file")
	pdir := fs.String("policies", env("POLICIES_DIR", "policies"), "policy folder, used to verify quotes")
	fs.Parse(args)

	questions := readCSV(*qFile)
	if len(questions) < 2 {
		log.Fatalf("%s has no questions", *qFile)
	}
	expected := loadExpected(*eFile)
	docs := loadDocs(*pdir)

	w, err := os.Create(*out)
	if err != nil {
		log.Fatal(err)
	}
	defer w.Close()
	cw := csv.NewWriter(w)
	cw.Write([]string{"id", "question", "answered", "answer", "citations", "outcome", "notes"})

	counts := map[string]int{}
	client := &http.Client{Timeout: 65 * time.Second}

	for _, row := range questions[1:] {
		if len(row) < 2 {
			continue
		}
		id, question := strings.TrimSpace(row[0]), row[1]
		resp, err := askService(client, *base, question)
		if err != nil {
			cw.Write([]string{id, question, "", "", "", "incorrect", "request failed: " + err.Error()})
			counts["incorrect"]++
			fmt.Printf("%3s  ERROR  %v\n", id, err)
			continue
		}

		var cites []string
		var notes []string
		seen := map[string]bool{}
		for _, c := range resp.Citations {
			ref := c.DocID + "#" + c.Section
			if !seen[ref] {
				seen[ref] = true
				cites = append(cites, ref)
			}
			if len(docs) == 0 {
				continue
			}
			if d, ok := docs[c.DocID]; !ok {
				notes = append(notes, "unknown doc_id "+c.DocID)
			} else if !strings.Contains(normalizeText(d), normalizeText(c.Quote)) {
				notes = append(notes, "QUOTE NOT FOUND in "+c.DocID)
			}
		}
		if resp.Answered && len(resp.Citations) == 0 {
			notes = append(notes, "answered without citations (contract violation)")
		}
		if !resp.Answered && len(resp.Citations) != 0 {
			notes = append(notes, "refusal with citations (contract violation)")
		}

		outcome, note := grade(expected[id], resp, cites)
		if note != "" {
			notes = append(notes, note)
		}
		counts[outcome]++

		cw.Write([]string{id, question, fmt.Sprint(resp.Answered), resp.Answer,
			strings.Join(cites, ";"), outcome, strings.Join(notes, " | ")})
		fmt.Printf("%3s  answered=%-5v  %-17s  %s\n", id, resp.Answered, outcome, strings.Join(cites, ";"))
	}
	cw.Flush()
	if err := cw.Error(); err != nil {
		log.Fatal(err)
	}

	keys := make([]string, 0, len(counts))
	for k := range counts {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	fmt.Printf("\nWrote %s\n", *out)
	for _, k := range keys {
		label := k
		if k == "" {
			label = "(not graded - fill in outcome by hand)"
		}
		fmt.Printf("  %-40s %d\n", label, counts[k])
	}
	fmt.Println("\nAuto-grading is a first draft. Read results.csv, fix any outcome that is wrong, and explain every failure in notes.")
}

// grade compares one response with the answer key. Without a key it leaves
// the outcome empty so a human must judge it.
func grade(exp expectation, resp *AskResponse, cites []string) (outcome, note string) {
	if !exp.known {
		return "", "no answer key for this question: grade by hand"
	}
	if !exp.shouldAnsw {
		if resp.Answered {
			return "missed_refusal", "documents do not contain this, but the assistant answered"
		}
		return "correct_refusal", ""
	}
	if !resp.Answered {
		return "wrong_refusal", "answer is in the documents but the assistant refused"
	}
	var missing []string
	for _, d := range exp.docs {
		found := false
		for _, c := range cites {
			if strings.HasPrefix(c, d+"#") || strings.HasPrefix(c, d+"_") {
				found = true
			}
		}
		if !found {
			missing = append(missing, "citation of "+d)
		}
	}
	lower := strings.ToLower(resp.Answer)
	for _, f := range exp.facts {
		if !strings.Contains(lower, strings.ToLower(f)) {
			missing = append(missing, "fact '"+f+"'")
		}
	}
	if len(missing) > 0 {
		return "partially_correct", "auto-check: missing " + strings.Join(missing, ", ") + " (review by hand)"
	}
	return "correct", ""
}

func askService(client *http.Client, base, question string) (*AskResponse, error) {
	body, _ := json.Marshal(map[string]string{"question": question})
	resp, err := client.Post(strings.TrimRight(base, "/")+"/ask", "application/json", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("HTTP %d: %s", resp.StatusCode, truncate(string(data), 200))
	}
	var r AskResponse
	if err := json.Unmarshal(data, &r); err != nil {
		return nil, err
	}
	return &r, nil
}

func readCSV(path string) [][]string {
	f, err := os.Open(path)
	if err != nil {
		log.Fatalf("cannot open %s: %v", path, err)
	}
	defer f.Close()
	r := csv.NewReader(f)
	r.FieldsPerRecord = -1
	rows, err := r.ReadAll()
	if err != nil {
		log.Fatalf("cannot parse %s: %v", path, err)
	}
	return rows
}

// loadExpected reads expected.csv: id,should_answer,expected_docs,key_facts
// (docs and facts are ';' separated). A missing file just means "grade by hand".
func loadExpected(path string) map[string]expectation {
	out := map[string]expectation{}
	if _, err := os.Stat(path); err != nil {
		return out
	}
	rows := readCSV(path)
	for i, row := range rows {
		if i == 0 || len(row) < 2 {
			continue
		}
		want := strings.ToLower(strings.TrimSpace(row[1]))
		if want != "true" && want != "false" {
			continue // left blank: not graded automatically
		}
		e := expectation{known: true, shouldAnsw: want == "true"}
		if len(row) > 2 {
			e.docs = splitList(row[2])
		}
		if len(row) > 3 {
			e.facts = splitList(row[3])
		}
		out[strings.TrimSpace(row[0])] = e
	}
	return out
}

func splitList(s string) []string {
	var out []string
	for _, p := range strings.Split(s, ";") {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}

func loadDocs(dir string) map[string]string {
	docs := map[string]string{}
	files, _ := filepath.Glob(filepath.Join(dir, "*.md"))
	for _, f := range files {
		if b, err := os.ReadFile(f); err == nil {
			docs[strings.TrimSuffix(filepath.Base(f), ".md")] = string(b)
		}
	}
	if len(docs) == 0 {
		log.Printf("warning: no policy files in %q, quotes will not be verified", dir)
	}
	return docs
}
