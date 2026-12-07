package main

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// TestRealPolicies checks the actual policy files when they are present
// (set POLICIES_DIR or put them in ./policies). It skips otherwise.
func TestRealPolicies(t *testing.T) {
	dir := env("POLICIES_DIR", "policies")
	files, _ := filepath.Glob(filepath.Join(dir, "*.md"))
	if len(files) == 0 {
		t.Skip("no policy files found")
	}
	heading := regexp.MustCompile(`(?m)^## \d+\.`)
	docs := map[string]string{}
	for _, f := range files {
		raw, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		id := strings.TrimSuffix(filepath.Base(f), ".md")
		docs[id] = string(raw)
		want := len(heading.FindAllString(string(raw), -1))
		got := len(chunkDoc(id, string(raw)))
		if want == 0 || got < want {
			t.Errorf("%s: %d numbered sections but %d chunks", id, want, got)
		}
	}

	// Quotes a correct answer would use; each must verify against its chunk.
	known := []struct{ prefix, section, quote string }{
		{"01", "5", "Up to **5 unused days** may be carried over into the next calendar year."},
		{"04", "4", "Domestic hotels: maximum **NGN 80,000 per night**."},
		{"05", "3", "Items **above NGN 50,000**: line manager **and** Finance approval."},
		{"07", "4", "the employee must repay **50%** of the cost"},
		{"09", "2", "Gifts above NGN 15,000 must be **declared to Compliance within 5 working days**"},
	}
	for _, k := range known {
		found := false
		for id, text := range docs {
			if !strings.HasPrefix(id, k.prefix) {
				continue
			}
			for _, c := range chunkDoc(id, text) {
				if c.Section == k.section {
					if _, ok := verifyCitation(c.ID, k.quote, []Hit{{Chunk: c}}); !ok {
						t.Errorf("%s section %s: quote did not verify: %q", id, k.section, k.quote)
					}
					found = true
				}
			}
		}
		if !found {
			t.Errorf("no document with prefix %s and section %s", k.prefix, k.section)
		}
	}
}
