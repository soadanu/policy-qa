# Company Policy Q&A Assistant

A small Retrieval-Augmented Generation (RAG) service that answers employee questions **only** from a set of company policy documents (Kestrel Nova Ltd, fictional). Every answer cites the document and section it came from, with a quote that is checked word for word against the source file. If the documents do not contain the answer, the assistant says so instead of guessing.

Written in Go using only the standard library. No third-party dependencies.

## Setup

Requirements: Go 1.22+ and a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
git clone <this-repo-url> && cd <repo>
cp .env.example .env            # then put your key in .env
go run .                        # starts the service on port 8000 (policies are in ./policies/)
```

Check it:

```bash
curl localhost:8000/health
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"How much paternity leave do I get?"}'
```

The key is read from the `GEMINI_API_KEY` environment variable (or `.env`, which is git-ignored). No key is stored in the repository.

### Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | required | Model provider key |
| `PORT` | `8000` | Port to listen on |
| `GEN_MODEL` | `gemini-3.5-flash-lite` | Model that writes the answer |
| `EMBED_MODEL` | `gemini-embedding-001` | Model that embeds chunks and questions |
| `POLICIES_DIR` | `policies` | Folder of `.md` policy files |
| `TOP_K` | `6` | Chunks retrieved per question |
| `MIN_SCORE` | `0` | Optional similarity floor (see Refusal) |

If Google retires a model name, set `GEN_MODEL` / `EMBED_MODEL` to a current one. No code change is needed.

## API

Follows `API_CONTRACT.md`.

- `GET /health` returns `{"status":"ok"}`
- `POST /ask` with `{"question": "..."}` (1-1000 characters) returns `question`, `answered`, `answer`, `citations[]` (`doc_id`, `section`, `quote`)
- Invalid input returns 422 (malformed JSON returns 400). Model provider failures return 500 with `{"error": "..."}`. A failure is never disguised as a refusal.

## Models used

- **Answer generation:** `gemini-3.5-flash-lite`, temperature 0, JSON output mode
- **Embeddings:** `gemini-embedding-001`, using separate task types for documents (`RETRIEVAL_DOCUMENT`) and questions (`RETRIEVAL_QUERY`)
- **Vector store:** in memory (a slice of vectors, cosine similarity by dot product on unit-length vectors). The policies are tiny, so a database would add complexity with no benefit.

## Design choices and reasons

**How documents are split.** Each policy is split on its top-level `## N. Heading` lines, so one chunk is one numbered section. The contract cites by top-level section number, so chunks match exactly what must be cited. Sub-headings and lists stay inside their section, so a rule is never separated from its exceptions. Sections over 1,500 characters would be split at blank lines, and each chunk is embedded together with its document title and heading so the vector carries the topic.

**Embedding model.** `gemini-embedding-001` is free to use with an AI Studio key and has retrieval-specific task types, which improve matching between short questions and longer policy text.

**How many chunks are retrieved (k = 6).** Some questions need two documents (for example a hotel limit in the travel policy plus approval rules, or a training repayment plus leave rules). A small k would miss the second document. With about ten short documents, six chunks is still a small prompt, which keeps answers focused and cheap. Tunable with `TOP_K`.

**How refusal works.** There are three layers:
1. The model is told to use only the excerpts, to refuse when the excerpts do not actually state the answer (a related topic is not enough), and never to infer a missing figure.
2. An optional similarity floor (`MIN_SCORE`) refuses immediately when nothing retrieved is similar enough. It defaults to off because a safe cut-off value can only be chosen by looking at real scores, and a badly chosen one would refuse valid questions.
3. **Citation verification.** An answer is only returned as `answered: true` if at least one quote is found word for word in the source (markdown symbols and extra spaces ignored, as in the contract). `doc_id` and `section` come from the retrieved chunk, never from the model. If a quote fails, the model gets one retry with the failed quotes listed. If it still cannot produce a verifiable citation, the service refuses rather than return an ungrounded answer.

## Evaluation

```bash
go run .                 # terminal 1: start the service
go run . eval            # terminal 2: run the 15 questions, write results.csv
```

`eval` calls the running service over HTTP, re-checks every returned quote against the policy files, flags contract violations (answer without citation, refusal with citations), and writes `results.csv` in the contract format.

Grading uses `expected.csv`, an answer key written by reading the policies: `should_answer` (true/false), `expected_docs` (doc ids that must be cited, `;` separated) and `key_facts` (text that must appear in the answer). Questions without a key are left ungraded for manual judgement. The auto-grade is a first draft; every outcome in `results.csv` was reviewed by hand.

Run the offline tests (no API key needed) with `go test ./...`.

## Known limitations

- Only top-level numbered sections are indexed. Text before the first `## N.` heading in a file is skipped (the service logs a warning if any exists).
- Retrieval is vector-only. A keyword search added alongside it (hybrid search) would help with exact terms such as amounts and policy names.
- Calculation questions (for example repayment based on months served) depend on the model doing the arithmetic from the policy figures.
- Quotes are checked for exact presence, not for whether they truly support the claim made. That is still the model's judgement.

## Project layout

```
main.go          config, server, /health and /ask handlers
index.go         loading, chunking, embedding, retrieval
ask.go           prompt, answer pipeline, citation verification, refusal
llm.go           Gemini REST client
eval.go          evaluation script (go run . eval)
service_test.go  offline tests
policies/        the policy .md files
test_questions.csv, expected.csv, results.csv
```

## Results

| Measure | Count |
|---|---|
| Correct answers | 12 / 12 |
| Correct refusals | 3 / 3 |
| Failures (partially_correct, incorrect, wrong_refusal, missed_refusal) | 0 |

Failures and why: none in the final run (the first run's failure is described below). Summary: all 12 answerable questions were answered with the right document cited, and all 3 unanswerable ones (pension, dog, stock options) were refused. The first run had one failure: question 12 stated the 50% repayment rule but never calculated the amount owed (NGN 150,000), and two answers contained citation tags inside the answer text. I changed the prompt to ask for the final amount when a question asks what is owed, and to keep citations out of the answer text, then re-ran. The counts above are from that second run. Only one run was done after the change, so a different run could vary slightly.
