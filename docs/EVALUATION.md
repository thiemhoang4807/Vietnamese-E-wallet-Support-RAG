# Evaluating Ví Giải Đáp

`data/evaluation.jsonl` has 60 curated Vietnamese evaluation questions with reference labels. The same public-source corpus is searchable for every run. The split holds out questions, with some source pages shared between splits.

| Split | Answerable | Needs clarification | Outside scope | Total |
| --- | ---: | ---: | ---: | ---: |
| Development | 14 | 3 | 3 | 20 |
| Test | 28 | 6 | 6 | 40 |

The set covers literal queries, paraphrases, informal phrasing, missing diacritics, product-specific exceptions, and questions requiring multiple documents. Outside-scope examples include unrelated topics, personal account lookups and actions the demo cannot perform. Evaluate retrieval settings or thresholds against `dev` first. Freeze them before running `test`, and use a fresh set of questions for an independent comparison if the published test scores informed later changes.

## Run locally

After the setup in the README, run these commands from the repository root. Local runs ordinarily have no Gemini key and evaluate the extractive path when answers are enabled. Set `RAG_ENABLE_DENSE=true` and `RAG_ENABLE_RERANKER=true` in `.env` after preparing the optional model files to enable every listed mode.

```text
python -m scripts.evaluate --split dev --modes bm25 --json reports/dev.json
python -m scripts.evaluate --split test --modes bm25 dense hybrid rerank --retrieval-only --json reports/test-retrieval.json --markdown reports/test-retrieval.md
python -m scripts.evaluate --split test --modes bm25 dense hybrid rerank --json reports/test-answers.json --markdown reports/test-answers.md
```

By default, the CLI evaluates all currently enabled modes. Change `--top-k` to vary the retrieval cutoff. In answer runs, the CLI first measures a top-k retrieval call and then invokes the configured answer pipeline with its normal settings. It does one retrieval warm-up per mode. End-to-end results use the engine's request timings and are reported separately from retrieval timing. Both p95 results use the nearest-rank percentile. JSON reports include the case-level rankings, excerpts' IDs, outcomes, a breakdown by tag, and content hashes for the source snapshot and test cases.

## Scoring

- **Recall@k** measures the proportion of required evidence groups represented within the first k chunks, averaged over answerable questions. A group lists interchangeable source IDs. Different groups represent distinct pieces of required evidence. Each rank is a chunk rank, so repeated chunks from one source can occupy slots.
- **All evidence@k** is the fraction of answerable questions whose first k chunks represent every required group. **MRR@k** is the mean inverse rank of the first matching chunk, with zero if the top k contain no matching evidence.
- **Citation recall and precision** compare cited source IDs against the test labels. Recall counts required groups represented in citations. Precision counts how many distinct cited IDs are labelled acceptable. An answerable item without an answer gets zero for both. These metrics check source selection at document level.
- **Keypoint proxy** compares answer text against a small, hand-authored set of acceptable phrases. **Clarification proxy** checks abstention, a question or explicit request for details, and a relevant missing detail. Accent, case and punctuation differences are normalized for phrase matching.
- **Abstention** is the fraction of outside-scope queries with status `abstained`. **Non-answer answered** counts the fraction of clarification and outside-scope items that received status `answered`.

Citation and phrase scores can miss valid alternate phrasing, omit supporting passages within an otherwise correct source, and reward terms used with an incorrect meaning. For a groundedness review, read each factual claim against the exact cited passage. Mark an answer supported only if the passage backs each claim, including its conditions and exceptions. Separately mark whether the answer addresses the question. For a clarification, check whether the question asks for enough detail to choose the appropriate procedure. Keep these review labels separate from the automatic proxies when reporting results.

## Measured results

The 40 held-out questions were evaluated on Windows 11 with Python 3.14, ONNX Runtime 1.32, four ONNX CPU threads, and the pinned model files from `scripts.fetch_models`. Gemini was unconfigured; all answer metrics below are for the local extractive path. Latencies are from a single run with warm models and do not include application startup or network requests.

| Mode | Recall@5 | MRR@5 | Citation recall | Keypoint proxy | Retrieval p95 | Answer p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | **96.4%** | **90.6%** | 51.8% | 53.0% | 0.31 ms | 0.52 ms |
| Dense | 89.3% | 82.4% | 50.0% | 46.4% | 6.76 ms | 6.33 ms |
| Hybrid | 94.6% | 88.7% | **53.6%** | **53.6%** | 7.89 ms | 8.35 ms |
| Rerank | 92.9% | 84.9% | 48.2% | 51.8% | 394.76 ms | 363.17 ms |

BM25 gave the strongest ranking on this corpus. Hybrid had the highest automatic citation recall, and the cross-encoder increased latency without improving the held-out metrics. Stage p95 values come from separate retrieval and answer calls, so a retrieval p95 can exceed answer p95. Each mode abstained on 4 of 6 outside-scope questions and passed the clarification proxy on 1 of 6 ambiguous questions. Treat the results as small-sample portfolio evidence.

- **Correct source in the top five, incomplete answer.** For a payment that failed after a debit, the hybrid extract named the date and transaction ID required by support and omitted the navigation path that the question also asked for. The trace has one citation. The expected response needs evidence from the support workflow as well.
- **Correct document family, wrong passage.** A comparison of a canceled ride and a cashback reversal drew only from ride-payment guidance. The extractive path returns one passage, which limits its coverage for multi-source questions.
- **Outside-scope false answer.** A question about weather before booking a ride received ticket-cancellation guidance. A request to read account history also received a public FAQ. The scope gate needs better intent detection before broader use.

Corpus SHA-256 `edddc74ba9e9919f80e93fad63d57394e8d0e907a96c275d9dcf42d52f13ac03`; evaluation data SHA-256 `a2a853eebe2c4e2f871f14ab3f31145b44677bdd9cf0355342bce13569ac2e4e`.
