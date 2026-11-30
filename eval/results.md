# Eval results

Golden set: `eval/golden.jsonl`. Each row is one run of `eval/run_eval.py`.
Retrieval columns need no LLM and are the most trustworthy; "judge" is the local model
grading itself, so check it against the hand grades in `eval/hand_grading.md`.

| Run | Date | Setup | Recall@5 | MRR | Citations valid | Cites right passage | Refuses unanswerable | Wrongly refuses | Judge: correct | First word (median) | Total (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 2026-11-27 | qwen3.5:4b, bge-small-en-v1.5, chunk 500, top_k 5 | 94% | 0.78 | 100% | 94% | 100% | 3% | 91% | 53s | 60s |
| hybrid | 2026-11-27 | qwen3.5:4b, hybrid, chunk 500, top_k 5 | 97% | 0.83 | 97% | 94% | 100% | 0% | 94% | 56s | 64s |
| hybrid+rerank | 2026-11-30 | qwen3.5:4b, hybrid + rerank ms-marco-MiniLM-L6-v2, chunk 500, top_k 5 | 94% | 0.86 | 100% | 94% | 100% | 0% | 91% | 58s | 65s |

## Baseline notes (2026-11-27)

39 questions (33 answerable, 6 unanswerable), qwen3.5:4b on CPU. Full run took 43 min.

**What went wrong (4 of 33 answerable):**
- `ada-03` (age when her father died) and `ada-11` (Lady Lovelace's Objection): the right passage
  ranked 6th and 8th, so the model never saw it. These are **retrieval** misses, which is exactly what
  hybrid search and reranking (Phase 3) target. ada-11 was correctly refused. ada-03 said "the documents
  do not state…" in its own words instead of the exact refusal phrase, so the refusal detector missed it.
- `ada-02` (parents): the answer is right, but it cites [2] (a chunk about her grandmother) instead of
  [3], which lists her parents. That's a wrong citation number that the "cites right passage" column catches.
- `gbr-11` (Reef 2050 Plan): the answer is correct and complete, but the judge said INCORRECT
  (probably because the answer is long). This is a **judge error**.

**Correction (2026-11-30):** this note first claimed a reading of all the answers. Only the failures and the
10 sampled answers had been read. All 39 answers were compared across the three runs on 2026-11-30; see below.

**Speed:** median 53 s to the first word, 60 s total. Reading the ~2,400-token prompt dominates.

## Phase 3: retrieval-only comparison (2026-11-27, no LLM, 33 answerable questions)

| Setup | Recall@1 | Recall@3 | Recall@5 | MRR | Search time | Misses (rank) |
|---|---|---|---|---|---|---|
| vector (baseline) | 64% | 91% | 94% | 0.78 | 0.02 s | ada-03 (6), ada-11 (8) |
| hybrid (BM25 + vector, RRF) | 73% | 94% | **97%** | 0.83 | 0.02 s | ada-05 (9) |
| vector + rerank | 76% | 94% | 94% | **0.86** | 3.5 s | ada-12 (6), ada-14 (10) |
| hybrid + rerank | 76% | 94% | 94% | **0.86** | 4.7 s | ada-12 (6), ada-14 (10) |

Takeaway so far: hybrid is free and finds more passages. Rerank ranks the right passage first more often,
but pushes two others out of the top 5. One question = 3 points, so the differences are small.
Full answer-quality runs are still needed before deciding.

## Comparing all answers across the three full runs (2026-11-30)

Read by Claude (first 330 characters of each answer), not independently graded. Key facts correct, of 33:
baseline 31, hybrid 32, hybrid + rerank 31 (ada-05 gives only the year and ada-12 only "cancer", both counted correct).

- baseline wrong: ada-03, ada-11. hybrid wrong: ada-05. rerank wrong: ada-14 (states 9 October every year), pep-03
  (recommends the phrasing the PEP forbids). Hybrid + rerank is not adopted.
- **Hybrid's lead is one question, from one run each.** That is within noise. The set is also small and is being
  used to choose settings, so these scores are not an unbiased estimate.
- **"Wrongly refuses" is undercounted.** Paraphrased refusals are missed: really baseline 2/33 (6%), hybrid 1/33 (3%).
  Hybrid's ada-05 also invents "her father, William King (Lord Byron)" and still has citation status ok.
- **"Citations valid" can be fooled.** Hybrid's ada-06 cites [35] and [36], Wikipedia footnotes copied from the chunk.
  32 of 97 chunks contain such markers, and one contains numbers in 1-5 that would pass the check. The check only
  proves that a number exists, not that the passage supports the claim.
- Some answers judged correct add unsupported claims (baseline ada-09: published "in London"; gbr-06: "over 49 species").
- **Timings are not comparable.** The laptop was suspended during hybrid + rerank (one answer "took" 229,120 s), and
  tests ran on the same CPU during the hybrid run. The medians are rough.
