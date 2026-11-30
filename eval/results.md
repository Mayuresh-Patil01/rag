# Eval results

Golden set: `eval/golden.jsonl`. Each row is one run of `eval/run_eval.py`.
Retrieval columns need no LLM and are the most trustworthy; "judge" is the local model
grading itself, so check it against hand grades (`eval/hand_grading_<label>.md`; none filled in yet).

| Run | Date | Setup | Recall@5 | MRR | Citations valid | Cites right passage | Refuses unanswerable | Wrongly refuses | Judge: correct | First word (median) | Total (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 2026-11-27 | qwen3.5:4b, bge-small-en-v1.5, chunk 500, top_k 5 | 94% | 0.78 | 100% | 94% | 100% | 3% | 91% | 53s | 60s |
| hybrid | 2026-11-27 | qwen3.5:4b, hybrid, chunk 500, top_k 5 | 97% | 0.83 | 97% | 94% | 100% | 0% | 94% | 56s | 64s |
| hybrid+rerank | 2026-11-30 | qwen3.5:4b, hybrid + rerank ms-marco-MiniLM-L6-v2, chunk 500, top_k 5 | 94% | 0.86 | 100% | 94% | 100% | 0% | 91% | 58s | 65s |
| baseline-v2 | 2026-11-30 | qwen3.5:4b, vector, chunk 500, top_k 5 | 94% | 0.78 | 100% | 100% | 100% | 6% | 91% | 56s | 63s |
| hybrid-v2 | 2026-11-30 | qwen3.5:4b, hybrid, chunk 500, top_k 5 | 97% | 0.83 | 100% | 100% | 100% | 3% | 94% | 53s | 59s |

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

## Re-run after the footnote and refusal fixes: baseline-v2 and hybrid-v2 (2026-11-30)

All 78 answers read in full by Claude (not independently graded). Key facts correct, of 33:
**baseline-v2 31** (wrong: ada-03, ada-11), **hybrid-v2 32** (wrong: ada-05). All 12 unanswerable ones were refused.

- **Same misses as v1 for both setups**, and each miss is a question whose passage was not in the top 5. Retrieval is
  deterministic here, so this part is repeatable. The wording is not: 27/39 (baseline) and 22/39 (hybrid) answers came
  out identical to v1, with temperature 0.1 and a changed prompt, so the differences can't be split between the two.
- **Hybrid vs baseline:** hybrid gains ada-03 and ada-11, loses ada-05. Only 3 questions differ (2 vs 1), which is
  not evidence that it would win on other documents. Kept because it has better
  recall@5 and MRR here at no measurable cost, and its ada-05 miss is refused (see below).
- **ada-05 (hybrid) is still bad:** it is now flagged as a reworded refusal, but the text still says "her father,
  William King (Lord Byron)". The app hides its sources and prints a warning; it does not remove the false claim.
- **Footnote collisions: none seen.** No answer cites a number above 5 (v1 hybrid had one). Reading cannot rule
  out a wrong number between 1 and 5.
- **"Cites right passage" 100% is not comparable with v1's 94%.** Detected refusals are excluded, and v1 counted
  ada-03 (baseline) and ada-05 (hybrid) as answers. It also passes if *any* cited chunk is right: hybrid-v2 ada-02
  cites [1], [2] and [3] for both parents.
- **"Wrongly refuses" 6% / 3%** match the corrected v1 figures above (v1's table row undercounts).
- **Citation status `ok` does not mean every sentence is cited.** In gbr-10 (baseline-v2) and pep-05 (both) a
  sentence has no citation, though the prompt asks for one.
- **Unsupported wording in answers judged correct:** gbr-06 baseline "over 49 species" (source: forty-nine);
  ada-10 hybrid says the algorithm is "frequently attributed to Lovelace" (source: only "often called the first
  published computer program"); ada-04 baseline says the plates would show steam power, which the source doesn't say.
  Details in the other answers were only spot-checked.
- **gbr-11** was marked INCORRECT by the judge in both runs although the answer agrees with the source: judge error.
- **Timing:** no answer took over 105 s, so no sleep. I left the CPU alone, but can't rule out other load, so
  56 s vs 53 s to the first word is not a real difference.

## Contextual retrieval, search-only (2026-11-30, no answer eval run)

All four setups run the same day with the same code; the non-contextual rows reproduce the earlier ones.

| Setup | Recall@1 | Recall@3 | Recall@5 | MRR | Misses (rank) |
|---|---|---|---|---|---|
| vector | 64% | 91% | 94% | 0.78 | ada-03 (6), ada-11 (8) |
| vector + contextual | 73% | 91% | 97% | 0.83 | ada-11 (not in top 10) |
| **hybrid (current)** | 73% | 94% | 97% | 0.83 | ada-05 (9) |
| hybrid + contextual | 67% | 94% | 97% | 0.81 | ada-05 (6) |

**Not adopted:** on top of hybrid it fixes no miss and lowers recall@1 and MRR. On top of plain vector it does
about as well as hybrid, but takes a long model run per document set. Differences are 1-3 questions, so "no gain
shown" rather than "harmful". Per the gate, the 45 min answer eval was skipped.

**Flaw in this test:** contexts average about 63 tokens on chunks of up to 500, but bge-small reads only 512.
For 51 of 97 chunks the embedder dropped the end of the text (about 32 tokens on average, 64 at most). BM25 was not
affected. So this under-tests contextual vectors. A fair test needs smaller chunks (about 430 tokens), rebuilt
contexts (another ~50 min) and its own non-contextual baseline at that size. ada-11's chunk was not cut, so
cutting does not explain that miss.

**Context quality (all 97 read, only a few checked against the source):** 8 were cut off by the 80-token
limit. Two errors found: one calls Horsley Towers "in Nottingham" (the source chunk does not say so; another
says Surrey) and one calls Note G "unpublished" (the chunk says it was published). One says a 2018 sale was "in
Harvard University Library" (the source says the library holds a digitised copy). Contexts are used for search
only: the model answers from the original chunk text.
