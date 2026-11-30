"""Run the golden-set evaluation and record the results.

    .\\.venv\\Scripts\\python.exe eval/run_eval.py --label baseline
    .\\.venv\\Scripts\\python.exe eval/run_eval.py --retrieval-only     (fast, no LLM)

Writes: a row in eval/results.md, 10 random answers to grade by hand in
eval/hand_grading_<label>.md, and every raw answer to eval/runs/<time>.jsonl (git-ignored).
Run `rag ingest data/sample` first.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

from rag.citations import check_citations, is_refusal
from rag.config import get_settings
from rag.embed import SentenceTransformerEmbedder
from rag.evaluate import (
    first_relevant_rank,
    is_relevant,
    judge,
    load_golden,
    mrr,
    recall_at_k,
    share,
)
from rag.generate import generate, source_label
from rag.ingest import Chunk
from rag.retrieve import build_retriever
from rag.store import VectorStore

EVAL_DIR = Path(__file__).parent
RESULTS = EVAL_DIR / "results.md"
SEARCH_DEPTH = 10  # how deep we look when computing MRR

RESULTS_HEADER = """# Eval results

Golden set: `eval/golden.jsonl`. Each row is one run of `eval/run_eval.py`.
Retrieval columns need no LLM and are the most trustworthy; "judge" is the local model
grading itself, so check it against the hand grades in `eval/hand_grading.md`.

| Run | Date | Setup | Recall@5 | MRR | Citations valid | Cites right passage | Refuses unanswerable | Wrongly refuses | Judge: correct | First word (median) | Total (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|
"""


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.0f}%"


def secs(xs: list[float]) -> str:
    return f"{statistics.median(xs):.0f}s" if xs else "n/a"


def describe(s) -> str:
    parts = [s.retrieval + (" (contextual)" if s.contextual else "")]
    if s.rerank:
        parts.append(f"rerank {s.rerank_model.split('/')[-1]}")
    return " + ".join(parts)


def check_evidence(store: VectorStore, items) -> list[str]:
    """Every evidence quote must exist in some stored chunk, or the golden set is broken."""
    chunks: list[Chunk] = store.all_chunks()
    return [it.id for it in items if it.answerable and not any(is_relevant(c, it) for c in chunks)]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    ap.add_argument("--retrieval-only", action="store_true", help="skip the LLM (fast)")
    ap.add_argument("--limit", type=int, help="only the first N questions (for a quick try)")
    ap.add_argument("--golden", default=str(EVAL_DIR / "golden.jsonl"))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    grading = EVAL_DIR / f"hand_grading_{args.label}.md"
    if grading.exists() and not args.retrieval_only and not args.limit:
        print(f"ERROR: {grading.name} exists and may hold grades. Use a new --label.")
        return 1

    s = get_settings()
    items = load_golden(args.golden)[: args.limit]
    embedder = SentenceTransformerEmbedder(s.embed_model)
    store = VectorStore(s.qdrant_path, s.active_collection, embedder.dim)

    missing = check_evidence(store, items)
    if missing:
        print(f"ERROR: evidence quotes not found in the index for: {missing}")
        print("Fix eval/golden.jsonl or re-run `rag ingest data/sample`.")
        return 1

    retriever = build_retriever(embedder, store, s)
    runs = EVAL_DIR / "runs"
    runs.mkdir(exist_ok=True)
    raw = runs / f"{datetime.now():%Y%m%d-%H%M%S}-{args.label}.jsonl"
    rows = []
    started = time.perf_counter()
    for n, it in enumerate(items, 1):
        t0 = time.perf_counter()
        hits = retriever.search(it.question, max(SEARCH_DEPTH, s.top_k))
        search_time = time.perf_counter() - t0
        chunks = [h.chunk for h in hits]
        rank = first_relevant_rank(chunks, it) if it.answerable else None
        row = {
            "id": it.id,
            "question": it.question,
            "answerable": it.answerable,
            "rank": rank,
            "search_time": search_time,
        }
        if not args.retrieval_only:
            ctx = chunks[: s.top_k]
            gen = generate(
                it.question,
                ctx,
                model=s.llm_model,
                host=s.ollama_host,
                num_ctx=s.num_ctx,
                temperature=s.temperature,
            )
            check = check_citations(gen.text, len(ctx))
            refused = is_refusal(gen.text)
            right_passage = any(is_relevant(ctx[i - 1], it) for i in check.valid)
            verdict = None
            if it.answerable and not refused:
                verdict = judge(
                    it.question,
                    it.answer,
                    gen.text,
                    model=s.llm_model,
                    host=s.ollama_host,
                    num_ctx=s.num_ctx,
                )
            row.update(
                answer=gen.text,
                reference=it.answer,
                status=check.status,
                refused=refused,
                cites_right_passage=right_passage,
                judge_correct=False if (it.answerable and refused) else verdict,
                sources=[source_label(c) for c in ctx],
                ttft=gen.time_to_first_token,
                total=gen.total_time,
                prompt_tokens=gen.prompt_tokens,
                overflow=gen.context_overflow,
            )
        rows.append(row)
        with raw.open("a", encoding="utf-8") as f:  # saved as we go
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        elapsed = time.perf_counter() - started
        eta = elapsed / n * (len(items) - n)
        status = "" if args.retrieval_only else f" | {row['status']}"
        print(
            f"[{n}/{len(items)}] {it.id}: rank={rank}{status} | eta {eta / 60:.0f} min", flush=True
        )
    store.close()

    # ---------- aggregate ----------
    ans = [r for r in rows if r["answerable"]]
    ranks = [r["rank"] for r in ans]
    m = {"recall@5": recall_at_k(ranks, 5), "mrr": mrr(ranks)}
    print(
        f"\nRetrieval ({len(ans)} answerable questions, {describe(s)}): "
        f"recall@1 {pct(recall_at_k(ranks, 1))}, recall@3 {pct(recall_at_k(ranks, 3))}, "
        f"recall@5 {pct(m['recall@5'])}, MRR {m['mrr']:.2f}, "
        f"median search time {statistics.median(r['search_time'] for r in rows):.2f}s"
    )
    for r in ans:
        if r["rank"] is None or r["rank"] > 5:
            print(f"  missed: {r['id']} (rank {r['rank']}) {r['question']}")

    if args.retrieval_only:
        return 0

    answered = [r for r in rows if not r["refused"]]
    unans = [r for r in rows if not r["answerable"]]
    m["citations_valid"] = share([r["status"] == "ok" for r in answered])
    m["right_passage"] = share([r["cites_right_passage"] for r in ans if not r["refused"]])
    m["refuses_unanswerable"] = share([r["refused"] for r in unans])
    m["wrong_refusals"] = share([r["refused"] for r in ans])
    judged = [r["judge_correct"] for r in ans if r["judge_correct"] is not None]
    m["judge_correct"] = share(judged)
    ttfts = [r["ttft"] for r in rows if r["ttft"] is not None]
    totals = [r["total"] for r in rows]

    print(f"Citations valid (answers with real, existing citations): {pct(m['citations_valid'])}")
    print(f"Cites the right passage: {pct(m['right_passage'])}")
    print(f"Refuses unanswerable questions: {pct(m['refuses_unanswerable'])}")
    print(f"Wrongly refuses answerable questions: {pct(m['wrong_refusals'])}")
    print(f"Judge says correct: {pct(m['judge_correct'])} ({len(judged)} judged)")
    print(f"Median time: first word {secs(ttfts)}, total {secs(totals)}")
    if any(r["overflow"] for r in rows):
        print("WARNING: some prompts filled num_ctx and may have been cut off")

    if max(totals) > 600:
        print(f"WARNING: slowest answer took {max(totals):.0f}s (sleep?); timings unreliable")
    if args.limit:
        return 0  # a quick try: don't record it

    setup = f"{s.llm_model}, {describe(s)}, chunk {s.chunk_tokens}, top_k {s.top_k}"
    if not RESULTS.exists():
        RESULTS.write_text(RESULTS_HEADER, encoding="utf-8")
    new_row = (
        f"| {args.label} | {datetime.now():%Y-%m-%d} | {setup} | {pct(m['recall@5'])} | "
        f"{m['mrr']:.2f} | {pct(m['citations_valid'])} | {pct(m['right_passage'])} | "
        f"{pct(m['refuses_unanswerable'])} | {pct(m['wrong_refusals'])} | "
        f"{pct(m['judge_correct'])} | {secs(ttfts)} | {secs(totals)} |"
    )
    # insert after the last row of the first table (notes may follow it)
    lines = RESULTS.read_text(encoding="utf-8").splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("|"))
    while at < len(lines) and lines[at].startswith("|"):
        at += 1
    lines.insert(at, new_row)
    RESULTS.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- 10 random answers for hand grading ----------
    sample = random.Random(args.seed).sample(rows, min(10, len(rows)))
    lines = [
        f"# Hand grading — run `{args.label}` ({datetime.now():%Y-%m-%d})",
        "",
        "The local judge is a weak grader. Read each answer and fill in **Your grade**",
        "(correct / partly / wrong). Compare your total with the judge's.",
        "",
    ]
    for r in sample:
        ref = r["reference"] or "(not in the documents: should refuse)"
        lines += [
            f"## {r['id']}: {r['question']}",
            f"- **Reference:** {ref}",
            f"- **Answer:** {r['answer']}",
            f"- **Citation check:** {r['status']} | **Judge:** {r['judge_correct']}",
            "- **Your grade:** ",
            "",
        ]
    grading.write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"Saved: {RESULTS}, {grading}")
    print(f"Run took {(time.perf_counter() - started) / 60:.0f} min.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
