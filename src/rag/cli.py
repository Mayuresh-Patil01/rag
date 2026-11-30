"""Command line: `rag ingest <folder>` and `rag ask "<question>"`."""

from __future__ import annotations

import argparse
import sys

from rag.config import get_settings
from rag.generate import source_label


def _check_ollama(host: str, model: str) -> str | None:
    """Return an error message if Ollama isn't running or the model isn't pulled."""
    import ollama

    try:
        names = {m.model for m in ollama.Client(host=host).list().models}
    except Exception:
        return f"Can't reach Ollama at {host}. Start the Ollama app, then try again."
    if model not in names and f"{model}:latest" not in names:
        return f"Model '{model}' isn't downloaded. Run: ollama pull {model}"
    return None


def cmd_ingest(args: argparse.Namespace) -> int:
    from rag.pipeline import ingest

    settings = get_settings()
    print(f"Ingesting {args.folder} (embedding model: {settings.embed_model}) ...")
    if settings.contextual:
        if err := _check_ollama(settings.ollama_host, settings.llm_model):
            print(err, file=sys.stderr)
            return 2
        print("Contextual retrieval is ON: the local model writes context for every chunk (slow).")

    def progress(n: int, total: int, elapsed: float) -> None:
        if n % 5 == 0 or n == total:
            eta = elapsed / n * (total - n)
            print(f"  context {n}/{total} for this file, about {eta / 60:.0f} min left", flush=True)

    report = ingest(args.folder, settings, progress=progress)
    print(
        f"Done: {report.files} files, {report.chunks} chunks stored in "
        f"{settings.qdrant_path}/ (collection '{settings.active_collection}')"
    )
    for name in report.skipped:
        print(f"  skipped {name}: no extractable text")
    return 0


def cmd_time_context(args: argparse.Namespace) -> int:
    """Time contextual retrieval on a few chunks and estimate the full run."""
    import random
    import time

    from rag.contextualize import build_prompt, doc_head, ollama_writer
    from rag.embed import SentenceTransformerEmbedder
    from rag.ingest import chunk_pages, find_files, load_file

    settings = get_settings()
    if err := _check_ollama(settings.ollama_host, settings.llm_model):
        print(err, file=sys.stderr)
        return 2
    embedder = SentenceTransformerEmbedder(settings.embed_model)
    by_file = {}
    for path in find_files(args.folder):
        by_file[path.name] = chunk_pages(
            load_file(path), embedder.count_tokens, settings.chunk_tokens, settings.chunk_overlap
        )
    all_chunks = [c for cs in by_file.values() for c in cs]
    heads = {src: doc_head(cs, embedder.count_tokens) for src, cs in by_file.items()}
    sample = sorted(
        random.Random(1).sample(all_chunks, min(args.n, len(all_chunks))),
        key=lambda c: c.chunk_id,  # grouped by file, like a real ingest (prompt cache reuse)
    )
    write = ollama_writer(settings.llm_model, settings.ollama_host, settings.num_ctx)
    times = []
    for i, c in enumerate(sample, 1):
        t0 = time.perf_counter()
        ctx = write(build_prompt(heads[c.source], c))
        times.append(time.perf_counter() - t0)
        print(f"[{i}/{len(sample)}] {c.chunk_id}: {times[-1]:.0f}s  {ctx[:110]}", flush=True)
    avg = sum(times[1:]) / max(1, len(times) - 1)  # skip the first (cold prompt cache)
    print(
        f"\nAverage {avg:.0f}s per chunk (first one {times[0]:.0f}s). "
        f"Estimated full run for {len(all_chunks)} chunks: about {avg * len(all_chunks) / 60:.0f} min."
    )
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from rag.pipeline import ask

    settings = get_settings()
    if err := _check_ollama(settings.ollama_host, settings.llm_model):
        print(err, file=sys.stderr)
        return 2

    def show(token: str) -> None:
        print(token, end="", flush=True)

    answer = ask(args.question, settings, on_token=show)
    gen, check = answer.generation, answer.check
    print("\n")

    if check.status == "uncited":
        print("WARNING: the answer cites no sources, so it may not come from your documents.")
    elif check.status == "soft_refusal":
        print("WARNING: the model says your documents don't answer this; ignore any extra claims.")
    elif check.status == "invalid":
        print(f"WARNING: the answer cites sources that don't exist: {check.invalid}")

    if check.status not in {"not_found", "soft_refusal"} and check.valid:
        print("Sources:")
        for n in check.valid:
            hit = answer.hits[n - 1]
            snippet = " ".join(hit.chunk.text.split())[:160]
            print(f"  [{n}] {source_label(hit.chunk)}  (score {hit.score:.2f})")
            print(f'      "{snippet}..."')

    if gen.context_overflow:
        print(
            f"WARNING: prompt ({gen.prompt_tokens} tokens) filled num_ctx={settings.num_ctx}; text may be cut off."
        )
    ttft = f"{gen.time_to_first_token:.1f}s" if gen.time_to_first_token is not None else "n/a"
    print(
        f"\n[time to first word {ttft} | total {gen.total_time:.1f}s | "
        f"prompt {gen.prompt_tokens} tokens | answer {gen.output_tokens} tokens | {settings.llm_model}]"
    )

    def fmt(s):
        return f"{s:.1f}s" if s is not None else "n/a"

    print(
        f"[breakdown: load model {fmt(gen.load_time)} | read prompt {fmt(gen.prompt_time)} | "
        f"write answer {fmt(gen.answer_time)}]"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to a legacy codepage
    parser = argparse.ArgumentParser(prog="rag", description="Chat with your documents, locally.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_ing = sub.add_parser("ingest", help="add the documents in a folder (PDF, Markdown, text)")
    p_ing.add_argument("folder")
    p_ing.set_defaults(func=cmd_ingest)
    p_ask = sub.add_parser("ask", help="ask a question about your documents")
    p_ask.add_argument("question")
    p_ask.set_defaults(func=cmd_ask)
    p_time = sub.add_parser("time-context", help="time contextual retrieval on a few chunks")
    p_time.add_argument("folder")
    p_time.add_argument("--n", type=int, default=20)
    p_time.set_defaults(func=cmd_time_context)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
