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
    report = ingest(args.folder, settings)
    print(f"Done: {report.files} files, {report.chunks} chunks stored in {settings.qdrant_path}/")
    for name in report.skipped:
        print(f"  skipped {name}: no extractable text")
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
    elif check.status == "invalid":
        print(f"WARNING: the answer cites sources that don't exist: {check.invalid}")

    if check.status != "not_found" and check.valid:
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
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
