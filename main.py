"""
CLI entrypoint for both challenges.

Usage:
  python main.py search "What are the latest MacBook specs in 2026?"
  python main.py pdf path/to/document.pdf
"""

import sys
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.rule import Rule

load_dotenv()
console = Console()


# ──────────────────────────────────────────────
# Challenge A
# ──────────────────────────────────────────────

def run_search_agent(query: str) -> None:
    from challenge_a.web_search_agent import WebSearchAgent

    console.print(Rule("[bold cyan]Challenge A — Web Search Agent[/bold cyan]"))
    console.print(f"\n[bold]Query:[/bold] {query}\n")

    agent = WebSearchAgent()

    with console.status("[cyan]Searching the web...[/cyan]"):
        response = agent.run(query)

    console.print(Panel(Markdown(response.answer), title="Answer", border_style="green"))

    console.print("\n[bold]Sources:[/bold]")
    for i, source in enumerate(response.sources, 1):
        console.print(f"  [{i}] [link={source['url']}]{source['url']}[/link]")
        if source["title"]:
            console.print(f"      {source['title']}", style="dim")

    console.print()


# ──────────────────────────────────────────────
# Challenge B
# ──────────────────────────────────────────────

def run_pdf_agent(pdf_path: str) -> None:
    from challenge_b.pdf_agent import PDFAgent

    console.print(Rule("[bold magenta]Challenge B — PDF Q&A Agent[/bold magenta]"))
    console.print(f"\n[bold]Document:[/bold] {pdf_path}\n")

    agent = PDFAgent()

    with console.status("[magenta]Extracting text and building vector store...[/magenta]"):
        agent.ingest(pdf_path)

    console.print("[green]✓ PDF ingested successfully.[/green]\n")

    # Auto-summarize on load
    with console.status("[magenta]Generating summary...[/magenta]"):
        summary = agent.summarize()

    console.print(Panel(Markdown(summary.answer), title="Document Summary", border_style="magenta"))

    # Interactive Q&A loop
    console.print("\n[bold]Ask questions about the document.[/bold] Type [red]exit[/red] to quit.\n")
    while True:
        try:
            question = console.input("[bold cyan]You:[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not question or question.lower() in {"exit", "quit", "q"}:
            break

        with console.status("[magenta]Thinking...[/magenta]"):
            result = agent.ask(question)

        console.print(Panel(Markdown(result.answer), title="Answer", border_style="green"))
        console.print()


# ──────────────────────────────────────────────
# Entrypoint
# ──────────────────────────────────────────────

def main() -> None:
    args = sys.argv[1:]

    if not args:
        console.print("[bold red]Usage:[/bold red]")
        console.print("  python main.py search [yellow]\"<your question>\"[/yellow]")
        console.print("  python main.py pdf [yellow]<path/to/file.pdf>[/yellow]")
        sys.exit(1)

    command = args[0].lower()

    if command == "search":
        if len(args) < 2:
            console.print("[red]Provide a search query.[/red]")
            sys.exit(1)
        run_search_agent(" ".join(args[1:]))

    elif command == "pdf":
        if len(args) < 2:
            console.print("[red]Provide a path to a PDF file.[/red]")
            sys.exit(1)
        run_pdf_agent(args[1])

    else:
        console.print(f"[red]Unknown command: {command}[/red]")
        sys.exit(1)


if __name__ == "__main__":
    main()