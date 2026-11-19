"""
Terminal chat interface.

    python -m duk_tutor.cli        (or simply: python chatbot.py)

Commands: help · clear · sources · year 2024 · year off · exit
"""

from __future__ import annotations

import os
import sys
import time

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .tutor import Tutor

console = Console()

PASTE_GAP_S = 0.05   # keys arriving faster than this after Enter = part of a paste


def drain_pasted_lines() -> list[str]:
    """
    Collect lines that are ALREADY waiting in the keyboard buffer.

    input() returns at the first newline. When you paste 20 lines, the other
    19 sit in the buffer and would each be read as a separate question.
    A human can't type within 50 ms of pressing Enter, so anything that
    arrives that fast is the rest of a paste.
    """
    lines: list[str] = []
    if os.name == "nt":
        import msvcrt

        buf, deadline = "", time.monotonic() + PASTE_GAP_S
        while time.monotonic() < deadline:
            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch in "\r\n":
                    if buf or ch == "\r":
                        lines.append(buf)
                    buf = ""
                else:
                    buf += ch
                deadline = time.monotonic() + PASTE_GAP_S
            else:
                time.sleep(0.005)
        if buf:
            lines.append(buf)
    else:
        import select

        while select.select([sys.stdin], [], [], PASTE_GAP_S)[0]:
            line = sys.stdin.readline()
            if not line:
                break
            lines.append(line.rstrip("\n"))
    return lines


def read_message() -> str:
    """One user message — a typed line, or a whole multi-line paste."""
    first = console.input("[bold green]You ❯[/bold green] ")
    rest = drain_pasted_lines()
    if not rest:
        return first.strip()
    text = "\n".join([first, *rest]).strip()
    console.print(f"[dim](pasted {len(rest) + 1} lines → sent as one message)[/dim]")
    return text


def tail_preview(answer: str) -> Text:
    """
    What we show WHILE streaming: only the last screenful, as plain text.

    rich.Live redraws its content on every refresh. If the content is taller
    than the terminal, it cannot move the cursor back up far enough to erase
    the old copy, so every refresh leaves a duplicate in the scrollback.
    Keeping the live view shorter than the screen avoids that; the full
    Markdown answer is printed once, after streaming ends.
    """
    max_lines = max(5, console.size.height - 4)
    return Text("\n".join(answer.splitlines()[-max_lines:]), style="cyan")

HELP = """\
[bold]Commands[/bold]
  [cyan]help[/cyan]         show this help
  [cyan]clear[/cyan]        forget the conversation
  [cyan]sources[/cyan]      toggle the sources table
  [cyan]year 2024[/cyan]    only search the 2024 syllabi ([cyan]year off[/cyan] to reset)
  [cyan]exit[/cyan]         quit

[bold]Try[/bold]
  • What are the modules of Web Engineering?
  • Teach me module 2 of Web Engineering with examples
  • Which programmes offer Generative AI, and how many credits is it?"""


def short_programmes(programs: str) -> str:
    names = [p.strip() for p in programs.split(";") if p.strip()]
    if len(names) == 1:
        return names[0].replace("MSc IN ", "").title()[:32]
    return f"{len(names)} programmes"


def print_sources(sources: list[dict]) -> None:
    # "Part" and "Programme(s)" explain rows that look like duplicates: a long
    # course is split into parts, and some programmes have their own variant.
    table = Table(title="📚 Sources", title_style="dim", border_style="dim", show_lines=False)
    table.add_column("#", style="cyan", no_wrap=True)
    table.add_column("Course / section")
    table.add_column("Part", justify="center", style="dim")
    table.add_column("Year(s)", style="dim")
    table.add_column("Programme(s)", style="dim")
    table.add_column("Rerank", justify="right", style="dim")
    for s in sources:
        title = s["course_title"] or "Programme overview"
        if s["course_code"]:
            title += f" ({s['course_code']})"
        table.add_row(s["id"], title, str(s["part"]), s["years"],
                      short_programmes(s["programs"]), str(s["rerank_score"]))
    console.print(table)


def main() -> None:
    console.print(Panel.fit("🎓 [bold]DUK AI Tutor[/bold]\nHybrid RAG · Digital University Kerala", border_style="cyan"))

    with console.status("Loading models and indexes..."):
        tutor = Tutor()
    console.print(f"[green]✓[/green] {len(tutor.retriever.ids)} chunks · years {', '.join(tutor.retriever.years)}")

    if tutor.llm.is_available():
        console.print(f"[green]✓[/green] LLM [bold]{tutor.llm.model}[/bold] ready\n")
    else:
        console.print(
            f"[red]✗ Model '{tutor.llm.model}' not reachable at {tutor.settings.ollama_host}[/red]\n"
            f"  Start Ollama and run: [bold]ollama pull {tutor.llm.model}[/bold]"
        )
        return

    history: list[dict] = []
    show_sources = True
    year: str | None = None
    console.print("[dim]Type a question, or 'help'.[/dim]\n")

    while True:
        try:
            query = read_message()
        except (KeyboardInterrupt, EOFError):
            break
        if not query:
            continue

        cmd = query.lower()
        if cmd in {"exit", "quit", "q", "bye"}:
            break
        if cmd == "help":
            console.print(Panel(HELP, border_style="cyan"))
            continue
        if cmd == "clear":
            history.clear()
            console.print("[green]✓[/green] Conversation cleared\n")
            continue
        if cmd == "sources":
            show_sources = not show_sources
            console.print(f"[green]✓[/green] Sources {'on' if show_sources else 'off'}\n")
            continue
        if cmd.startswith("year"):
            arg = cmd.removeprefix("year").strip()
            year = None if arg in {"", "off", "all"} else arg
            console.print(f"[green]✓[/green] Year filter: {year or 'all years'}\n")
            continue

        answer, sources, search_query, timings = "", [], query, {}
        with console.status("Searching the syllabus..."):
            events = tutor.stream(query, history, year)
            first = next(events)                    # the "sources" event
            sources, search_query = first["sources"], first["search_query"]
            confident = first.get("confident", True)

        if search_query != query:
            console.print(f"[dim]↳ searched for: {search_query}[/dim]")

        # transient=True: the live preview is erased when streaming ends, and
        # the final Markdown panel is printed exactly once below.
        with Live(console=console, refresh_per_second=8, transient=True, vertical_overflow="crop") as live:
            for event in events:
                if event["type"] == "token":
                    answer += event["text"]
                    live.update(tail_preview(answer))
                elif event["type"] == "done":
                    timings = event["timings"]
        console.print(Panel(Markdown(answer), title="🤖 DUK Tutor", border_style="cyan"))

        if show_sources and sources and not confident:
            # Honest wording: the LLM may still have used these (e.g. typo'd
            # queries score low but retrieve the right course).
            console.print(
                f"[yellow]⚠ Weak syllabus match (best score {sources[0]['rerank_score']}). "
                f"If your question is about a DUK course, check the sources below; "
                f"otherwise the answer comes from general knowledge.[/yellow]"
            )
            print_sources(sources)
        elif show_sources and sources:
            print_sources(sources)
        console.print(
            f"[dim]retrieve {timings.get('retrieve_s')}s · first token "
            f"{timings.get('first_token_s')}s · total {timings.get('generate_s')}s[/dim]\n"
        )

        history += [{"role": "user", "content": query}, {"role": "assistant", "content": answer}]

    console.print("\n[dim]Goodbye! 👋[/dim]")


if __name__ == "__main__":
    main()
