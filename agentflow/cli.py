"""Command-line interface for AgentFlow (.awf) — Phase 2 Step 4."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from agentflow.ast import format_ast
from agentflow.diagnostics import render_diagnostic
from agentflow.lexer import tokenize
from agentflow.parser import parse_tokens
from agentflow.reporting import format_summary, format_trace
from agentflow.runtime import execute
from agentflow.semantics import analyze
from agentflow.tokens import Token
from agentflow.visualization import render_dot, render_mermaid


def format_token_table(tokens: Sequence[Token]) -> str:
    """Format a sequence of tokens as an aligned plain-text table."""
    headers = ("#", "KIND", "LEXEME", "LITERAL", "LINE:COL", "OFFSET")
    rows: list[tuple[str, str, str, str, str, str]] = []
    for idx, tok in enumerate(tokens):
        rows.append(
            (
                str(idx),
                tok.kind.value,
                repr(tok.lexeme),
                "-" if tok.literal is None else repr(tok.literal),
                f"{tok.line}:{tok.column}",
                str(tok.offset),
            )
        )

    widths = [
        max(len(headers[col]), *(len(r[col]) for r in rows)) if rows else len(headers[col])
        for col in range(len(headers))
    ]

    def fmt_row(cols: tuple[str, ...]) -> str:
        return " | ".join(cols[i].ljust(widths[i]) for i in range(len(cols)))

    sep = "-+-".join("-" * w for w in widths)
    output_lines = [fmt_row(headers), sep, *(fmt_row(r) for r in rows)]
    return "\n".join(output_lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for AgentFlow."""
    parser = argparse.ArgumentParser(
        prog="agentflow",
        description="AgentFlow (.awf) DSL Lexer, Parser, Semantic Checker & Interpreter CLI",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--tokens",
        action="store_true",
        help="Run lexical analysis and print the token stream as a table.",
    )
    mode_group.add_argument(
        "--ast",
        action="store_true",
        help="Run lexical and syntax analysis and print the indented AST.",
    )
    mode_group.add_argument(
        "--check",
        action="store_true",
        help="Run lexer, parser, and semantic/DAG analysis without execution.",
    )
    mode_group.add_argument(
        "--run",
        action="store_true",
        help="Run the full pipeline and execute the AgentFlow program.",
    )
    mode_group.add_argument(
        "--graph",
        action="store_true",
        help="Validate the program and print its dependency DAG as a Mermaid flowchart.",
    )
    mode_group.add_argument(
        "--dot",
        action="store_true",
        help="Validate the program and print its dependency DAG as Graphviz DOT.",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print the ordered execution trace when running with --run.",
    )
    parser.add_argument(
        "file",
        type=Path,
        help="Path to the AgentFlow (.awf) source file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning standard AgentFlow exit codes."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    source_path: Path = args.file

    if args.trace and not args.run:
        print("Error: --trace must be used together with --run.", file=sys.stderr)
        return 1

    if not source_path.is_file():
        print(f"Error: file not found: {source_path}", file=sys.stderr)
        return 1

    try:
        source = source_path.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"Error: could not read file '{source_path}': {exc}", file=sys.stderr)
        return 1

    if (
        not args.tokens
        and not args.ast
        and not args.check
        and not args.run
        and not args.graph
        and not args.dot
    ):
        # Default to --run when no explicit flag is passed.
        args.run = True

    lex_result = tokenize(source, filename=str(source_path))
    if not lex_result.ok:
        for diag in lex_result.diagnostics:
            print(render_diagnostic(diag, source), file=sys.stderr)
        return 1

    if args.tokens:
        print(format_token_table(lex_result.tokens))
        return 0

    parse_result = parse_tokens(lex_result.tokens, filename=str(source_path))
    if not parse_result.ok:
        for diag in parse_result.diagnostics:
            print(render_diagnostic(diag, source), file=sys.stderr)
        return 2

    if args.ast:
        print(format_ast(parse_result.program))
        return 0

    sem_result = analyze(parse_result.program)
    if not sem_result.ok:
        for diag in sem_result.diagnostics:
            print(render_diagnostic(diag, source), file=sys.stderr)
        return 3

    if args.check:
        model = sem_result.model
        print(
            f"OK: {source_path} "
            f"(agents={len(model.agents)}, tasks={len(model.tasks)}, "
            f"functions={len(model.functions)}, edges={len(model.dependency_edges)})"
        )
        return 0

    if args.graph:
        print(render_mermaid(sem_result.model, title=source_path.stem))
        return 0

    if args.dot:
        print(render_dot(sem_result.model))
        return 0

    exec_result = execute(parse_result.program, on_print=print)
    if args.trace:
        print(format_trace(exec_result.trace))
    if not exec_result.ok:
        for diag in exec_result.diagnostics:
            print(render_diagnostic(diag, source), file=sys.stderr)
        return 4

    print(format_summary(exec_result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
