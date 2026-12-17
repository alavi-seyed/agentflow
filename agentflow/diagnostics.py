"""Shared diagnostic structures and caret-underlined error renderer for AgentFlow."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Severity(Enum):
    """Diagnostic severity level."""

    ERROR = "Error"
    WARNING = "Warning"


@dataclass(frozen=True)
class SourceSpan:
    """Exact source location of a token, AST node, or diagnostic."""

    file: str
    line: int
    column: int
    length: int
    offset: int = 0


@dataclass(frozen=True)
class Diagnostic:
    """Structured compiler/interpreter diagnostic."""

    code: str
    severity: Severity
    message: str
    span: SourceSpan
    hint: str | None = None


def render_diagnostic(diag: Diagnostic, source: str) -> str:
    """Render a diagnostic with its source line and caret underline (^^^)."""
    header = (
        f"[{diag.code}] {diag.severity.value} at "
        f"{diag.span.file}:{diag.span.line}:{diag.span.column}"
    )

    lines = source.splitlines()
    source_line = ""
    if 1 <= diag.span.line <= len(lines):
        source_line = lines[diag.span.line - 1]

    line_str = str(diag.span.line)
    gutter = " " * len(line_str)
    caret_pad = " " * max(0, diag.span.column - 1)
    caret_len = max(1, diag.span.length)
    underline = "^" * caret_len

    rendered_lines: list[str] = [
        header,
        f"  {line_str} | {source_line}",
        f"  {gutter} | {caret_pad}{underline}",
        f"  Detail: {diag.message}",
    ]
    if diag.hint is not None:
        rendered_lines.append(f"  Hint: {diag.hint}")

    return "\n".join(rendered_lines)
